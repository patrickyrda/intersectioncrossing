"""Adversarial tests for two intersections (specs/sumo_env.md#two-intersections-stage-3)."""

from pathlib import Path

import pytest

from aim.controller import ControllerConfig, run_controller
from aim.model import Vehicle
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, find_sumo
from aim.sumo_network import find_netconvert, write_sumocfg
from aim.two_intersection_network import Trip, build_two_intersection_network, write_trips


def _sumo_available() -> bool:
    """Return whether sumo and netconvert are installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
@pytest.mark.parametrize(
    ("lane", "edges"),
    [
        ("R", ("B_R_in", "B_R_out", "A_R_in", "A_R_out")),
        ("L", ("A_L_in", "A_L_out", "B_L_in", "B_L_out")),
    ],
)
def test_queue_on_both_edges_of_the_connecting_road(
    tmp_path: Path, lane: str, edges: tuple[str, ...]
) -> None:
    """Risk: only one edge of the connecting road is read, or a hold misses the second junction.

    A car held past ``M`` at the second intersection stops 7 others behind it, on both edges
    of the 100 m road. The author's tests have no hold, no queue and no car on that road when
    they call ``has_room``, and still pass if the cars are only detected past ``M``.
    """
    net_path = build_two_intersection_network(tmp_path, connecting_length=100.0)
    trips = [Trip(f"C{k}", 3.0 * k, edges) for k in range(8)]
    rou_path = write_trips(trips, tmp_path / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")
    config = SumoEnvConfig(sumocfg=cfg_path, two_way=True)
    car = Vehicle("next", lane, "straight", 100.0, 2.0)

    with SumoEnv(config, prefix="A_") as env_a, SumoEnv(config, prefix="B_", main=env_a) as env_b:
        first, second = (env_b, env_a) if lane == "R" else (env_a, env_b)
        held = False
        while env_a.sim_time < 55.0:
            queues = {env: env.step().queue_lengths for env in (env_a, env_b)}
            if not held and second.waiting_vehicles():
                held = second.hold_vehicle("C0")

        others = dict.fromkeys("LRUD", 0)
        assert held
        assert queues[second] == {**others, lane: 8}
        assert queues[first] == others
        n_past_m = len(second.waiting_vehicles())
        assert 0 < n_past_m < 8  # the queue is really on both edges
        assert first.has_room(car, [car] * 2) is True  # 8 + 2 cars: below the limit, 11
        assert first.has_room(car, [car] * 3) is False

        second.release_vehicle("C0")
        while not env_a.is_done() and env_a.sim_time < 200.0:
            env_a.step()
            env_b.step()
        assert env_a.is_done()

    records = second.vehicle_records()
    assert [record.id for record in records] == [trip.id for trip in trips]
    assert all(record.entry_time is not None and record.entry_time > 55.0 for record in records)
    # Every arrival estimate ignores the queue: the cars reach the junction 3 s apart.
    arrivals = [record.arrival_time for record in records]
    assert arrivals[-1] - arrivals[0] == pytest.approx(21.0, abs=1.0)
    assert env_a.total_collisions == 0


def test_full_connecting_road_keeps_the_plan_order() -> None:
    """Risk: ``hold_when_full`` releases one car too many, or changes the order of the plan.

    The author's test on a fake road never uses the released cars or the lead time, and still
    passes if the cars without room move to the end of the plan. Here the four steps have room
    for 1, 1, 0, then 2 cars; every ``D`` and ``L`` car goes to the other intersection.
    """
    d1 = Vehicle("D1", "D", "right", 0.0, 10.0)
    d2 = Vehicle("D2", "D", "right", 0.1, 10.0)
    others = [
        Vehicle("L1", "L", "straight", 1.5, 10.0),
        Vehicle("U1", "U", "straight", 1.6, 10.0),
        Vehicle("R1", "R", "left", 1.7, 10.0),
    ]
    released: list[tuple[int, str]] = []

    class FourStepsEnv:
        """``D1`` is still in the junction at step 2, and ``U1`` has left it at step 4."""

        total_collisions = total_teleports = 0
        steps = 0

        def is_done(self) -> bool:
            return self.steps == 4

        def step(self) -> StepInfo:
            self.steps += 1
            return StepInfo([1.0, 2.0, 20.0, 40.0][self.steps - 1], {}, 0, 0, 0)

        def waiting_vehicles(self) -> list[Vehicle]:
            cars = [d1, d2] if self.steps == 1 else [d2, *others]
            return [car for car in cars if (3, car.id) not in released]

        def junction_vehicles(self) -> list[str]:
            return ["D1"] if self.steps == 2 else []

        def vehicle_records(self) -> list[Vehicle]:
            return []

        queue_records = vehicle_records

        def hold_vehicle(self, veh_id: str) -> bool:
            return True

        def has_room(self, vehicle: Vehicle, released: list[Vehicle]) -> bool:
            n_released = sum(car.lane in "DL" for car in released)
            return vehicle.lane not in "DL" or n_released < [1, 1, 0, 2][self.steps - 1]

        def release_vehicle(self, veh_id: str) -> None:
            released.append((self.steps, veh_id))

    result = run_controller(FourStepsEnv(), ControllerConfig(hold_when_full=True))

    assert [decision.code for decision in result.decision_log] == ["DD", "DLUR"]
    # Step 1: D1 takes the last place. Step 2: L1 is too early to count as "no room", so it
    # still holds U1 and R1. Step 3: only U1 can go. Step 4: L1 is again before R1.
    assert released == [(1, "D1"), (3, "U1"), (4, "D2")]
