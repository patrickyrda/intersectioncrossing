"""Adversarial tests for two intersections (specs/sumo_env.md#two-intersections-stage-3)."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pytest

from aim import runner, two_intersection_network
from aim.controller import ControllerConfig, run_controller
from aim.model import Vehicle
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, find_sumo
from aim.sumo_network import find_netconvert, write_sumocfg
from aim.two_intersection_network import (
    Trip,
    build_two_intersection_network,
    generate_trips,
    write_trips,
)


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


def test_every_setting_reaches_the_two_intersections(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: a setting is only in the ``run_id``, so the run is not the one of its folder name.

    The author's tests run FCFS on 400 m without holding cars, which are the default values,
    and replace the whole run by a fake for the other options: they still pass if both
    controllers never get the method or ``hold_when_full``, or if the road, or the length saved
    in the results, is always 400 m.
    """
    monkeypatch.chdir(tmp_path)
    opened: list[SumoEnv] = []
    launched: list[tuple[SumoEnv, ControllerConfig]] = []
    saved: list[object] = []

    class IdleEnv(SumoEnv):
        """``SumoEnv`` that notes its settings and never starts SUMO."""

        def __init__(self, config: SumoEnvConfig, prefix: str = "", main: object = None) -> None:
            self.settings = (config, prefix, main)
            opened.append(self)

        def start(self) -> None:
            pass

        close = start

    @dataclass(frozen=True)
    class Result:
        """The fields of ``RunResult`` that ``run_two_intersections`` uses."""

        run_id: str
        connecting_length: float | None = None

    def fake_run(runs: list[tuple[SumoEnv, ControllerConfig]]) -> list[Result]:
        """Note the settings of both controllers and return one result for each."""
        launched.extend(runs)
        return [Result(config.run_id) for _, config in runs]

    monkeypatch.setattr(two_intersection_network, "compile_network", lambda *paths: paths[-1])
    monkeypatch.setattr(runner, "SumoEnv", IdleEnv)
    monkeypatch.setattr(runner, "run_controllers", fake_run)
    monkeypatch.setattr(runner, "save_run_logs", lambda result, out_dir: saved.append(result))
    times = {"crossing_time": 2.200000000000003, "switch_time": 1.7999999999999972}
    demand = {"seed": 3, "arrival_rate": 0.3, "n_cars": 12}

    results = runner.run_two_intersections(
        "hybrid", **demand, **times, connecting_length=150.5, hold_when_full=True
    )

    run_id = "two_intersections-c150.5-hold-hybrid-r0.3-n12-ct2.2-st1.8-s3"
    scenario = Path("sumo") / "runs" / run_id
    env_config = SumoEnvConfig(
        sumocfg=scenario / "crossing.sumocfg",
        crossing_time=times["crossing_time"],
        seed=3,
        two_way=True,
    )
    env_a, env_b = opened
    assert env_a.settings == (env_config, "A_", None)
    assert env_b.settings == (env_config, "B_", env_a)
    assert [env for env, _ in launched] == [env_a, env_b]
    assert [config for _, config in launched] == [
        ControllerConfig(
            method="hybrid",
            switch_time=times["switch_time"],
            seed=3,
            arrival_rate=0.3,
            run_id=f"{run_id}-{name}",
            two_way=True,
            hold_when_full=True,
        )
        for name in ("A", "B")
    ]
    assert saved == results == [Result(f"{run_id}-{name}", 150.5) for name in ("A", "B")]
    nodes = {
        node.attrib["id"]: node for node in ET.parse(scenario / "crossing.nod.xml").iter("node")
    }
    assert float(nodes["B_J"].attrib["x"]) - float(nodes["A_J"].attrib["x"]) == 150.5

    # The same demand gives the same cars with the other method, road and option.
    other = runner.run_two_intersections("fcfs", **demand, **times)[0].run_id.removesuffix("-A")
    assert other == "two_intersections-c400-fcfs-r0.3-n12-ct2.2-st1.8-s3"
    cars = write_trips(generate_trips(12, seed=3, arrival_rate=0.3), Path("expected.rou.xml"))
    for name in (run_id, other):
        route_file = scenario.with_name(name) / "crossing.rou.xml"
        assert route_file.read_bytes() == cars.read_bytes()


def test_lights_run_keeps_the_normal_driving_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: with lights, the cars turning left no longer give way to the oncoming cars.

    With ``disable_right_of_way=True``, the author's SUMO test still passes and there is no
    collision, but the mean waiting time is 0.7 to 3.5 s too low (seeds 0 to 2, 60 cars): the
    reference is wrong and nothing shows it. The same test does not see swapped ``run_id``.
    """
    monkeypatch.chdir(tmp_path)
    opened: list[tuple[str, bool]] = []

    class EmptyEnv(SumoEnv):
        """``SumoEnv`` without any car, which notes its driving rules and never starts SUMO."""

        def __init__(
            self, config: SumoEnvConfig, prefix: str = "", main: SumoEnv | None = None
        ) -> None:
            super().__init__(config, prefix, main)
            self._total_teleports = len(opened)  # tells A (0) from B (1) in the results
            opened.append((prefix, config.disable_right_of_way))

        def start(self) -> None:
            pass

        close = start

        def is_done(self) -> bool:
            return True

    def fake_build(out_dir: Path, *args: object, **kwargs: object) -> Path:
        """Return the path of the network without compiling it."""
        return out_dir / "crossing.net.xml"

    monkeypatch.setattr(runner, "build_two_intersection_network", fake_build)
    monkeypatch.setattr(runner, "SumoEnv", EmptyEnv)

    results = runner.run_two_intersections("traffic_lights", 3, 0.3, 2.2, 1.8, n_cars=12)

    assert opened == [("A_", False), ("B_", False)]
    run_id = "two_intersections-c400-traffic_lights-r0.3-n12-ct2.2-st1.8-s3"
    assert [(r.run_id, r.teleports, r.seed, r.arrival_rate) for r in results] == [
        (f"{run_id}-A", 0, 3, 0.3),
        (f"{run_id}-B", 1, 3, 0.3),
    ]
