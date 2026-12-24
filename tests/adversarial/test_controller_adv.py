"""Adversarial tests for aim.controller, written by the verifier.

Spec: specs/controller.md#step-by-step-algorithm.
"""

import pytest

from aim.controller import ControllerConfig, run_controller
from aim.model import Vehicle
from aim.sumo_env import StepInfo, VehicleRecord


class ReplayEnv:
    """Fake ``SumoEnv`` where every car enters and leaves ``J`` at fixed times.

    ``script`` holds ``(vehicle, can_hold, detected, entry, exit)`` rows. The releases have no
    effect, so the junction state at each step does not depend on the release rule.
    """

    total_collisions = 0
    total_teleports = 0

    def __init__(self, script: list[tuple[Vehicle, bool, float, float, float]]) -> None:
        self.script = script
        self.steps = 0
        self.now = 0.0

    def is_done(self) -> bool:
        return False

    def step(self) -> StepInfo:
        self.steps += 1
        self.now = self.steps / 10
        return StepInfo(self.now, {}, 0, 0, len(self.script))

    def waiting_vehicles(self) -> list[Vehicle]:
        return [v for v, _, seen, entry, _ in self.script if seen <= self.now < entry]

    def junction_vehicles(self) -> list[str]:
        return [v.id for v, _, _, entry, left in self.script if entry <= self.now < left]

    def vehicle_records(self) -> list[VehicleRecord]:
        return [
            VehicleRecord(
                v.id,
                v.lane,
                v.movement,
                v.arrival_time,
                v.crossing_time,
                entry if entry <= self.now else None,
                left if left <= self.now else None,
            )
            for v, _, seen, entry, left in self.script
            if seen <= self.now
        ]

    def hold_vehicle(self, veh_id: str) -> bool:
        return next(can_hold for v, can_hold, *_ in self.script if v.id == veh_id)

    def release_vehicle(self, veh_id: str) -> None:
        pass

    def queue_records(self) -> list[tuple[float, str, int]]:
        return []


@pytest.mark.parametrize(
    ("lane", "delayed_by", "planned"),
    [
        ("R", "U1, which has left J", 17.8 + 2.0 + 1.5),
        ("D", "L1, inside J", 19.0 + 2.0 + 1.5),
        ("U", "L2, released but not in J yet", 21.0 + 2.0 + 1.5),
    ],
)
def test_replan_sees_every_car_that_crossed_or_is_crossing(
    lane: str, delayed_by: str, planned: float
) -> None:
    """Risk: a replan forgets one of several cars that cross together, or uses a wrong entry time.

    At t = 20.0 a straight car of ``lane`` is detected. Its planned entry must follow the car
    that delays it the most, although other cars crossed later or are still crossing. The
    author's two-way tests build ``passages`` by hand; this one checks those of
    ``run_controller``.
    """
    script = [
        # U1 and R1 have left J. R1 left last, but only U1 delays a straight car of lane R.
        (Vehicle("U1", "U", "left", 17.8, 2.0), False, 15.0, 17.8, 18.9),
        (Vehicle("R1", "R", "right", 18.0, 2.0), False, 15.1, 18.0, 19.3),
        # L1 entered 1 s after its arrival time: the real entry counts.
        (Vehicle("L1", "L", "straight", 18.0, 2.0), False, 15.2, 19.0, 20.9),
        # L2 is planned at 21.0, when L1 releases, and not at its arrival time.
        (Vehicle("L2", "L", "right", 19.6, 2.0), True, 19.5, 21.2, 23.0),
        (Vehicle("X", lane, "straight", 20.2, 2.0), True, 20.0, 30.0, 32.0),
    ]
    config = ControllerConfig(method="fcfs", switch_time=1.5, max_steps=200)

    result = run_controller(ReplayEnv(script), config)  # type: ignore[arg-type]

    assert result.duration_s == 20.0
    entries = {row.id: row.planned_entry_time for row in result.vehicle_log}
    assert entries["L2"] == pytest.approx(21.0)
    assert entries["X"] == pytest.approx(planned), f"X must wait for {delayed_by}"


def _releases(env: ReplayEnv, config: ControllerConfig) -> list[tuple[float, str]]:
    """Run the controller on ``env`` and return its ``(time, id)`` releases, in order."""
    releases: list[tuple[float, str]] = []
    env.release_vehicle = lambda veh_id: releases.append((env.now, veh_id))  # type: ignore[method-assign]
    run_controller(env, config)  # type: ignore[arg-type]
    return releases


def test_switch_clearance_counts_for_each_conflicting_car_and_only_for_them() -> None:
    """Risk: with two-way roads, ``switch_clearance_s`` looks at the wrong cars that left ``J``.

    L1 leaves at 18.5 and R1 at 19.0. D1 merges with L1 only, so it goes at 18.5 + 2.0, although
    R1 left last. U1 (compatible with both) and L2 (behind L1) have nothing to wait for: they go
    as soon as they are detected, at 19.2. The author's clearance test is one-way, where the last
    car to leave is always the one that counts.
    """
    script = [
        (Vehicle("L1", "L", "straight", 17.0, 2.0), False, 15.0, 17.0, 18.5),
        (Vehicle("R1", "R", "right", 17.2, 2.0), False, 15.0, 17.2, 19.0),
        (Vehicle("D1", "D", "right", 18.0, 2.0), True, 16.0, 30.0, 32.0),
        (Vehicle("U1", "U", "right", 22.0, 2.0), True, 19.2, 30.0, 32.0),
        (Vehicle("L2", "L", "right", 22.1, 2.0), True, 19.2, 30.0, 32.0),
    ]
    config = ControllerConfig(method="fcfs", switch_clearance_s=2.0, max_steps=250)

    assert _releases(ReplayEnv(script), config) == [(19.2, "U1"), (19.2, "L2"), (20.5, "D1")]


def test_car_waits_for_every_conflicting_car_still_held_ahead_of_it() -> None:
    """Risk: a car passes a held car that conflicts with it, so that car could wait forever.

    L1 is inside ``J`` until 20.0 and holds U1 and D1. R1 is compatible with L1 and with U1, the
    first held car, but merges with D1, the second one: it must go after D1, which leaves ``J``
    at 23.5. The author's tests have only one held car ahead of the compatible one.
    """
    script = [
        (Vehicle("L1", "L", "straight", 18.0, 2.0), False, 15.0, 18.0, 20.0),
        (Vehicle("U1", "U", "straight", 18.5, 2.0), True, 15.0, 21.0, 23.0),
        (Vehicle("D1", "D", "straight", 18.6, 2.0), True, 15.0, 21.0, 23.5),
        (Vehicle("R1", "R", "right", 18.7, 2.0), True, 15.0, 25.0, 27.0),
    ]
    config = ControllerConfig(method="fcfs", max_steps=250)

    assert _releases(ReplayEnv(script), config) == [(20.0, "U1"), (20.0, "D1"), (23.5, "R1")]
