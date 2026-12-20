"""Passing-order controller: configuration, records, ready times and snapshot solver.

See ``specs/controller.md``. This module never imports ``traci``: everything here
runs purely on ``aim`` data structures without SUMO installed.
"""

import math
import numbers
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

from aim.brute_force import brute_force, count_codes
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, SWITCH_TIME
from aim.ga import GAConfig, run_ga
from aim.model import LANES, Vehicle, lane_queues

__all__ = [
    "HYBRID_MAX_CODES",
    "MAX_STEPS",
    "METHODS",
    "RELEASE_LEAD_TIME",
    "SOLVERS",
    "SWITCH_CLEARANCE",
    "TIE_STEP",
    "ControllerConfig",
    "DecisionRecord",
    "RunResult",
    "VehicleLogRow",
    "ready_vehicles",
    "solve_snapshot",
]

METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid")
"""Live snapshot-solving methods accepted by ``ControllerConfig.method``."""

SOLVERS: tuple[str, ...] = ("fcfs", "ga", "brute_force")
"""Algorithm values recorded in ``DecisionRecord.solver``."""

HYBRID_MAX_CODES: int = 10_000
"""Largest ``count_codes(snapshot)`` that ``"hybrid"`` solves exactly with brute force."""

TIE_STEP: float = 0.01
"""Minimum increment (s) keeping ready times strictly increasing within a lane."""

RELEASE_LEAD_TIME: float = 3.0
"""Default lead time (s) before a vehicle's ready time at which it may be released."""

SWITCH_CLEARANCE: float = 0.0
"""Default extra margin (s) after the last conflicting car exits before switching lanes."""

MAX_STEPS: int = 100_000
"""Default safety cap on simulation steps."""


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real number (a ``bool`` is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    """Return whether ``value`` is an integer (a ``bool`` is not)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_non_negative(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``>= 0``."""
    if not _is_real(value) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_positive(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``> 0``."""
    if not _is_real(value) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration of the V2I passing-order controller (specs/controller.md).

    Every field is validated on construction; an invalid value raises
    ``ValueError`` naming the offending field.
    """

    method: str = "fcfs"
    objective: str = "clearing_time"
    switch_time: float = SWITCH_TIME
    seed: int = 0
    ga_config: GAConfig | None = None
    hybrid_max_codes: int = HYBRID_MAX_CODES
    release_lead_time: float = RELEASE_LEAD_TIME
    switch_clearance_s: float = SWITCH_CLEARANCE
    max_steps: int = MAX_STEPS
    run_id: str | None = None
    arrival_rate: float | None = None

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        if not isinstance(self.method, str) or self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if not isinstance(self.objective, str) or self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        _validate_non_negative("switch_time", self.switch_time)
        if not _is_int(self.seed):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        if self.ga_config is not None and not isinstance(self.ga_config, GAConfig):
            raise ValueError(f"ga_config must be None or a GAConfig, got {self.ga_config!r}")
        if not _is_int(self.hybrid_max_codes) or self.hybrid_max_codes < 1:
            raise ValueError(f"hybrid_max_codes must be an int >= 1, got {self.hybrid_max_codes!r}")
        _validate_non_negative("release_lead_time", self.release_lead_time)
        _validate_non_negative("switch_clearance_s", self.switch_clearance_s)
        if not _is_int(self.max_steps) or self.max_steps < 1:
            raise ValueError(f"max_steps must be an int >= 1, got {self.max_steps!r}")
        if self.run_id is not None and (
            not isinstance(self.run_id, str)
            or not self.run_id.strip()
            or "/" in self.run_id
            or "\\" in self.run_id
        ):
            raise ValueError(
                f"run_id must be None or a non-empty str without '/' or '\\', got {self.run_id!r}"
            )
        if self.arrival_rate is not None:
            _validate_positive("arrival_rate", self.arrival_rate)


@dataclass(frozen=True)
class DecisionRecord:
    """One row of the raw decision log (specs/kpis.md)."""

    run_id: str
    time: float
    n_cars: int
    solver: str
    code: str
    decision_time_s: float


@dataclass(frozen=True)
class VehicleLogRow:
    """One row of the raw per-vehicle log (specs/kpis.md)."""

    run_id: str
    id: str
    lane: str
    movement: str
    arrival_time: float
    crossing_time: float
    planned_entry_time: float | None
    entry_time: float | None
    exit_time: float | None


@dataclass(frozen=True)
class RunResult:
    """Complete outcome and raw KPI logs of one controller run."""

    run_id: str
    method: str
    seed: int
    arrival_rate: float | None
    n_vehicles: int
    duration_s: float
    steps_run: int
    collisions: int
    teleports: int
    objective: str
    switch_time: float
    crossing_time: float | None
    ga_config: dict[str, Any] | None
    vehicle_log: list[VehicleLogRow]
    queue_log: list[tuple[float, str, int]]
    decision_log: list[DecisionRecord]


def ready_vehicles(
    vehicles: list[Vehicle],
    now: float,
    last_lane: str | None,
    free_at: float | None,
    switch_time: float,
) -> list[Vehicle]:
    """Return copies of ``vehicles`` with ``arrival_time`` replaced by each car's ready time.

    The ready time is the earliest time a vehicle can enter the junction given the
    current clock ``now`` and the last committed vehicle (``last_lane``, ``free_at``).
    Within each lane, ready times are kept strictly increasing in ``lane_queues`` order
    using ``TIE_STEP`` increments so lane order is preserved.

    Args:
        vehicles: Uncommitted vehicles with original arrival times; not modified.
        now: Current simulation time (s); finite and ``>= 0``.
        last_lane: Lane of the last committed car, or ``None`` if no car has crossed yet.
        free_at: Model release time (s) of the last committed car, or ``None`` (must be
            set if and only if ``last_lane`` is set, and finite when set).
        switch_time: Extra time (s) when switching lanes; finite and ``>= 0``.

    Returns:
        Copies of ``vehicles`` in the input order with updated ``arrival_time``.

    Raises:
        ValueError: If any parameter is invalid (the message names it) or two vehicles
            share the same ``id``.
    """
    _validate_non_negative("now", now)
    if (last_lane is None) != (free_at is None):
        raise ValueError(
            "last_lane and free_at must both be None or both be set, "
            f"got last_lane={last_lane!r}, free_at={free_at!r}"
        )
    if last_lane is not None:
        if not isinstance(last_lane, str) or last_lane not in LANES:
            raise ValueError(f"last_lane must be None or one of {LANES}, got {last_lane!r}")
        if not _is_real(free_at) or not math.isfinite(free_at):
            raise ValueError(f"free_at must be finite, got {free_at!r}")
    _validate_non_negative("switch_time", switch_time)

    queues = lane_queues(vehicles)
    ready_times: dict[str, float] = {}
    for lane, queue in queues.items():
        prev_ready: float | None = None
        gap = 0.0 if lane == last_lane else float(switch_time)
        for vehicle in queue:
            ready = max(float(vehicle.arrival_time), float(now))
            if free_at is not None:
                ready = max(ready, float(free_at) + gap)
            if prev_ready is not None and ready <= prev_ready:
                ready = prev_ready + TIE_STEP
            ready_times[vehicle.id] = ready
            prev_ready = ready

    return [replace(vehicle, arrival_time=ready_times[vehicle.id]) for vehicle in vehicles]


def solve_snapshot(
    vehicles: list[Vehicle],
    config: ControllerConfig,
    decision_index: int = 0,
    ready: list[Vehicle] | None = None,
) -> tuple[str, str, list[Vehicle], float]:
    """Solve one live snapshot and return ``(code, solver, order, decision_time_s)``.

    FCFS ranks cars by their original arrival times (``vehicles``), while the GA and
    brute force optimize the real junction state (``ready``). ``order`` is always
    decoded on ``ready`` (or ``vehicles`` when ``ready`` is ``None``).

    Args:
        vehicles: Snapshot vehicles with original arrival times; not modified.
        config: Controller configuration.
        decision_index: Zero-based replan index added to ``config.seed`` for the GA;
            must be an integer ``>= 0``.
        ready: Ready copies from ``ready_vehicles`` with the same vehicle ``id``s and
            lanes as ``vehicles``; ``None`` uses ``vehicles``. Not modified.

    Returns:
        ``(code, solver, order, decision_time_s)`` where ``solver`` is in ``SOLVERS``.

    Raises:
        ValueError: If ``decision_index`` is invalid, ``ready`` does not match
            ``vehicles``'s ids and lanes, or ``vehicles`` has duplicate ids.
    """
    if not _is_int(decision_index) or decision_index < 0:
        raise ValueError(f"decision_index must be an int >= 0, got {decision_index!r}")

    if ready is not None:
        expected = Counter((v.id, v.lane) for v in vehicles)
        actual = Counter((v.id, v.lane) for v in ready)
        if actual != expected:
            raise ValueError("ready must have the same vehicle ids and lanes as vehicles")

    if config.method == "fcfs":
        solver = "fcfs"
    elif config.method == "ga":
        solver = "ga"
    else:
        solver = "brute_force" if count_codes(vehicles) <= config.hybrid_max_codes else "ga"

    if not vehicles:
        return "", solver, [], 0.0

    effective_ready = vehicles if ready is None else ready
    t0 = time.perf_counter()
    if solver == "fcfs":
        code = fcfs(vehicles)
    elif solver == "ga":
        base_ga = config.ga_config if config.ga_config is not None else GAConfig()
        eff_ga = replace(
            base_ga,
            objective=config.objective,
            switch_time=config.switch_time,
            seed=config.seed + decision_index,
        )
        code = run_ga(effective_ready, eff_ga).best_code
    else:
        code = brute_force(
            effective_ready,
            objective=config.objective,
            switch_time=config.switch_time,
            max_codes=config.hybrid_max_codes,
        ).best_code
    decision_time_s = time.perf_counter() - t0

    order = decode(code, effective_ready)
    return code, solver, order, decision_time_s
