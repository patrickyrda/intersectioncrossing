"""Passing-order controller: configuration, records, ready times, solver, loop and logs.

See ``specs/controller.md``. This module never imports ``traci``: it talks to SUMO
exclusively through ``SumoEnv``'s public methods, so every pure helper and the control
loop itself can be unit-tested without SUMO installed.
"""

import csv
import json
import math
import numbers
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from aim.brute_force import brute_force, count_codes
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, SWITCH_TIME, schedule
from aim.ga import GAConfig, run_ga
from aim.model import STAGE1_LANES, Vehicle, lane_queues
from aim.sumo_env import SumoEnv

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
    "run_controller",
    "save_run_logs",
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

_TIME_TOL: float = 1e-12
"""Tolerance (s) absorbing IEEE-754 rounding in release and switch-clearance time checks."""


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
        if not isinstance(last_lane, str) or last_lane not in STAGE1_LANES:
            raise ValueError(f"last_lane must be None or one of {STAGE1_LANES}, got {last_lane!r}")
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


def _junction_state(
    committed_order: list[Vehicle],
    entries: dict[str, float | None],
    planned_entry_times: dict[str, float],
    last_crossed: tuple[str, float] | None,
) -> tuple[str | None, float | None]:
    """Return ``(last_lane, free_at)`` for the next replan from committed or crossed cars."""
    if committed_order:
        last_lane: str | None = None
        free_at: float | None = None
        for car in committed_order:
            entry = entries.get(car.id)
            if entry is None:
                entry = planned_entry_times.get(car.id, car.arrival_time)
            release = entry + car.crossing_time
            if free_at is None or release >= free_at:
                last_lane = car.lane
                free_at = release
        return last_lane, free_at
    if last_crossed is not None:
        return last_crossed
    return None, None


def run_controller(env: SumoEnv, config: ControllerConfig | None = None) -> RunResult:
    """Drive an already-started ``SumoEnv`` until done or ``config.max_steps`` steps.

    Applies event-driven replanning from the real junction state (via ``ready_vehicles``)
    and enforces the chosen passing order with a zero-collision stage-1 lane interlock.
    Does not start or close ``env``.

    Args:
        env: Running ``SumoEnv`` (or compatible test double).
        config: Controller settings; ``None`` uses ``ControllerConfig()``.

    Returns:
        A ``RunResult`` with run metadata and raw KPI logs.

    Raises:
        SumoError: If ``env`` is not running or a SUMO/TraCI error occurs.
    """
    cfg = ControllerConfig() if config is None else config
    run_id = cfg.run_id if cfg.run_id is not None else f"{cfg.method}-s{cfg.seed}"

    committed_order: list[Vehicle] = []
    active_lane: str | None = None
    last_cleared_lane: str | None = None
    last_clear_time: float | None = None
    plan_order: list[Vehicle] = []
    known_ids: set[str] = set()
    planned_entry_times: dict[str, float] = {}
    decision_log: list[DecisionRecord] = []
    last_crossed: tuple[str, float] | None = None
    steps_run = 0
    duration_s = 0.0

    while not env.is_done() and steps_run < cfg.max_steps:
        # 1. Advance
        step_info = env.step()
        t = step_info.time
        duration_s = t
        steps_run += 1

        # 2. Observe
        waiting = env.waiting_vehicles()
        waiting_by_id = {v.id: v for v in waiting}
        in_junction = set(env.junction_vehicles())
        records = env.vehicle_records()
        entries = {r.id: r.entry_time for r in records}
        lanes_by_id = (
            {c.id: c.lane for c in committed_order}
            | {v.id: v.lane for v in waiting}
            | {r.id: r.lane for r in records}
        )

        # 3. Retire exited committed vehicles
        still_committed: list[Vehicle] = []
        for car in committed_order:
            if car.id in waiting_by_id or car.id in in_junction:
                still_committed.append(car)
            else:
                entry = entries.get(car.id)
                if entry is not None:
                    release = entry + car.crossing_time
                    if last_crossed is None or release >= last_crossed[1]:
                        last_crossed = (car.lane, release)
        committed_order = still_committed
        if active_lane is not None and not committed_order and not in_junction:
            last_cleared_lane = active_lane
            last_clear_time = t
            active_lane = None

        # 4. Register and hold newly detected vehicles
        newly_detected_ids: set[str] = set()
        for vehicle in waiting:
            if vehicle.id not in known_ids:
                known_ids.add(vehicle.id)
                newly_detected_ids.add(vehicle.id)
                held = env.hold_vehicle(vehicle.id)
                if not held:
                    committed_order.append(vehicle)
                    active_lane = vehicle.lane

        # 5. Filter uncommitted vehicles
        committed_ids = {v.id for v in committed_order}
        uncommitted = [v for v in waiting if v.id not in committed_ids]
        uncommitted_ids = {v.id for v in uncommitted}
        plan_order = [v for v in plan_order if v.id in uncommitted_ids]

        # 6. Event-driven replan
        if any(v.id in newly_detected_ids for v in uncommitted):
            last_lane, free_at = _junction_state(
                committed_order, entries, planned_entry_times, last_crossed
            )
            ready = ready_vehicles(
                uncommitted,
                now=t,
                last_lane=last_lane,
                free_at=free_at,
                switch_time=cfg.switch_time,
            )
            code, solver, plan_order, decision_time_s = solve_snapshot(
                uncommitted,
                cfg,
                decision_index=len(decision_log),
                ready=ready,
            )
            decision_log.append(
                DecisionRecord(
                    run_id=run_id,
                    time=t,
                    n_cars=len(uncommitted),
                    solver=solver,
                    code=code,
                    decision_time_s=decision_time_s,
                )
            )
            for passage in schedule(plan_order, switch_time=cfg.switch_time):
                planned_entry_times[passage.vehicle.id] = passage.entry_time

        # 7. Enforce passing order (release eligible head cars)
        while plan_order:
            head = plan_order[0]
            if committed_order or in_junction:
                safe = active_lane == head.lane and all(
                    lanes_by_id.get(vid) == head.lane for vid in in_junction
                )
            else:
                safe = (
                    last_cleared_lane is None
                    or last_cleared_lane == head.lane
                    or (
                        last_clear_time is not None
                        and t + _TIME_TOL >= last_clear_time + cfg.switch_clearance_s
                    )
                )
            if not safe:
                break
            if t + _TIME_TOL < head.arrival_time - cfg.release_lead_time:
                break
            env.release_vehicle(head.id)
            plan_order.pop(0)
            committed_order.append(head)
            active_lane = head.lane

    final_records = sorted(env.vehicle_records(), key=lambda r: (r.arrival_time, r.id))
    vehicle_log = [
        VehicleLogRow(
            run_id=run_id,
            id=rec.id,
            lane=rec.lane,
            movement=rec.movement,
            arrival_time=rec.arrival_time,
            crossing_time=rec.crossing_time,
            planned_entry_time=planned_entry_times.get(rec.id),
            entry_time=rec.entry_time,
            exit_time=rec.exit_time,
        )
        for rec in final_records
    ]
    crossing_time = vehicle_log[0].crossing_time if vehicle_log else None

    ga_config_dict: dict[str, Any] | None
    if cfg.method in ("ga", "hybrid"):
        base_ga = cfg.ga_config if cfg.ga_config is not None else GAConfig()
        eff_base_ga = replace(
            base_ga,
            objective=cfg.objective,
            switch_time=cfg.switch_time,
            seed=cfg.seed,
        )
        ga_config_dict = asdict(eff_base_ga)
    else:
        ga_config_dict = None

    return RunResult(
        run_id=run_id,
        method=cfg.method,
        seed=cfg.seed,
        arrival_rate=cfg.arrival_rate,
        n_vehicles=len(vehicle_log),
        duration_s=duration_s,
        steps_run=steps_run,
        collisions=env.total_collisions,
        teleports=env.total_teleports,
        objective=cfg.objective,
        switch_time=cfg.switch_time,
        crossing_time=crossing_time,
        ga_config=ga_config_dict,
        vehicle_log=vehicle_log,
        queue_log=list(env.queue_records()),
        decision_log=decision_log,
    )


def _csv_opt(value: float | None) -> float | str:
    """Format an optional float for CSV: empty string when ``None``."""
    return "" if value is None else value


def save_run_logs(result: RunResult, out_dir: str | Path = "sumo_output") -> dict[str, Path]:
    """Write the four raw KPI log files of ``result`` into ``<out_dir>/<result.run_id>``.

    Overwrites existing files so re-running the same ``run_id`` never appends duplicate
    rows. Uses only the Python standard library.

    Args:
        result: Completed ``RunResult`` from ``run_controller``.
        out_dir: Base output directory (default ``"sumo_output"``).

    Returns:
        Mapping ``{"vehicles": ..., "queues": ..., "decisions": ..., "run": ...}`` of
        the written file paths.
    """
    run_dir = Path(out_dir) / result.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    vehicles_path = run_dir / "vehicles.csv"
    with vehicles_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "run_id",
                "id",
                "lane",
                "movement",
                "arrival_time",
                "crossing_time",
                "planned_entry_time",
                "entry_time",
                "exit_time",
            ]
        )
        for row in result.vehicle_log:
            writer.writerow(
                [
                    row.run_id,
                    row.id,
                    row.lane,
                    row.movement,
                    row.arrival_time,
                    row.crossing_time,
                    _csv_opt(row.planned_entry_time),
                    _csv_opt(row.entry_time),
                    _csv_opt(row.exit_time),
                ]
            )

    queues_path = run_dir / "queues.csv"
    with queues_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_id", "time", "lane", "queue_length"])
        for sample_time, lane, queue_length in result.queue_log:
            writer.writerow([result.run_id, sample_time, lane, queue_length])

    decisions_path = run_dir / "decisions.csv"
    with decisions_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_id", "time", "n_cars", "solver", "code", "decision_time_s"])
        for decision in result.decision_log:
            writer.writerow(
                [
                    decision.run_id,
                    decision.time,
                    decision.n_cars,
                    decision.solver,
                    decision.code,
                    decision.decision_time_s,
                ]
            )

    run_path = run_dir / "run.json"
    run_payload = {
        "run_id": result.run_id,
        "method": result.method,
        "seed": result.seed,
        "arrival_rate": result.arrival_rate,
        "n_vehicles": result.n_vehicles,
        "duration_s": result.duration_s,
        "collisions": result.collisions,
        "teleports": result.teleports,
        "objective": result.objective,
        "switch_time": result.switch_time,
        "crossing_time": result.crossing_time,
        "ga_config": result.ga_config,
    }
    run_path.write_text(json.dumps(run_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "vehicles": vehicles_path,
        "queues": queues_path,
        "decisions": decisions_path,
        "run": run_path,
    }
