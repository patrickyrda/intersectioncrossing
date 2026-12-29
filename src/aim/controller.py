"""Passing-order controller: configuration, records, ready times, solver, loop and logs.

See ``specs/controller.md``. This module never imports ``traci`` or ``torch``: it talks to
SUMO exclusively through ``SumoEnv``'s public methods and to Seq2Seq through the
``seq2seq_predictor`` callable, so every pure helper and the control loop itself can be
unit-tested without SUMO or PyTorch installed.
"""

import csv
import json
import logging
import math
import numbers
import time
from collections import Counter
from collections.abc import Callable, Generator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from aim.brute_force import brute_force, count_codes
from aim.compatibility import vehicles_conflict
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, SWITCH_TIME, Passage, schedule
from aim.ga import GAConfig, run_ga
from aim.model import Vehicle, lane_queues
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
    "Seq2SeqPredictorFn",
    "SnapshotRecord",
    "VehicleLogRow",
    "control_steps",
    "ready_vehicles",
    "run_controller",
    "run_controllers",
    "save_run_logs",
    "solve_snapshot",
]

logger = logging.getLogger(__name__)

METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid", "seq2seq")
"""Live snapshot-solving methods accepted by ``ControllerConfig.method``."""

SOLVERS: tuple[str, ...] = ("fcfs", "ga", "brute_force", "seq2seq")
"""Algorithm values recorded in ``DecisionRecord.solver``."""

Seq2SeqPredictorFn = Callable[[list[Vehicle], float], str]
"""Seq2Seq model seen as a function ``(ready, switch_time) -> code``."""

HYBRID_MAX_CODES: int = 10_000
"""Largest ``count_codes(snapshot)`` that ``"hybrid"`` solves exactly with brute force."""

TIE_STEP: float = 0.01
"""Minimum increment (s) keeping ready times strictly increasing within a lane."""

RELEASE_LEAD_TIME: float = 3.0
"""Default lead time (s) before a vehicle's ready time at which it may be released."""

SWITCH_CLEARANCE: float = 0.0
"""Default extra margin (s) after a conflicting car leaves the junction."""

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
    record_snapshots: bool = False
    two_way: bool | None = None
    hold_when_full: bool = False
    seq2seq_predictor: Seq2SeqPredictorFn | None = None
    seq2seq_model_id: str | None = None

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
        for name in ("run_id", "seq2seq_model_id"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value
            ):
                raise ValueError(
                    f"{name} must be None or a non-empty str without '/' or '\\', got {value!r}"
                )
        if self.arrival_rate is not None:
            _validate_positive("arrival_rate", self.arrival_rate)
        if not isinstance(self.record_snapshots, bool):
            raise ValueError(f"record_snapshots must be a bool, got {self.record_snapshots!r}")
        if self.two_way is not None and not isinstance(self.two_way, bool):
            raise ValueError(f"two_way must be None or a bool, got {self.two_way!r}")
        if not isinstance(self.hold_when_full, bool):
            raise ValueError(f"hold_when_full must be a bool, got {self.hold_when_full!r}")
        predictor = self.seq2seq_predictor
        if not callable(predictor) and (predictor is not None or self.method == "seq2seq"):
            raise ValueError(
                "seq2seq_predictor must be a callable (or None if method is not 'seq2seq'), "
                f"got {predictor!r}"
            )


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
class SnapshotRecord:
    """Exact input and live decision of one replan (specs/snapshot_dataset.md)."""

    run_id: str
    decision_index: int
    time: float
    switch_time: float
    objective: str
    uncommitted: tuple[Vehicle, ...]
    ready: tuple[Vehicle, ...]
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
    two_way: bool | None = None
    snapshot_log: list[SnapshotRecord] = field(default_factory=list)
    connecting_length: float | None = None
    hold_when_full: bool = False
    seq2seq_model_id: str | None = None


def ready_vehicles(
    vehicles: list[Vehicle],
    now: float,
    passages: list[Passage],
    switch_time: float,
) -> list[Vehicle]:
    """Return copies of ``vehicles`` with ``arrival_time`` replaced by each car's ready time.

    The ready time is the earliest time a vehicle can enter the junction given the
    current clock ``now`` and every car of ``passages``, with the same rules as
    ``schedule``: a car waits for the release of a car of its own lane, and for the
    release plus ``switch_time`` of a conflicting car of another lane. A compatible car
    does not delay it.
    Within each lane, ready times are kept strictly increasing in ``lane_queues`` order
    using ``TIE_STEP`` increments so lane order is preserved.

    Args:
        vehicles: Uncommitted vehicles with original arrival times; not modified.
        now: Current simulation time (s); finite and ``>= 0``.
        passages: One ``Passage`` per car already released or that crossed recently, in
            any order; each ``release_time`` must be finite.
        switch_time: Extra time (s) after a conflicting car of another lane; finite and
            ``>= 0``.

    Returns:
        Copies of ``vehicles`` in the input order with updated ``arrival_time``.

    Raises:
        ValueError: If any parameter is invalid (the message names it) or two vehicles
            share the same ``id``.
    """
    _validate_non_negative("now", now)
    for passage in passages:
        if not _is_real(passage.release_time) or not math.isfinite(passage.release_time):
            raise ValueError(f"passages must have finite release times, got {passage!r}")
    _validate_non_negative("switch_time", switch_time)

    queues = lane_queues(vehicles)
    ready_times: dict[str, float] = {}
    for queue in queues.values():
        prev_ready: float | None = None
        for vehicle in queue:
            ready = max(float(vehicle.arrival_time), float(now))
            for passage in passages:
                if passage.vehicle.lane == vehicle.lane:
                    ready = max(ready, passage.release_time)
                elif vehicles_conflict(passage.vehicle, vehicle):
                    ready = max(ready, passage.release_time + switch_time)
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

    FCFS ranks cars by their original arrival times (``vehicles``), while the GA, brute
    force and Seq2Seq use the real junction state (``ready``). ``order`` is always
    decoded on ``ready`` (or ``vehicles`` when ``ready`` is ``None``). If the Seq2Seq
    predictor answers an invalid code, a warning is logged and FCFS solves the snapshot.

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

    if config.method == "hybrid":
        solver = "brute_force" if count_codes(vehicles) <= config.hybrid_max_codes else "ga"
    else:
        solver = config.method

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
    elif solver == "seq2seq":
        code = config.seq2seq_predictor(effective_ready, config.switch_time)
        try:
            decode(code, effective_ready)
        except ValueError as error:
            logger.warning("invalid Seq2Seq prediction, FCFS is used instead: %s", error)
            solver = "fcfs"
            code = fcfs(vehicles)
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


def control_steps(
    env: SumoEnv, config: ControllerConfig | None = None
) -> Generator[None, None, RunResult]:
    """Drive an already-started ``SumoEnv`` until done or ``config.max_steps`` steps.

    Pauses before each step, so that several controllers can take turns: each ``next()``
    runs until the next pause, and the last one ends the generator with its result.

    Applies event-driven replanning from the real junction state (via ``ready_vehicles``)
    and releases together the cars that do not conflict: a car goes only when it conflicts
    with no car still held ahead of it in the plan and no released car of another lane
    that has not left the junction. With ``hold_when_full``, a car that has no room after
    the junction stays held too, and only holds the cars behind it in its lane. Does not
    start or close ``env``.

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
    plan_order: list[Vehicle] = []
    known_ids: set[str] = set()
    planned_entry_times: dict[str, float] = {}
    decision_log: list[DecisionRecord] = []
    snapshot_log: list[SnapshotRecord] = []
    crossed: list[tuple[Passage, float]] = []
    steps_run = 0
    duration_s = 0.0

    while not env.is_done() and steps_run < cfg.max_steps:
        yield  # pause until the next turn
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

        # 3. Retire exited committed vehicles
        still_committed: list[Vehicle] = []
        for car in committed_order:
            if car.id in waiting_by_id or car.id in in_junction:
                still_committed.append(car)
            else:
                entry = entries.get(car.id)
                if entry is not None:
                    crossed.append((Passage(car, entry, entry + car.crossing_time), t))
        committed_order = still_committed
        crossed = [
            (p, left)
            for p, left in crossed
            if t < max(p.release_time + cfg.switch_time, left + cfg.switch_clearance_s)
        ]
        committed_ids = {c.id for c in committed_order}
        for r in records:
            if r.id in in_junction and r.id not in committed_ids:  # entered without release
                committed_order.append(
                    Vehicle(r.id, r.lane, r.movement, r.arrival_time, r.crossing_time)
                )

        # 4. Register and hold newly detected vehicles
        newly_detected_ids: set[str] = set()
        for vehicle in waiting:
            if vehicle.id not in known_ids:
                known_ids.add(vehicle.id)
                newly_detected_ids.add(vehicle.id)
                held = env.hold_vehicle(vehicle.id)
                if not held:
                    committed_order.append(vehicle)

        # 5. Filter uncommitted vehicles
        committed_ids = {v.id for v in committed_order}
        uncommitted = [v for v in waiting if v.id not in committed_ids]
        uncommitted_ids = {v.id for v in uncommitted}
        plan_order = [v for v in plan_order if v.id in uncommitted_ids]

        # 6. Event-driven replan
        if any(v.id in newly_detected_ids for v in uncommitted):
            passages = [p for p, _ in crossed]
            for car in committed_order:
                entry = entries.get(car.id)
                if entry is None:
                    entry = planned_entry_times.get(car.id, car.arrival_time)
                passages.append(Passage(car, entry, entry + car.crossing_time))
            ready = ready_vehicles(
                uncommitted, now=t, passages=passages, switch_time=cfg.switch_time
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
            if cfg.record_snapshots:
                snapshot_log.append(
                    SnapshotRecord(
                        run_id=run_id,
                        decision_index=len(decision_log) - 1,
                        time=t,
                        switch_time=cfg.switch_time,
                        objective=cfg.objective,
                        uncommitted=tuple(uncommitted),
                        ready=tuple(ready),
                        solver=solver,
                        code=code,
                        decision_time_s=decision_time_s,
                    )
                )
            for passage in schedule(plan_order, switch_time=cfg.switch_time):
                planned_entry_times[passage.vehicle.id] = passage.entry_time

        # 7. Release every car that conflicts with nobody ahead of it
        waiting_ahead: list[Vehicle] = []
        no_room: list[Vehicle] = []  # held because the connecting road is full
        for v in plan_order:
            on_time = t + _TIME_TOL >= v.arrival_time - cfg.release_lead_time
            if cfg.hold_when_full:
                full = on_time and not env.has_room(v, committed_order)
                if full or any(c.lane == v.lane for c in no_room):
                    no_room.append(v)  # not in waiting_ahead: the other lanes can go
                    continue
            held_ahead = any(vehicles_conflict(w, v) for w in waiting_ahead)
            committed = any(c.lane != v.lane and vehicles_conflict(c, v) for c in committed_order)
            just_left = any(
                p.vehicle.lane != v.lane
                and vehicles_conflict(p.vehicle, v)
                and t + _TIME_TOL < left + cfg.switch_clearance_s
                for p, left in crossed
            )
            if on_time and not (held_ahead or committed or just_left):
                env.release_vehicle(v.id)
                committed_order.append(v)  # the next cars of the plan are checked against it
            else:
                waiting_ahead.append(v)
        plan_order = [v for v in plan_order if v not in committed_order]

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
        two_way=cfg.two_way,
        snapshot_log=snapshot_log,
        hold_when_full=cfg.hold_when_full,
        seq2seq_model_id=cfg.seq2seq_model_id,
    )


def run_controllers(runs: list[tuple[SumoEnv, ControllerConfig | None]]) -> list[RunResult]:
    """Run one controller per environment, one step each in turn, until all are finished.

    Args:
        runs: The environment and the settings of each controller (see ``control_steps``).
            The environment that moves the simulation must be first.

    Returns:
        The ``RunResult`` of each controller, in the order of ``runs``.

    Raises:
        SumoError: If an environment is not running or a SUMO/TraCI error occurs.
    """
    loops = [control_steps(env, config) for env, config in runs]
    results: dict[int, RunResult] = {}
    while len(results) < len(loops):
        for i, loop in enumerate(loops):
            if i not in results:
                try:
                    next(loop)
                except StopIteration as finished:
                    results[i] = finished.value
    return [results[i] for i in range(len(loops))]


def run_controller(env: SumoEnv, config: ControllerConfig | None = None) -> RunResult:
    """Run one controller alone until the end: ``run_controllers`` with a single pair.

    Args:
        env: Running ``SumoEnv`` (or compatible test double).
        config: Controller settings; ``None`` uses ``ControllerConfig()``.

    Returns:
        A ``RunResult`` with run metadata and raw KPI logs.

    Raises:
        SumoError: If ``env`` is not running or a SUMO/TraCI error occurs.
    """
    return run_controllers([(env, config)])[0]


def _csv_opt(value: float | None) -> float | str:
    """Format an optional float for CSV: empty string when ``None``."""
    return "" if value is None else value


def _vehicle_to_dict(vehicle: Vehicle) -> dict[str, Any]:
    """Serialize a ``Vehicle`` to the snapshot JSONL dict schema."""
    return {
        "id": vehicle.id,
        "lane": vehicle.lane,
        "movement": vehicle.movement,
        "arrival_time": vehicle.arrival_time,
        "crossing_time": vehicle.crossing_time,
    }


def save_run_logs(result: RunResult, out_dir: str | Path = "sumo_output") -> dict[str, Path]:
    """Write the raw KPI log files of ``result`` into ``<out_dir>/<result.run_id>``.

    Writes ``vehicles.csv``, ``queues.csv``, ``decisions.csv`` and ``run.json`` (including
    ``two_way``, ``connecting_length``, ``hold_when_full`` and ``seq2seq_model_id``). When
    ``result.snapshot_log`` is non-empty, also writes ``snapshots.jsonl``. Overwrites
    existing files so re-running the same ``run_id`` never appends duplicate rows. Uses
    only the Python standard library.

    Args:
        result: Completed ``RunResult`` from ``run_controller``.
        out_dir: Base output directory (default ``"sumo_output"``).

    Returns:
        Mapping ``{"vehicles": ..., "queues": ..., "decisions": ..., "run": ...}`` of
        the written file paths, plus ``"snapshots"`` iff ``result.snapshot_log`` is
        non-empty.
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
        "two_way": result.two_way,
        "n_vehicles": result.n_vehicles,
        "duration_s": result.duration_s,
        "collisions": result.collisions,
        "teleports": result.teleports,
        "objective": result.objective,
        "switch_time": result.switch_time,
        "crossing_time": result.crossing_time,
        "ga_config": result.ga_config,
        "connecting_length": result.connecting_length,
        "hold_when_full": result.hold_when_full,
        "seq2seq_model_id": result.seq2seq_model_id,
    }
    run_path.write_text(json.dumps(run_payload, indent=2) + "\n", encoding="utf-8")

    paths: dict[str, Path] = {
        "vehicles": vehicles_path,
        "queues": queues_path,
        "decisions": decisions_path,
        "run": run_path,
    }

    if result.snapshot_log:
        snapshots_path = run_dir / "snapshots.jsonl"
        with snapshots_path.open("w", encoding="utf-8") as fh:
            for snap in result.snapshot_log:
                snap_payload = {
                    "run_id": snap.run_id,
                    "decision_index": snap.decision_index,
                    "time": snap.time,
                    "switch_time": snap.switch_time,
                    "objective": snap.objective,
                    "uncommitted": [_vehicle_to_dict(v) for v in snap.uncommitted],
                    "ready": [_vehicle_to_dict(v) for v in snap.ready],
                    "solver": snap.solver,
                    "code": snap.code,
                    "decision_time_s": snap.decision_time_s,
                }
                fh.write(json.dumps(snap_payload) + "\n")
        paths["snapshots"] = snapshots_path

    return paths
