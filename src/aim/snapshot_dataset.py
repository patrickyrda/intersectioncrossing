"""Snapshot dataset: read, normalize, filter, deduplicate and label live SUMO snapshots.

See ``specs/snapshot_dataset.md`` (#2 through #5). Never imports ``traci`` or SUMO and
never mutates input objects. Output tables use ``SNAPSHOT_COLUMNS`` and round-trip
directly through ``aim.dataset.save_dataset`` and ``aim.dataset.load_dataset``.
"""

import dataclasses
import json
import math
import numbers
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aim.brute_force import brute_force, count_codes
from aim.controller import HYBRID_MAX_CODES, SnapshotRecord
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, evaluate
from aim.ga import GAConfig, run_ga
from aim.model import Vehicle

__all__ = [
    "DEFAULT_BRUTE_FORCE_MAX_CODES",
    "DEFAULT_MIN_CARS",
    "DEFAULT_MIN_CODES",
    "LABEL_MODES",
    "SNAPSHOT_COLUMNS",
    "build_snapshot_dataset",
    "label_snapshot",
    "load_raw_snapshots",
    "normalize_snapshot_vehicles",
]

LABEL_MODES: tuple[str, ...] = ("hybrid", "both")
"""Supported offline labelling modes for ``label_snapshot`` and ``build_snapshot_dataset``."""

DEFAULT_BRUTE_FORCE_MAX_CODES: int = HYBRID_MAX_CODES
"""Maximum ``count_codes(vehicles)`` solved exactly by brute force during labelling."""

DEFAULT_MIN_CARS: int = 2
"""Default minimum number of vehicles in a snapshot kept by ``build_snapshot_dataset``."""

DEFAULT_MIN_CODES: int = 2
"""Default minimum number of valid codes in a snapshot kept by ``build_snapshot_dataset``."""

SNAPSHOT_COLUMNS: tuple[str, ...] = (
    "id",
    "source",
    "run_id",
    "source_method",
    "seed",
    "decision_index",
    "snapshot_time",
    "n_cars",
    "n_codes",
    "two_way",
    "arrival_rate",
    "crossing_time",
    "switch_time",
    "objective",
    "vehicles",
    "fcfs_code",
    "fcfs_fitness",
    "best_code",
    "best_fitness",
    "gain_pct",
    "label_source",
    "optimal_code",
    "optimal_fitness",
    "ga_is_optimal",
    "live_solver",
    "live_code",
    "label_runtime_s",
    "ga_config",
)
"""Exact column order of the labelled snapshot dataset (specs/snapshot_dataset.md)."""

_OPTIMAL_TOL: float = 1e-9
"""Largest fitness gap for which the GA's best is counted as optimal."""

_REL_TIME_TOL: float = 1e-9
"""Tolerance (s) for tiny floating-point noise in ``v.arrival_time - snapshot_time``."""

_VEHICLE_KEYS: frozenset[str] = frozenset(
    {"id", "lane", "movement", "arrival_time", "crossing_time"}
)

_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "run_id",
        "decision_index",
        "time",
        "switch_time",
        "objective",
        "uncommitted",
        "ready",
        "solver",
        "code",
        "decision_time_s",
    }
)


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real number (a ``bool`` is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    """Return whether ``value`` is an integer (a ``bool`` is not)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_non_negative(name: str, value: object) -> float:
    """Return ``float(value)`` if finite and ``>= 0``, else raise ``ValueError``."""
    if not _is_real(value) or not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return float(value)


def _validate_objective(value: object) -> str:
    """Return ``value`` if it is a valid objective name, else raise ``ValueError``."""
    if not isinstance(value, str) or value not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {value!r}")
    return value


def _validate_label_mode(value: object) -> str:
    """Return ``value`` if it is a valid label mode, else raise ``ValueError``."""
    if not isinstance(value, str) or value not in LABEL_MODES:
        raise ValueError(f"label_mode must be one of {LABEL_MODES}, got {value!r}")
    return value


def _validate_brute_force_max_codes(value: object) -> int:
    """Return ``int(value)`` if it is an ``int >= 1`` (not ``bool``), else raise."""
    if not _is_int(value) or int(value) < 1:
        raise ValueError(f"brute_force_max_codes must be an int >= 1, got {value!r}")
    return int(value)


def _validate_ga_config(value: object) -> GAConfig | None:
    """Validate that ``ga_config`` is ``None`` or a ``GAConfig``."""
    if value is not None and not isinstance(value, GAConfig):
        raise ValueError(f"ga_config must be None or a GAConfig, got {value!r}")
    return value


def _infer_two_way(
    snapshot: SnapshotRecord, run_meta: dict[str, Any], vehicles: list[Vehicle]
) -> bool:
    """Infer whether ``snapshot`` came from a two-way (Stage 2) network."""
    if "two_way" in run_meta and run_meta["two_way"] is not None:
        return bool(run_meta["two_way"])
    return snapshot.run_id.startswith("two_way-") or any(
        v.lane in ("R", "D") or v.movement != "straight" for v in vehicles
    )


def _parse_vehicle(raw: object, field_name: str) -> Vehicle:
    """Reconstruct and validate one ``Vehicle`` from a raw JSON dict."""
    if not isinstance(raw, dict) or set(raw.keys()) != _VEHICLE_KEYS:
        raise ValueError(f"{field_name} entries must be vehicle dicts with {_VEHICLE_KEYS}")
    if (
        not isinstance(raw["id"], str)
        or not isinstance(raw["lane"], str)
        or not isinstance(raw["movement"], str)
        or not _is_real(raw["arrival_time"])
        or not _is_real(raw["crossing_time"])
    ):
        raise ValueError(f"invalid vehicle field types in {field_name}: {raw!r}")
    return Vehicle(
        id=raw["id"],
        lane=raw["lane"],
        movement=raw["movement"],
        arrival_time=float(raw["arrival_time"]),
        crossing_time=float(raw["crossing_time"]),
    )


def normalize_snapshot_vehicles(ready: list[Vehicle], snapshot_time: float) -> list[Vehicle]:
    """Shift ``ready`` vehicles by ``-snapshot_time`` and return copies in FCFS order.

    Args:
        ready: Ready vehicles from a snapshot; not modified.
        snapshot_time: Simulation time ``t`` of the snapshot (s); finite and ``>= 0``.

    Returns:
        Copies of ``ready`` with ``arrival_time`` shifted relative to ``snapshot_time``
        (tiny negative floating-point noise clamped to ``0.0``), ordered by FCFS of the
        shifted vehicles.

    Raises:
        ValueError: If ``snapshot_time`` is invalid, any ready vehicle has
            ``arrival_time - snapshot_time < -1e-9``, or two vehicles share an ``id``.
    """
    t0 = _validate_non_negative("snapshot_time", snapshot_time)
    shifted: list[Vehicle] = []
    for vehicle in ready:
        rel = vehicle.arrival_time - t0
        if rel < -_REL_TIME_TOL:
            raise ValueError(
                f"ready vehicle {vehicle.id!r} has arrival_time {vehicle.arrival_time!r} "
                f"< snapshot_time {t0!r}"
            )
        shifted.append(dataclasses.replace(vehicle, arrival_time=max(0.0, rel)))
    return decode(fcfs(shifted), shifted)


def load_raw_snapshots(run_dir: str | Path) -> tuple[dict[str, Any], list[SnapshotRecord]]:
    """Read ``<run_dir>/run.json`` and ``<run_dir>/snapshots.jsonl`` into records.

    Args:
        run_dir: Directory written by ``save_run_logs`` containing ``run.json`` and
            ``snapshots.jsonl``.

    Returns:
        ``(run_meta, snapshots)`` where ``run_meta`` is the parsed ``run.json`` dict
        and ``snapshots`` is the list of reconstructed ``SnapshotRecord`` instances.

    Raises:
        FileNotFoundError: If ``run.json`` or ``snapshots.jsonl`` is missing.
        ValueError: If JSON is malformed, a required field is missing, ``decision_index``
            is invalid, or any vehicle entry is invalid.
    """
    base = Path(run_dir)
    run_path = base / "run.json"
    snapshots_path = base / "snapshots.jsonl"
    if not run_path.is_file():
        raise FileNotFoundError(f"missing run.json in {base}")
    if not snapshots_path.is_file():
        raise FileNotFoundError(f"missing snapshots.jsonl in {base}")

    run_meta = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(run_meta, dict):
        raise ValueError(f"run.json must contain a JSON object, got {type(run_meta).__name__}")

    snapshots: list[SnapshotRecord] = []
    with snapshots_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            if not isinstance(raw, dict):
                raise ValueError(f"snapshots.jsonl line {line_no} must be a JSON object")
            missing = _SNAPSHOT_KEYS - set(raw.keys())
            if missing:
                raise ValueError(f"snapshots.jsonl line {line_no} missing keys: {sorted(missing)}")

            decision_index = raw["decision_index"]
            if not _is_int(decision_index) or int(decision_index) < 0:
                raise ValueError(f"decision_index must be an int >= 0, got {decision_index!r}")

            snap_time = _validate_non_negative("time", raw["time"])
            switch_time = _validate_non_negative("switch_time", raw["switch_time"])
            decision_time_s = _validate_non_negative("decision_time_s", raw["decision_time_s"])

            for str_key in ("run_id", "objective", "solver", "code"):
                if not isinstance(raw[str_key], str):
                    raise ValueError(f"{str_key} must be a str, got {raw[str_key]!r}")

            raw_uncommitted = raw["uncommitted"]
            raw_ready = raw["ready"]
            if not isinstance(raw_uncommitted, list):
                raise ValueError("uncommitted must be a list of vehicle dicts")
            if not isinstance(raw_ready, list):
                raise ValueError("ready must be a list of vehicle dicts")

            uncommitted = tuple(_parse_vehicle(v, "uncommitted") for v in raw_uncommitted)
            ready = tuple(_parse_vehicle(v, "ready") for v in raw_ready)

            snapshots.append(
                SnapshotRecord(
                    run_id=raw["run_id"],
                    decision_index=int(decision_index),
                    time=snap_time,
                    switch_time=switch_time,
                    objective=raw["objective"],
                    uncommitted=uncommitted,
                    ready=ready,
                    solver=raw["solver"],
                    code=raw["code"],
                    decision_time_s=decision_time_s,
                )
            )
    return run_meta, snapshots


def label_snapshot(
    snapshot: SnapshotRecord,
    run_meta: dict[str, Any],
    *,
    objective: str | None = None,
    switch_time: float | None = None,
    ga_config: GAConfig | None = None,
    brute_force_max_codes: int = DEFAULT_BRUTE_FORCE_MAX_CODES,
    label_mode: str = "hybrid",
    ga_seed: int | None = None,
) -> dict[str, Any]:
    """Relabel one ``SnapshotRecord`` offline from its normalized ``ready`` vehicles.

    Args:
        snapshot: Raw live snapshot record; not modified.
        run_meta: Parsed ``run.json`` metadata for the source run; not modified.
        objective: Objective override; ``None`` uses ``snapshot.objective``.
        switch_time: Switch-time override (s); ``None`` uses ``snapshot.switch_time``.
        ga_config: Base GA configuration; ``None`` uses ``GAConfig()``.
        brute_force_max_codes: Max ``count_codes(vehicles)`` solved exactly by brute force.
        label_mode: ``"hybrid"`` (brute force when small, else GA) or ``"both"`` (always
            runs GA and also runs brute force when small to record ``ga_is_optimal``).
        ga_seed: Optional deterministic GA seed; ``None`` derives
            ``int(run_meta.get("seed", 0)) * 100_000 + snapshot.decision_index``.

    Returns:
        A plain dict matching ``SNAPSHOT_COLUMNS`` in exact order.

    Raises:
        ValueError: If any argument or snapshot field is invalid (the message names it).
    """
    eff_label_mode = _validate_label_mode(label_mode)
    eff_bf_max = _validate_brute_force_max_codes(brute_force_max_codes)
    eff_objective = _validate_objective(snapshot.objective if objective is None else objective)
    eff_switch_time = _validate_non_negative(
        "switch_time", snapshot.switch_time if switch_time is None else switch_time
    )
    if ga_seed is not None and not _is_int(ga_seed):
        raise ValueError(f"ga_seed must be None or an int, got {ga_seed!r}")
    base_ga = _validate_ga_config(ga_config)
    if not _is_int(snapshot.decision_index) or int(snapshot.decision_index) < 0:
        raise ValueError(f"decision_index must be an int >= 0, got {snapshot.decision_index!r}")

    vehicles = normalize_snapshot_vehicles(list(snapshot.ready), snapshot.time)
    n_cars = len(vehicles)
    n_codes = count_codes(vehicles)

    fcfs_code = fcfs(vehicles)
    fcfs_fitness = evaluate(fcfs_code, vehicles, eff_objective, eff_switch_time)

    run_seed = int(run_meta.get("seed", 0))
    eff_seed = (
        run_seed * 100_000 + int(snapshot.decision_index) if ga_seed is None else int(ga_seed)
    )
    eff_ga = dataclasses.replace(
        GAConfig() if base_ga is None else base_ga,
        objective=eff_objective,
        switch_time=eff_switch_time,
        seed=eff_seed,
    )

    use_bf = n_codes <= eff_bf_max
    optimal_code: str | None = None
    optimal_fitness: float | None = None
    ga_is_optimal: bool | None = None
    ga_config_out: dict[str, Any] | None = None

    if eff_label_mode == "hybrid":
        if use_bf:
            t0 = time.perf_counter()
            bf = brute_force(vehicles, eff_objective, eff_switch_time, max_codes=eff_bf_max)
            bf_runtime_s = time.perf_counter() - t0
            label_source = "brute_force"
            best_code = optimal_code = bf.best_code
            best_fitness = optimal_fitness = bf.best_fitness
            label_runtime_s = bf_runtime_s
        else:
            ga = run_ga(vehicles, eff_ga)
            label_source = "ga"
            best_code = ga.best_code
            best_fitness = ga.best_fitness
            ga_config_out = dataclasses.asdict(eff_ga)
            label_runtime_s = ga.runtime_s
    else:
        ga = run_ga(vehicles, eff_ga)
        ga_config_out = dataclasses.asdict(eff_ga)
        if use_bf:
            t0 = time.perf_counter()
            bf = brute_force(vehicles, eff_objective, eff_switch_time, max_codes=eff_bf_max)
            bf_runtime_s = time.perf_counter() - t0
            label_source = "brute_force"
            best_code = optimal_code = bf.best_code
            best_fitness = optimal_fitness = bf.best_fitness
            ga_is_optimal = abs(ga.best_fitness - bf.best_fitness) <= _OPTIMAL_TOL
            label_runtime_s = ga.runtime_s + bf_runtime_s
        else:
            label_source = "ga"
            best_code = ga.best_code
            best_fitness = ga.best_fitness
            label_runtime_s = ga.runtime_s

    two_way = _infer_two_way(snapshot, run_meta, vehicles)
    gain_pct = 0.0 if fcfs_fitness == 0 else 100.0 * (fcfs_fitness - best_fitness) / fcfs_fitness

    return {
        "id": f"{snapshot.run_id}-d{snapshot.decision_index}",
        "source": "sumo_snapshot",
        "run_id": snapshot.run_id,
        "source_method": run_meta["method"],
        "seed": run_seed,
        "decision_index": int(snapshot.decision_index),
        "snapshot_time": float(snapshot.time),
        "n_cars": n_cars,
        "n_codes": n_codes,
        "two_way": two_way,
        "arrival_rate": run_meta.get("arrival_rate"),
        "crossing_time": vehicles[0].crossing_time if vehicles else None,
        "switch_time": eff_switch_time,
        "objective": eff_objective,
        "vehicles": [dataclasses.asdict(v) for v in vehicles],
        "fcfs_code": fcfs_code,
        "fcfs_fitness": fcfs_fitness,
        "best_code": best_code,
        "best_fitness": best_fitness,
        "gain_pct": gain_pct,
        "label_source": label_source,
        "optimal_code": optimal_code,
        "optimal_fitness": optimal_fitness,
        "ga_is_optimal": ga_is_optimal,
        "live_solver": snapshot.solver,
        "live_code": snapshot.code,
        "label_runtime_s": label_runtime_s,
        "ga_config": ga_config_out,
    }


def build_snapshot_dataset(
    run_dirs: Sequence[str | Path],
    *,
    min_cars: int = DEFAULT_MIN_CARS,
    max_cars: int | None = None,
    min_codes: int = DEFAULT_MIN_CODES,
    deduplicate: bool = True,
    objective: str | None = None,
    switch_time: float | None = None,
    ga_config: GAConfig | None = None,
    brute_force_max_codes: int = DEFAULT_BRUTE_FORCE_MAX_CODES,
    label_mode: str = "hybrid",
) -> pd.DataFrame:
    """Load, filter, deduplicate and label raw SUMO snapshots into a DataFrame.

    Args:
        run_dirs: Run directories containing ``run.json`` and ``snapshots.jsonl``,
            processed in caller order.
        min_cars: Minimum vehicles in a kept snapshot (``int >= 0``).
        max_cars: Maximum vehicles in a kept snapshot (``None`` or ``int >= min_cars``).
        min_codes: Minimum valid codes in a kept snapshot (``int >= 1``).
        deduplicate: Drop snapshots sharing the same
            ``(two_way, switch_time, objective, rounded vehicle sequence)`` key.
        objective: Optional objective override passed to ``label_snapshot``.
        switch_time: Optional switch-time override passed to ``label_snapshot``.
        ga_config: Optional base GA config passed to ``label_snapshot``.
        brute_force_max_codes: Max codes solved by brute force.
        label_mode: ``"hybrid"`` or ``"both"``.

    Returns:
        A ``pd.DataFrame`` with columns ``SNAPSHOT_COLUMNS`` in exact order (empty
        with the same columns if ``run_dirs`` is empty or no snapshot passes filters).

    Raises:
        ValueError: If any parameter is invalid (the message names it).
        FileNotFoundError: If any run directory is missing ``run.json`` or
            ``snapshots.jsonl``.
    """
    if not _is_int(min_cars) or int(min_cars) < 0:
        raise ValueError(f"min_cars must be an int >= 0, got {min_cars!r}")
    eff_min_cars = int(min_cars)
    if max_cars is not None and (not _is_int(max_cars) or int(max_cars) < eff_min_cars):
        raise ValueError(f"max_cars must be None or an int >= min_cars, got {max_cars!r}")
    eff_max_cars = None if max_cars is None else int(max_cars)
    if not _is_int(min_codes) or int(min_codes) < 1:
        raise ValueError(f"min_codes must be an int >= 1, got {min_codes!r}")
    eff_min_codes = int(min_codes)
    if not isinstance(deduplicate, bool):
        raise ValueError(f"deduplicate must be a bool, got {deduplicate!r}")
    if objective is not None:
        _validate_objective(objective)
    if switch_time is not None:
        _validate_non_negative("switch_time", switch_time)
    _validate_ga_config(ga_config)
    eff_bf_max = _validate_brute_force_max_codes(brute_force_max_codes)
    eff_label_mode = _validate_label_mode(label_mode)

    seen_keys: set[tuple[Any, ...]] = set()
    rows: list[dict[str, Any]] = []

    for run_dir in run_dirs:
        run_meta, snapshots = load_raw_snapshots(run_dir)
        for snap in snapshots:
            vehicles = normalize_snapshot_vehicles(list(snap.ready), snap.time)
            if len(vehicles) < eff_min_cars:
                continue
            if eff_max_cars is not None and len(vehicles) > eff_max_cars:
                continue
            if count_codes(vehicles) < eff_min_codes:
                continue

            eff_objective = _validate_objective(snap.objective if objective is None else objective)
            eff_switch_time = _validate_non_negative(
                "switch_time", snap.switch_time if switch_time is None else switch_time
            )
            two_way = _infer_two_way(snap, run_meta, vehicles)

            if deduplicate:
                dedup_key = (
                    two_way,
                    round(eff_switch_time, 9),
                    eff_objective,
                    tuple(
                        (v.lane, v.movement, round(v.arrival_time, 2), round(v.crossing_time, 4))
                        for v in vehicles
                    ),
                )
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

            rows.append(
                label_snapshot(
                    snap,
                    run_meta,
                    objective=objective,
                    switch_time=switch_time,
                    ga_config=ga_config,
                    brute_force_max_codes=eff_bf_max,
                    label_mode=eff_label_mode,
                )
            )

    return pd.DataFrame(rows, columns=list(SNAPSHOT_COLUMNS))
