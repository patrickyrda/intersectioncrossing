"""Offline and live SUMO Seq2Seq evaluation, test-split loader and report writer.

See ``specs/seq2seq_eval.md`` (#1, #2, #3 and #4). Never imports ``traci`` or ``torch``:
offline functions take a predictor object and live SUMO functions delegate to
``aim.runner.run_one``, so unit tests run without PyTorch or SUMO.
"""

import dataclasses
import json
import math
import numbers
import random
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aim import runner as _runner
from aim.controller import RunResult
from aim.dataset import load_dataset
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import evaluate
from aim.ga import GAConfig, run_ga
from aim.model import Vehicle
from aim.runner import RUN_METHODS, run_one
from aim.seq2seq_data import split_dataset

__all__ = [
    "OfflineEvalResult",
    "SumoEvalResult",
    "evaluate_offline",
    "evaluate_sumo",
    "load_test_split",
    "save_eval_report",
    "summarize_sumo_run",
]

_ORIGINAL_RUN_ONE = run_one
"""Original ``aim.runner.run_one`` reference, used to honor patches on either module."""

_FITNESS_TOL: float = 1e-9
"""Tolerance for matching target fitness or beating/tying FCFS fitness."""

_REQUIRED_EVAL_COLUMNS: tuple[str, ...] = ("vehicles", "switch_time", "objective")
"""Columns always required on ``test_df`` in addition to ``target_col``."""


def _unique_scalar(df: pd.DataFrame, col: str, cast: Callable[[Any], Any]) -> Any:
    """Return the single unique non-null value in ``df[col]`` cast via ``cast``, else ``None``."""
    if col not in df.columns:
        return None
    values = df[col].dropna().unique()
    if len(values) != 1:
        return None
    return cast(values[0])


def _seed_set(df: pd.DataFrame) -> set[int]:
    """Return the set of unique integer seeds present in ``df['seed']``, or empty set."""
    if "seed" not in df.columns:
        return set()
    return {int(seed) for seed in df["seed"].dropna().unique()}


def _pct_gain(ref: float, value: float) -> float:
    """Return percentage improvement of ``value`` over ``ref`` (positive = better)."""
    if ref == 0.0:
        return 0.0
    return 100.0 * (ref - value) / ref


def _pct_gap(ref: float, value: float) -> float:
    """Return percentage distance of ``value`` above ``ref`` (0.0 = matches ref)."""
    if ref == 0.0:
        return 0.0
    return 100.0 * (value - ref) / ref


def _time_stats_ms(values_ms: list[float]) -> dict[str, float]:
    """Return mean, median, p95 and max summary statistics in milliseconds."""
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _optional_stat(values: list[float], fn: Callable[[Any], Any]) -> float | None:
    """Apply ``fn`` to ``values`` and cast to ``float``, or return ``None`` if empty."""
    if not values:
        return None
    return float(fn(values))


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real number (a ``bool`` is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    """Return whether ``value`` is an integer (a ``bool`` is not)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _sample_std(values: list[float]) -> float:
    """Return sample standard deviation (``ddof=1``), or ``0.0`` when fewer than 2 values."""
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def _resolve_model_id(model_path: str | Path, rows: list[dict[str, Any]]) -> str:
    """Return ``seq2seq_model_id`` from executed seq2seq rows, else the checkpoint folder name."""
    for row in rows:
        if row.get("method") == "seq2seq" and row.get("seq2seq_model_id"):
            return str(row["seq2seq_model_id"])
    path = Path(model_path)
    resolved_dir = path.parent if path.is_file() or path.suffix == ".pt" else path
    return resolved_dir.name or str(path)


def load_test_split(
    model_dir: str | Path,
    dataset_path: str | Path | None = None,
) -> tuple[pd.DataFrame, set[int], dict[str, Any]]:
    """Reconstruct the exact held-out test split used during training with zero leakage.

    Accepts either a checkpoint directory or its ``weights.pt`` file, reloads the
    training dataset, replays ``split_dataset`` with the saved ``train_config``,
    and checks that the resulting split sizes match ``metrics.json``.

    Args:
        model_dir: Checkpoint folder (e.g. ``models/v1``) or its ``weights.pt`` file.
        dataset_path: Optional override for ``config.json["metadata"]["dataset_path"]``.

    Returns:
        ``(test_df, all_dataset_seeds, meta)`` where ``all_dataset_seeds`` holds every
        seed present in the dataset and ``meta`` carries ``dataset_path``,
        ``target_col``, ``group_col``, ``split_seed``, ``two_way``, ``objective``,
        ``switch_time`` and ``seen_train_val_seeds``.

    Raises:
        FileNotFoundError: If ``config.json``, ``metrics.json`` or the dataset file is missing.
        ValueError: If no ``dataset_path`` can be resolved or ``split_sizes`` do not match.
    """
    path = Path(model_dir)
    resolved_dir = path.parent if path.is_file() or path.suffix == ".pt" else path
    config_path = resolved_dir / "config.json"
    metrics_path = resolved_dir / "metrics.json"
    for needed in (config_path, metrics_path):
        if not needed.is_file():
            raise FileNotFoundError(f"missing checkpoint file: {needed}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cfg_meta = config.get("metadata") if isinstance(config.get("metadata"), dict) else {}

    if dataset_path is not None:
        effective_dataset = Path(dataset_path)
    else:
        raw_path = cfg_meta.get("dataset_path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(
                "dataset_path must be provided when config.json has no metadata.dataset_path"
            )
        effective_dataset = Path(raw_path)

    if not effective_dataset.is_file():
        raise FileNotFoundError(f"dataset file not found: {effective_dataset}")

    df = load_dataset(effective_dataset)
    tc = metrics["train_config"]
    try:
        train_df, val_df, test_df = split_dataset(
            df,
            val_ratio=tc["val_ratio"],
            test_ratio=tc["test_ratio"],
            group_col=tc["group_col"],
            seed=tc["seed"],
        )
    except ValueError as exc:
        raise ValueError(
            f"dataset_path {effective_dataset} could not reproduce training split: {exc}"
        ) from exc

    expected_sizes = metrics["split_sizes"]
    actual_sizes = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}
    if (
        actual_sizes["train"] != expected_sizes.get("train")
        or actual_sizes["val"] != expected_sizes.get("val")
        or actual_sizes["test"] != expected_sizes.get("test")
    ):
        raise ValueError(
            f"dataset_path {effective_dataset} split sizes {actual_sizes} "
            f"do not match checkpoint split_sizes {expected_sizes}"
        )

    all_dataset_seeds = _seed_set(df)
    seen_train_val_seeds = sorted(_seed_set(train_df) | _seed_set(val_df))

    two_way = cfg_meta.get("two_way")
    if two_way is None:
        two_way = _unique_scalar(df, "two_way", bool)
    objective = cfg_meta.get("objective")
    if objective is None:
        objective = _unique_scalar(df, "objective", str)
    switch_time = cfg_meta.get("switch_time")
    if switch_time is None:
        switch_time = _unique_scalar(df, "switch_time", float)

    meta: dict[str, Any] = {
        "dataset_path": effective_dataset.as_posix(),
        "target_col": tc.get("target_col", "best_code"),
        "group_col": tc["group_col"],
        "split_seed": tc["seed"],
        "two_way": two_way,
        "objective": objective,
        "switch_time": switch_time,
        "seen_train_val_seeds": seen_train_val_seeds,
    }
    return test_df, all_dataset_seeds, meta


@dataclass(frozen=True)
class OfflineEvalResult:
    """Outcome of offline Seq2Seq evaluation on a labelled test split.

    Attributes:
        model_id: Identifier of the evaluated predictor.
        n_snapshots: Number of evaluated snapshots.
        n_optimal_available: Rows with non-null ``optimal_fitness``.
        n_ga_benchmarked: Rows timed live with ``run_ga``.
        summary: Flat JSON-serializable aggregate metrics dict.
        per_snapshot: Detailed per-snapshot evaluation table.
    """

    model_id: str
    n_snapshots: int
    n_optimal_available: int
    n_ga_benchmarked: int
    summary: dict[str, Any]
    per_snapshot: pd.DataFrame


def evaluate_offline(
    predictor: Any,
    test_df: pd.DataFrame,
    *,
    target_col: str = "best_code",
    ga_benchmark_samples: int = 50,
    ga_config: GAConfig | None = None,
    seed: int = 0,
) -> OfflineEvalResult:
    """Evaluate a Seq2Seq predictor offline on a labelled test DataFrame.

    Runs both constrained (``constrained=True``, timed) and free
    (``constrained=False``) decoding via ``predictor.predict_with_mode`` and
    optionally benchmarks ``run_ga`` on a deterministic subset of snapshots.

    Args:
        predictor: Object exposing ``model_id: str`` and
            ``predict_with_mode(vehicles, switch_time, *, constrained) -> str``.
        test_df: Non-empty test DataFrame; never modified.
        target_col: Column containing target passing-order codes.
        ga_benchmark_samples: Number of snapshots to benchmark live with ``run_ga`` (`>= 0`).
        ga_config: Base GA configuration; ``objective``, ``switch_time`` and ``seed``
            are set per snapshot.
        seed: Random seed for GA subset selection and per-snapshot GA runs.

    Returns:
        An ``OfflineEvalResult`` with aggregate ``summary`` and ``per_snapshot`` table.

    Raises:
        ValueError: If ``test_df``, ``target_col``, ``ga_benchmark_samples`` or ``seed``
            is invalid.
    """
    if not isinstance(test_df, pd.DataFrame) or test_df.empty:
        raise ValueError("test_df must be a non-empty DataFrame")
    if not isinstance(target_col, str) or not target_col or target_col not in test_df.columns:
        raise ValueError(f"target_col must be a column of test_df, got {target_col!r}")
    missing_cols = [col for col in _REQUIRED_EVAL_COLUMNS if col not in test_df.columns]
    if missing_cols:
        raise ValueError(f"test_df is missing required columns: {missing_cols}")
    if (
        isinstance(ga_benchmark_samples, bool)
        or not isinstance(ga_benchmark_samples, int)
        or ga_benchmark_samples < 0
    ):
        raise ValueError(f"ga_benchmark_samples must be an int >= 0, got {ga_benchmark_samples!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    n_snapshots = len(test_df)
    if ga_benchmark_samples == 0:
        ga_indices: set[int] = set()
    elif ga_benchmark_samples >= n_snapshots:
        ga_indices = set(range(n_snapshots))
    else:
        ga_indices = set(random.Random(seed).sample(range(n_snapshots), ga_benchmark_samples))

    base_ga = GAConfig() if ga_config is None else ga_config
    has_optimal_col = "optimal_fitness" in test_df.columns
    has_id_col = "id" in test_df.columns

    rows: list[dict[str, Any]] = []
    n_optimal_available = 0

    for i in range(n_snapshots):
        raw_row = test_df.iloc[i]
        vehicles = [Vehicle(**car) for car in raw_row["vehicles"]]
        switch_time = float(raw_row["switch_time"])
        objective = str(raw_row["objective"])
        target_code = str(raw_row[target_col])

        fcfs_code = fcfs(vehicles)
        fcfs_fitness = evaluate(fcfs_code, vehicles, objective, switch_time)
        target_fitness = evaluate(target_code, vehicles, objective, switch_time)

        optimal_fitness: float | None = None
        if has_optimal_col and not pd.isna(raw_row["optimal_fitness"]):
            optimal_fitness = float(raw_row["optimal_fitness"])
            n_optimal_available += 1

        # Constrained inference (timed).
        t0 = time.perf_counter()
        pred_code = predictor.predict_with_mode(vehicles, switch_time, constrained=True)
        inference_time_s = time.perf_counter() - t0
        inference_time_ms = inference_time_s * 1000.0

        try:
            decode(pred_code, vehicles)
            constrained_is_valid = True
        except ValueError:
            constrained_is_valid = False

        constrained_exact_match = pred_code == target_code
        pred_fitness: float | None = None
        gain_vs_fcfs_pct: float | None = None
        gap_vs_target_pct: float | None = None
        gap_vs_optimal_pct: float | None = None
        matches_target_fitness = False
        beats_or_ties_fcfs = False

        if constrained_is_valid:
            pred_fitness = evaluate(pred_code, vehicles, objective, switch_time)
            gain_vs_fcfs_pct = _pct_gain(fcfs_fitness, pred_fitness)
            gap_vs_target_pct = _pct_gap(target_fitness, pred_fitness)
            if optimal_fitness is not None:
                gap_vs_optimal_pct = _pct_gap(optimal_fitness, pred_fitness)
            matches_target_fitness = abs(pred_fitness - target_fitness) <= _FITNESS_TOL
            beats_or_ties_fcfs = pred_fitness <= fcfs_fitness + _FITNESS_TOL

        # Free / unconstrained inference.
        free_code = predictor.predict_with_mode(vehicles, switch_time, constrained=False)
        try:
            decode(free_code, vehicles)
            free_is_valid = True
        except ValueError:
            free_is_valid = False

        free_exact_match = free_code == target_code
        free_fitness: float | None = None
        free_gap_vs_target_pct: float | None = None
        if free_is_valid:
            free_fitness = evaluate(free_code, vehicles, objective, switch_time)
            free_gap_vs_target_pct = _pct_gap(target_fitness, free_fitness)

        # Optional live GA benchmark.
        ga_benchmarked = i in ga_indices
        ga_fitness: float | None = None
        ga_runtime_s: float | None = None
        ga_runtime_ms: float | None = None
        gap_vs_ga_pct: float | None = None
        if ga_benchmarked:
            eff_ga = dataclasses.replace(
                base_ga,
                objective=objective,
                switch_time=switch_time,
                seed=seed + i,
            )
            ga_res = run_ga(vehicles, eff_ga)
            ga_fitness = ga_res.best_fitness
            ga_runtime_s = ga_res.runtime_s
            ga_runtime_ms = ga_runtime_s * 1000.0
            if pred_fitness is not None:
                gap_vs_ga_pct = _pct_gap(ga_fitness, pred_fitness)

        row_record: dict[str, Any] = {"snapshot_index": i}
        if has_id_col:
            row_record["id"] = raw_row["id"]
        row_record.update(
            {
                "n_cars": len(vehicles),
                "objective": objective,
                "switch_time": switch_time,
                "fcfs_code": fcfs_code,
                "fcfs_fitness": fcfs_fitness,
                "target_code": target_code,
                "target_fitness": target_fitness,
                "optimal_fitness": optimal_fitness,
                "pred_code": pred_code,
                "constrained_is_valid": constrained_is_valid,
                "constrained_exact_match": constrained_exact_match,
                "pred_fitness": pred_fitness,
                "gain_vs_fcfs_pct": gain_vs_fcfs_pct,
                "gap_vs_target_pct": gap_vs_target_pct,
                "gap_vs_optimal_pct": gap_vs_optimal_pct,
                "matches_target_fitness": matches_target_fitness,
                "beats_or_ties_fcfs": beats_or_ties_fcfs,
                "inference_time_s": inference_time_s,
                "inference_time_ms": inference_time_ms,
                "free_code": free_code,
                "free_is_valid": free_is_valid,
                "free_exact_match": free_exact_match,
                "free_fitness": free_fitness,
                "free_gap_vs_target_pct": free_gap_vs_target_pct,
                "ga_benchmarked": ga_benchmarked,
                "ga_fitness": ga_fitness,
                "ga_runtime_s": ga_runtime_s,
                "ga_runtime_ms": ga_runtime_ms,
                "gap_vs_ga_pct": gap_vs_ga_pct,
            }
        )
        rows.append(row_record)

    constrained_valid_rate = sum(r["constrained_is_valid"] for r in rows) / n_snapshots
    free_valid_rate = sum(r["free_is_valid"] for r in rows) / n_snapshots

    valid_gains = [r["gain_vs_fcfs_pct"] for r in rows if r["gain_vs_fcfs_pct"] is not None]
    valid_gaps = [r["gap_vs_target_pct"] for r in rows if r["gap_vs_target_pct"] is not None]
    opt_gaps = [r["gap_vs_optimal_pct"] for r in rows if r["gap_vs_optimal_pct"] is not None]
    ga_gaps = [r["gap_vs_ga_pct"] for r in rows if r["gap_vs_ga_pct"] is not None]
    free_gaps = [
        r["free_gap_vs_target_pct"] for r in rows if r["free_gap_vs_target_pct"] is not None
    ]

    all_inf_ms = [r["inference_time_ms"] for r in rows]
    inference_time_stats = _time_stats_ms(all_inf_ms)

    n_ga_benchmarked = len(ga_indices)
    ga_runtime_stats: dict[str, float] | None = None
    speedup_vs_ga: float | None = None
    if n_ga_benchmarked > 0:
        ga_ms = [r["ga_runtime_ms"] for r in rows if r["ga_runtime_ms"] is not None]
        ga_runtime_stats = _time_stats_ms(ga_ms)
        sub_inf_ms = [r["inference_time_ms"] for r in rows if r["ga_benchmarked"]]
        seq2seq_sub_mean_ms = float(np.mean(sub_inf_ms))
        if seq2seq_sub_mean_ms > 0.0:
            speedup_vs_ga = float(ga_runtime_stats["mean"] / seq2seq_sub_mean_ms)

    model_id = str(predictor.model_id)
    summary: dict[str, Any] = {
        "model_id": model_id,
        "n_snapshots": n_snapshots,
        "n_optimal_available": n_optimal_available,
        "n_ga_benchmarked": n_ga_benchmarked,
        "constrained_valid_rate": float(constrained_valid_rate),
        "constrained_invalid_rate": float(1.0 - constrained_valid_rate),
        "constrained_exact_match_rate": float(
            sum(r["constrained_exact_match"] for r in rows) / n_snapshots
        ),
        "constrained_fitness_match_rate": float(
            sum(r["matches_target_fitness"] for r in rows) / n_snapshots
        ),
        "constrained_beats_or_ties_fcfs_rate": float(
            sum(r["beats_or_ties_fcfs"] for r in rows) / n_snapshots
        ),
        "mean_gain_vs_fcfs_pct": _optional_stat(valid_gains, np.mean),
        "median_gain_vs_fcfs_pct": _optional_stat(valid_gains, np.median),
        "mean_gap_vs_target_pct": _optional_stat(valid_gaps, np.mean),
        "median_gap_vs_target_pct": _optional_stat(valid_gaps, np.median),
        "max_gap_vs_target_pct": _optional_stat(valid_gaps, np.max),
        "mean_gap_vs_optimal_pct": _optional_stat(opt_gaps, np.mean),
        "mean_gap_vs_ga_pct": _optional_stat(ga_gaps, np.mean),
        "free_valid_rate": float(free_valid_rate),
        "free_invalid_rate": float(1.0 - free_valid_rate),
        "free_exact_match_rate": float(sum(r["free_exact_match"] for r in rows) / n_snapshots),
        "free_mean_gap_vs_target_pct": _optional_stat(free_gaps, np.mean),
        "inference_time_ms": inference_time_stats,
        "ga_runtime_ms": ga_runtime_stats,
        "speedup_vs_ga": speedup_vs_ga,
    }

    return OfflineEvalResult(
        model_id=model_id,
        n_snapshots=n_snapshots,
        n_optimal_available=n_optimal_available,
        n_ga_benchmarked=n_ga_benchmarked,
        summary=summary,
        per_snapshot=pd.DataFrame(rows),
    )


def summarize_sumo_run(result: RunResult) -> dict[str, Any]:
    """Compute every per-run SUMO KPI of ``specs/kpis.md`` from one ``RunResult``.

    Pure function: never touches SUMO or files and never mutates ``result``.

    Args:
        result: Completed simulation outcome returned by ``run_one``, ``run_controller``
            or ``run_baseline``.

    Returns:
        Flat JSON-serializable dict with copied run metadata and all per-run KPIs.
    """
    waiting_times = [
        r.entry_time - r.arrival_time for r in result.vehicle_log if r.entry_time is not None
    ]
    passing_times = [
        r.exit_time - r.entry_time
        for r in result.vehicle_log
        if r.entry_time is not None and r.exit_time is not None
    ]
    exit_times = [r.exit_time for r in result.vehicle_log if r.exit_time is not None]

    clearing_time = float(max(exit_times)) if exit_times else 0.0
    throughput = float(len(exit_times) / clearing_time * 3600.0) if clearing_time > 0.0 else 0.0

    average_waiting_time = float(np.mean(waiting_times)) if waiting_times else 0.0
    std_waiting_time = _sample_std(waiting_times)
    min_waiting_time = float(min(waiting_times)) if waiting_times else 0.0
    max_waiting_time = float(max(waiting_times)) if waiting_times else 0.0

    average_passing_time = float(np.mean(passing_times)) if passing_times else 0.0
    std_passing_time = _sample_std(passing_times)
    min_passing_time = float(min(passing_times)) if passing_times else 0.0
    max_passing_time = float(max(passing_times)) if passing_times else 0.0

    queue_values = [q for _, _, q in result.queue_log]
    average_queue_length = float(np.mean(queue_values)) if queue_values else 0.0
    max_queue_length = int(max(queue_values)) if queue_values else 0

    n_decisions = len(result.decision_log)
    if n_decisions > 0:
        decision_ms = [d.decision_time_s * 1000.0 for d in result.decision_log]
        average_decision_time_ms: float | None = float(np.mean(decision_ms))
        max_decision_time_ms: float | None = float(max(decision_ms))
    else:
        average_decision_time_ms = None
        max_decision_time_ms = None

    fallback_count = (
        sum(1 for d in result.decision_log if d.solver != "seq2seq")
        if result.method == "seq2seq"
        else 0
    )

    return {
        "run_id": result.run_id,
        "method": result.method,
        "seed": result.seed,
        "arrival_rate": result.arrival_rate,
        "two_way": result.two_way,
        "n_vehicles": result.n_vehicles,
        "seq2seq_model_id": result.seq2seq_model_id,
        "clearing_time": clearing_time,
        "throughput": throughput,
        "average_waiting_time": average_waiting_time,
        "std_waiting_time": std_waiting_time,
        "min_waiting_time": min_waiting_time,
        "max_waiting_time": max_waiting_time,
        "average_passing_time": average_passing_time,
        "std_passing_time": std_passing_time,
        "min_passing_time": min_passing_time,
        "max_passing_time": max_passing_time,
        "average_queue_length": average_queue_length,
        "max_queue_length": max_queue_length,
        "collisions": int(result.collisions),
        "teleports": int(result.teleports),
        "n_decisions": n_decisions,
        "average_decision_time_ms": average_decision_time_ms,
        "max_decision_time_ms": max_decision_time_ms,
        "fallback_count": fallback_count,
    }


@dataclass(frozen=True)
class SumoEvalResult:
    """Outcome of live SUMO evaluation across methods, arrival rates and seeds.

    Attributes:
        model_id: Identifier of the evaluated Seq2Seq model.
        runs_df: One row per SUMO run produced by ``summarize_sumo_run``.
        summary: Grouped ``(method, arrival_rate)`` aggregates and paired Seq2Seq
            comparisons against every baseline method present.
    """

    model_id: str
    runs_df: pd.DataFrame
    summary: dict[str, Any]


_BY_METHOD_RATE_METRICS: tuple[str, ...] = (
    "clearing_time",
    "average_waiting_time",
    "max_waiting_time",
    "throughput",
    "average_queue_length",
    "max_queue_length",
)
"""Per-run scalar KPIs summarized by mean and sample std per ``(method, arrival_rate)``."""


def _validate_sumo_eval_inputs(
    *,
    methods: Sequence[str],
    arrival_rates: Sequence[float],
    seeds: Sequence[int],
    n_cars: int,
    crossing_time: float,
    switch_time: float,
    two_way: bool,
    forbidden_seeds: Collection[int] | None,
) -> tuple[list[str], list[float], list[int]]:
    """Validate ``evaluate_sumo`` arguments before launching any simulation."""
    if isinstance(methods, (str, bytes)):
        raise ValueError(f"methods must be a non-empty sequence of method names, got {methods!r}")
    method_list = list(methods)
    if not method_list:
        raise ValueError("methods must be non-empty")
    for method in method_list:
        if not isinstance(method, str) or method not in RUN_METHODS:
            raise ValueError(f"methods must only contain values in {RUN_METHODS}, got {method!r}")

    rate_list: list[float] = []
    for rate in arrival_rates:
        if not _is_real(rate) or not math.isfinite(float(rate)) or float(rate) <= 0.0:
            raise ValueError(f"arrival_rates must contain finite values > 0, got {rate!r}")
        rate_list.append(float(rate))
    if not rate_list:
        raise ValueError("arrival_rates must be non-empty")

    seed_list: list[int] = []
    for seed in seeds:
        if not _is_int(seed):
            raise ValueError(f"seeds must contain ints, got {seed!r}")
        seed_list.append(int(seed))
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    if forbidden_seeds is not None:
        forbidden_ints = {int(s) for s in forbidden_seeds if _is_int(s)}
        overlap = sorted(set(seed_list) & forbidden_ints)
        if overlap:
            raise ValueError(
                f"seeds must not overlap forbidden_seeds; overlapping seeds: {overlap}"
            )

    if not _is_int(n_cars) or n_cars < 1:
        raise ValueError(f"n_cars must be an int >= 1, got {n_cars!r}")
    if (
        not _is_real(crossing_time)
        or not math.isfinite(float(crossing_time))
        or float(crossing_time) <= 0.0
    ):
        raise ValueError(f"crossing_time must be finite and > 0, got {crossing_time!r}")
    if (
        not _is_real(switch_time)
        or not math.isfinite(float(switch_time))
        or float(switch_time) < 0.0
    ):
        raise ValueError(f"switch_time must be finite and >= 0, got {switch_time!r}")
    if not isinstance(two_way, bool):
        raise ValueError(f"two_way must be a bool, got {two_way!r}")

    return method_list, rate_list, seed_list


def _aggregate_by_method_rate(
    rows: list[dict[str, Any]],
    methods: list[str],
    arrival_rates: list[float],
) -> list[dict[str, Any]]:
    """Aggregate per-run SUMO KPI rows by ``(method, arrival_rate)``."""
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["method"]), float(row["arrival_rate"]))
        grouped.setdefault(key, []).append(row)

    aggregates: list[dict[str, Any]] = []
    for rate in dict.fromkeys(arrival_rates):
        for method in dict.fromkeys(methods):
            group = grouped.get((method, rate), [])
            if not group:
                continue
            entry: dict[str, Any] = {
                "method": method,
                "arrival_rate": rate,
                "n_seeds": len(group),
            }
            for metric in _BY_METHOD_RATE_METRICS:
                values = [float(r[metric]) for r in group]
                entry[f"{metric}_mean"] = float(np.mean(values))
                entry[f"{metric}_std"] = _sample_std(values)

            decision_values = [
                float(r["average_decision_time_ms"])
                for r in group
                if r["average_decision_time_ms"] is not None
            ]
            if decision_values:
                entry["average_decision_time_ms_mean"] = float(np.mean(decision_values))
                entry["average_decision_time_ms_std"] = _sample_std(decision_values)
            else:
                entry["average_decision_time_ms_mean"] = None
                entry["average_decision_time_ms_std"] = None

            entry["collisions_total"] = int(sum(int(r["collisions"]) for r in group))
            entry["teleports_total"] = int(sum(int(r["teleports"]) for r in group))
            entry["fallback_count_total"] = int(sum(int(r["fallback_count"]) for r in group))
            aggregates.append(entry)
    return aggregates


def _compute_paired_vs_baselines(
    rows: list[dict[str, Any]],
    methods: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute paired Seq2Seq comparisons against every other method across ``(rate, seed)``."""
    unique_methods = list(dict.fromkeys(methods))
    if "seq2seq" not in unique_methods:
        return {}

    by_method_pair: dict[str, dict[tuple[float, int], dict[str, Any]]] = {}
    for row in rows:
        method = str(row["method"])
        pair_key = (float(row["arrival_rate"]), int(row["seed"]))
        by_method_pair.setdefault(method, {})[pair_key] = row

    seq2seq_runs = by_method_pair.get("seq2seq", {})
    paired: dict[str, dict[str, Any]] = {}

    for ref in unique_methods:
        if ref == "seq2seq":
            continue
        ref_runs = by_method_pair.get(ref, {})
        common_keys = [key for key in seq2seq_runs if key in ref_runs]
        if not common_keys:
            continue

        clearing_gains = [
            _pct_gain(
                float(ref_runs[k]["clearing_time"]),
                float(seq2seq_runs[k]["clearing_time"]),
            )
            for k in common_keys
        ]
        clearing_gaps = [
            _pct_gap(
                float(ref_runs[k]["clearing_time"]),
                float(seq2seq_runs[k]["clearing_time"]),
            )
            for k in common_keys
        ]
        waiting_gains = [
            _pct_gain(
                float(ref_runs[k]["average_waiting_time"]),
                float(seq2seq_runs[k]["average_waiting_time"]),
            )
            for k in common_keys
        ]
        waiting_gaps = [
            _pct_gap(
                float(ref_runs[k]["average_waiting_time"]),
                float(seq2seq_runs[k]["average_waiting_time"]),
            )
            for k in common_keys
        ]

        ref_dec_ms: list[float] = []
        s2s_dec_ms: list[float] = []
        for k in common_keys:
            r_ms = ref_runs[k]["average_decision_time_ms"]
            s_ms = seq2seq_runs[k]["average_decision_time_ms"]
            if r_ms is not None and s_ms is not None:
                ref_dec_ms.append(float(r_ms))
                s2s_dec_ms.append(float(s_ms))

        decision_speedup: float | None = None
        if ref_dec_ms and s2s_dec_ms:
            s2s_mean_ms = float(np.mean(s2s_dec_ms))
            if s2s_mean_ms > 0.0:
                decision_speedup = float(np.mean(ref_dec_ms) / s2s_mean_ms)

        paired[ref] = {
            "n_pairs": len(common_keys),
            "clearing_time": {
                "gain_pct_mean": float(np.mean(clearing_gains)),
                "gain_pct_std": _sample_std(clearing_gains),
                "gap_pct_mean": float(np.mean(clearing_gaps)),
                "gap_pct_std": _sample_std(clearing_gaps),
            },
            "average_waiting_time": {
                "gain_pct_mean": float(np.mean(waiting_gains)),
                "gain_pct_std": _sample_std(waiting_gains),
                "gap_pct_mean": float(np.mean(waiting_gaps)),
                "gap_pct_std": _sample_std(waiting_gaps),
            },
            "decision_speedup": decision_speedup,
        }

    return paired


def evaluate_sumo(
    model_path: str | Path,
    *,
    methods: Sequence[str] = ("seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"),
    arrival_rates: Sequence[float] = (0.1, 0.2),
    seeds: Sequence[int] = (100, 101, 102, 103, 104),
    n_cars: int = 60,
    crossing_time: float,
    switch_time: float,
    two_way: bool = True,
    forbidden_seeds: Collection[int] | None = None,
) -> SumoEvalResult:
    """Benchmark a Seq2Seq checkpoint live in SUMO against baseline methods via ``run_one``.

    Validates every argument (including unseen-seed checks against ``forbidden_seeds``)
    before running any simulation.

    Args:
        model_path: Seq2Seq checkpoint directory or ``weights.pt`` file, forwarded to
            ``run_one`` only when ``method == "seq2seq"``.
        methods: Non-empty sequence of methods from ``RUN_METHODS``.
        arrival_rates: Non-empty sequence of finite arrival rates ``> 0`` (cars/s/lane).
        seeds: Non-empty sequence of integer scenario seeds.
        n_cars: Number of cars per simulation (``>= 1``).
        crossing_time: Calibrated crossing time in seconds (finite and ``> 0``).
        switch_time: Calibrated switching time in seconds (finite and ``>= 0``).
        two_way: ``True`` for Stage 2 (two-way roads), ``False`` for Stage 1 (one-way).
        forbidden_seeds: Optional collection of seeds (e.g. training/dataset seeds)
            disallowed from ``seeds``.

    Returns:
        A ``SumoEvalResult`` containing per-run KPIs and grouped / paired summaries.

    Raises:
        ValueError: If any input is invalid or ``seeds`` overlaps ``forbidden_seeds``.
    """
    method_list, rate_list, seed_list = _validate_sumo_eval_inputs(
        methods=methods,
        arrival_rates=arrival_rates,
        seeds=seeds,
        n_cars=n_cars,
        crossing_time=crossing_time,
        switch_time=switch_time,
        two_way=two_way,
        forbidden_seeds=forbidden_seeds,
    )

    active_run_one = run_one if run_one is not _ORIGINAL_RUN_ONE else _runner.run_one
    rows: list[dict[str, Any]] = []
    for rate in rate_list:
        for seed in seed_list:
            for method in method_list:
                result = active_run_one(
                    method,
                    seed=seed,
                    arrival_rate=rate,
                    crossing_time=float(crossing_time),
                    switch_time=float(switch_time),
                    n_cars=int(n_cars),
                    two_way=two_way,
                    model_path=model_path if method == "seq2seq" else None,
                )
                rows.append(summarize_sumo_run(result))

    model_id = _resolve_model_id(model_path, rows)
    by_method_rate = _aggregate_by_method_rate(rows, method_list, rate_list)
    paired_vs_baselines = _compute_paired_vs_baselines(rows, method_list)

    summary: dict[str, Any] = {
        "model_id": model_id,
        "methods": method_list,
        "arrival_rates": rate_list,
        "seeds": seed_list,
        "n_cars": int(n_cars),
        "crossing_time": float(crossing_time),
        "switch_time": float(switch_time),
        "two_way": two_way,
        "n_runs": len(rows),
        "total_collisions": int(sum(int(r["collisions"]) for r in rows)),
        "total_teleports": int(sum(int(r["teleports"]) for r in rows)),
        "by_method_rate": by_method_rate,
        "paired_vs_baselines": paired_vs_baselines,
    }

    return SumoEvalResult(
        model_id=model_id,
        runs_df=pd.DataFrame(rows),
        summary=summary,
    )


def _fmt_float(value: float | None, digits: int = 4, suffix: str = "") -> str:
    """Format an optional float for Markdown tables, returning ``n/a`` when ``None``."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def _fmt_mean_std(mean: float | None, std: float | None, digits: int = 2) -> str:
    """Format an optional ``mean ± std`` pair for Markdown tables."""
    if mean is None:
        return "n/a"
    std_val = 0.0 if std is None else std
    return f"{mean:.{digits}f} ± {std_val:.{digits}f}"


def _format_summary_markdown(
    offline: OfflineEvalResult | None,
    sumo: SumoEvalResult | None,
    pipeline_meta: dict[str, Any] | None,
) -> str:
    """Render a concise Markdown summary report for offline and/or live SUMO results."""
    lines: list[str] = ["# Seq2Seq Evaluation Summary", ""]
    if offline is not None:
        lines.append(f"- **Model:** `{offline.model_id}`")
    elif sumo is not None:
        lines.append(f"- **Model:** `{sumo.model_id}`")
    if pipeline_meta:
        for key, value in pipeline_meta.items():
            lines.append(f"- **{key}:** `{value}`")
    lines.append("")

    if offline is not None:
        s = offline.summary
        lines.extend(
            [
                "## Offline Test-Split Evaluation",
                "",
                f"Evaluated **{s['n_snapshots']}** snapshots "
                f"({s['n_optimal_available']} with optimal reference, "
                f"{s['n_ga_benchmarked']} benchmarked live with GA).",
                "",
                "### Constrained vs Free Decoding",
                "",
                "| Metric | Constrained | Free |",
                "|---|---:|---:|",
                f"| Valid rate | {_fmt_float(s['constrained_valid_rate'])} "
                f"| {_fmt_float(s['free_valid_rate'])} |",
                f"| Invalid rate | {_fmt_float(s['constrained_invalid_rate'])} "
                f"| {_fmt_float(s['free_invalid_rate'])} |",
                f"| Exact match rate | {_fmt_float(s['constrained_exact_match_rate'])} "
                f"| {_fmt_float(s['free_exact_match_rate'])} |",
                f"| Fitness match rate | {_fmt_float(s['constrained_fitness_match_rate'])} | n/a |",
                f"| Beats or ties FCFS rate "
                f"| {_fmt_float(s['constrained_beats_or_ties_fcfs_rate'])} | n/a |",
                f"| Mean gain vs FCFS (%) | {_fmt_float(s['mean_gain_vs_fcfs_pct'], 2, '%')} "
                "| n/a |",
                f"| Median gain vs FCFS (%) | {_fmt_float(s['median_gain_vs_fcfs_pct'], 2, '%')} "
                "| n/a |",
                f"| Mean gap vs target (%) | {_fmt_float(s['mean_gap_vs_target_pct'], 2, '%')} "
                f"| {_fmt_float(s['free_mean_gap_vs_target_pct'], 2, '%')} |",
                f"| Median gap vs target (%) | {_fmt_float(s['median_gap_vs_target_pct'], 2, '%')} "
                "| n/a |",
                f"| Max gap vs target (%) | {_fmt_float(s['max_gap_vs_target_pct'], 2, '%')} "
                "| n/a |",
                f"| Mean gap vs optimal (%) | {_fmt_float(s['mean_gap_vs_optimal_pct'], 2, '%')} "
                "| n/a |",
                f"| Mean gap vs GA (%) | {_fmt_float(s['mean_gap_vs_ga_pct'], 2, '%')} | n/a |",
                "",
                "### Inference Latency & Speedup vs GA",
                "",
                "| Solver | Mean (ms) | Median (ms) | P95 (ms) | Max (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        inf = s["inference_time_ms"]
        lines.append(
            f"| Seq2Seq (constrained) | {inf['mean']:.3f} | {inf['median']:.3f} "
            f"| {inf['p95']:.3f} | {inf['max']:.3f} |"
        )
        ga_rt = s["ga_runtime_ms"]
        if ga_rt is not None:
            lines.append(
                f"| GA (live benchmark) | {ga_rt['mean']:.3f} | {ga_rt['median']:.3f} "
                f"| {ga_rt['p95']:.3f} | {ga_rt['max']:.3f} |"
            )
        lines.append("")
        lines.append(f"- **Speedup vs GA:** {_fmt_float(s['speedup_vs_ga'], 2, 'x')}")
        lines.append("")

    if sumo is not None:
        ss = sumo.summary
        total_col = ss["total_collisions"]
        total_tel = ss["total_teleports"]
        safety_status = "PASS" if total_col == 0 and total_tel == 0 else "FAIL"
        lines.extend(
            [
                "## Live SUMO Evaluation",
                "",
                f"Executed **{ss['n_runs']}** runs "
                f"({len(ss['methods'])} methods, {len(ss['arrival_rates'])} arrival rates, "
                f"{len(ss['seeds'])} seeds, `n_cars={ss['n_cars']}`, `two_way={ss['two_way']}`).",
                "",
                f"- **Zero-collision check:** {safety_status} "
                f"(collisions: {total_col}, teleports: {total_tel})",
                "",
                "### Per-Method & Arrival-Rate KPIs",
                "",
                "| Rate | Method | Clearing (s) | Avg Wait (s) | Max Wait (s) "
                "| Throughput (veh/h) | Avg Queue | Max Queue | Decision (ms) "
                "| Collisions | Teleports | Fallbacks |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in ss["by_method_rate"]:
            clearing_s = _fmt_mean_std(row["clearing_time_mean"], row["clearing_time_std"])
            avg_wait_s = _fmt_mean_std(
                row["average_waiting_time_mean"], row["average_waiting_time_std"]
            )
            max_wait_s = _fmt_mean_std(row["max_waiting_time_mean"], row["max_waiting_time_std"])
            throughput_s = _fmt_mean_std(row["throughput_mean"], row["throughput_std"], 1)
            avg_q_s = _fmt_mean_std(
                row["average_queue_length_mean"], row["average_queue_length_std"]
            )
            max_q_s = _fmt_mean_std(row["max_queue_length_mean"], row["max_queue_length_std"])
            dec_ms_s = _fmt_mean_std(
                row["average_decision_time_ms_mean"], row["average_decision_time_ms_std"], 3
            )
            lines.append(
                f"| {row['arrival_rate']:g} "
                f"| {row['method']} "
                f"| {clearing_s} "
                f"| {avg_wait_s} "
                f"| {max_wait_s} "
                f"| {throughput_s} "
                f"| {avg_q_s} "
                f"| {max_q_s} "
                f"| {dec_ms_s} "
                f"| {row['collisions_total']} "
                f"| {row['teleports_total']} "
                f"| {row['fallback_count_total']} |"
            )
        lines.append("")

        paired = ss.get("paired_vs_baselines", {})
        if paired:
            lines.extend(
                [
                    "### Paired Comparisons vs Baselines (Seq2Seq)",
                    "",
                    "| Baseline | Pairs | Clearing Gain (%) | Clearing Gap (%) "
                    "| Wait Gain (%) | Wait Gap (%) | Decision Speedup |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for ref, comp in paired.items():
                ct = comp["clearing_time"]
                wt = comp["average_waiting_time"]
                lines.append(
                    f"| {ref} "
                    f"| {comp['n_pairs']} "
                    f"| {_fmt_float(ct['gain_pct_mean'], 2, '%')} "
                    f"| {_fmt_float(ct['gap_pct_mean'], 2, '%')} "
                    f"| {_fmt_float(wt['gain_pct_mean'], 2, '%')} "
                    f"| {_fmt_float(wt['gap_pct_mean'], 2, '%')} "
                    f"| {_fmt_float(comp['decision_speedup'], 2, 'x')} |"
                )
            lines.append("")

    return "\n".join(lines)


def save_eval_report(
    out_dir: str | Path,
    *,
    offline: OfflineEvalResult | None = None,
    sumo: SumoEvalResult | None = None,
    pipeline_meta: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write JSON, CSV and Markdown evaluation artifacts under ``out_dir``.

    Creates ``out_dir`` if needed and overwrites existing files.

    Args:
        out_dir: Destination report folder (e.g. ``results/seq2seq/<exp_name>/``).
        offline: Optional offline evaluation result.
        sumo: Optional live SUMO evaluation result.
        pipeline_meta: Optional metadata dict stored in ``report.json`` and ``summary.md``.

    Returns:
        Mapping of artifact names to written ``Path`` objects.

    Raises:
        ValueError: If both ``offline`` and ``sumo`` are ``None``.
    """
    if offline is None and sumo is None:
        raise ValueError("at least one of offline or sumo must be provided")

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    if offline is not None:
        offline_summary_path = folder / "offline_summary.json"
        offline_summary_path.write_text(json.dumps(offline.summary, indent=2), encoding="utf-8")
        paths["offline_summary"] = offline_summary_path

        offline_csv_path = folder / "offline_per_snapshot.csv"
        offline.per_snapshot.to_csv(offline_csv_path, index=False)
        paths["offline_per_snapshot"] = offline_csv_path

    if sumo is not None:
        sumo_summary_path = folder / "sumo_summary.json"
        sumo_summary_path.write_text(json.dumps(sumo.summary, indent=2), encoding="utf-8")
        paths["sumo_summary"] = sumo_summary_path

        sumo_csv_path = folder / "sumo_runs.csv"
        sumo.runs_df.to_csv(sumo_csv_path, index=False)
        paths["sumo_runs"] = sumo_csv_path

    report: dict[str, Any] = {
        "pipeline_meta": pipeline_meta,
        "offline": offline.summary if offline is not None else None,
        "sumo": sumo.summary if sumo is not None else None,
        "created_at": datetime.now(UTC).isoformat(),
    }
    report_path = folder / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths["report"] = report_path

    summary_path = folder / "summary.md"
    summary_path.write_text(
        _format_summary_markdown(offline, sumo, pipeline_meta), encoding="utf-8"
    )
    paths["summary"] = summary_path

    return paths
