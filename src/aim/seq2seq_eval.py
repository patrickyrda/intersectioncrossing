"""Offline Seq2Seq evaluation, leak-free test-split loader and report writer.

See ``specs/seq2seq_eval.md`` (#1, #2 and #4). Never imports ``traci`` or ``torch``:
all evaluation functions take a predictor object so unit tests run without PyTorch
or SUMO.
"""

import dataclasses
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aim.dataset import load_dataset
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import evaluate
from aim.ga import GAConfig, run_ga
from aim.model import Vehicle
from aim.seq2seq_data import split_dataset

__all__ = [
    "OfflineEvalResult",
    "evaluate_offline",
    "load_test_split",
    "save_eval_report",
]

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


def _fmt_float(value: float | None, digits: int = 4, suffix: str = "") -> str:
    """Format an optional float for Markdown tables, returning ``n/a`` when ``None``."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def _format_summary_markdown(
    offline: OfflineEvalResult | None,
    pipeline_meta: dict[str, Any] | None,
) -> str:
    """Render a concise Markdown summary report for offline evaluation results."""
    lines: list[str] = ["# Seq2Seq Evaluation Summary", ""]
    if offline is not None:
        lines.append(f"- **Model:** `{offline.model_id}`")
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

    return "\n".join(lines)


def save_eval_report(
    out_dir: str | Path,
    *,
    offline: OfflineEvalResult | None = None,
    sumo: Any | None = None,
    pipeline_meta: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write JSON, CSV and Markdown evaluation artifacts under ``out_dir``.

    Creates ``out_dir`` if needed and overwrites existing files.

    Args:
        out_dir: Destination report folder (e.g. ``results/seq2seq/<exp_name>/``).
        offline: Optional offline evaluation result.
        sumo: Optional live SUMO evaluation result (SUMO tables added in T50).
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

    report: dict[str, Any] = {
        "pipeline_meta": pipeline_meta,
        "offline": offline.summary if offline is not None else None,
        "sumo": getattr(sumo, "summary", None) if sumo is not None else None,
        "created_at": datetime.now(UTC).isoformat(),
    }
    report_path = folder / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths["report"] = report_path

    summary_path = folder / "summary.md"
    summary_path.write_text(_format_summary_markdown(offline, pipeline_meta), encoding="utf-8")
    paths["summary"] = summary_path

    return paths
