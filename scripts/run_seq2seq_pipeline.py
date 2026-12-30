"""End-to-end lightweight Seq2Seq MLOps pipeline CLI.

See ``specs/seq2seq_eval.md`` (#6: lightweight end-to-end MLOps pipeline CLI).
Chains snapshot collection -> Seq2Seq training -> offline test-split evaluation ->
optional live SUMO evaluation -> report generation in ``results/seq2seq/<exp_name>/``,
with clean skip flags (``--dataset``, ``--model-path``, ``--skip-sumo``) for fast iteration.

Never imports ``torch`` or ``traci`` at import time: PyTorch helpers are imported lazily
only when Stage 2 (training) or Stage 3 (offline inference) executes.

Usage, from the repo root with the virtual environment active:
    python scripts/run_seq2seq_pipeline.py --exp-name two_way_v1 --two-way
    python scripts/run_seq2seq_pipeline.py --exp-name fast_iter --dataset data/snaps.jsonl \
        --skip-sumo
    python scripts/run_seq2seq_pipeline.py --exp-name eval_only --model-path models/two_way_v1 \
        --two-way
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH, load_calibration
from aim.dataset import load_dataset, save_dataset
from aim.fitness import SWITCH_TIME
from aim.runner import CONTROLLER_METHODS, LOGS_DIR, RUN_METHODS, run_one
from aim.seq2seq_eval import (
    OfflineEvalResult,
    SumoEvalResult,
    evaluate_offline,
    evaluate_sumo,
    load_test_split,
    save_eval_report,
)
from aim.snapshot_dataset import (
    DEFAULT_BRUTE_FORCE_MAX_CODES,
    DEFAULT_MIN_CARS,
    DEFAULT_MIN_CODES,
    build_snapshot_dataset,
)
from aim.sumo_env import DEFAULT_CROSSING_TIME

logger = logging.getLogger(__name__)

DEFAULT_COLLECT_METHODS: tuple[str, ...] = ("hybrid",)
"""Default controller methods used in Stage 1 snapshot collection."""

DEFAULT_COLLECT_RATES: tuple[float, ...] = (0.1, 0.15, 0.2, 0.25)
"""Default arrival rates (cars/s per lane) used in Stage 1 snapshot collection."""

DEFAULT_COLLECT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
"""Default scenario seeds used in Stage 1 snapshot collection."""

DEFAULT_EVAL_METHODS: tuple[str, ...] = ("seq2seq", "fcfs", "ga", "hybrid", "traffic_lights")
"""Default methods benchmarked in Stage 4 live SUMO evaluation."""

DEFAULT_EVAL_RATES: tuple[float, ...] = (0.1, 0.2)
"""Default arrival rates (cars/s per lane) used in Stage 4 live SUMO evaluation."""

DEFAULT_EVAL_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
"""Default unseen scenario seeds used in Stage 4 live SUMO evaluation."""


def _validate_exp_name(value: str) -> str:
    """Validate ``--exp-name``: non-empty, no path separators, and not ``'.'`` or ``'..'``."""
    if not value or not value.strip():
        raise argparse.ArgumentTypeError("--exp-name must be a non-empty string")
    if "/" in value or "\\" in value or value in (".", ".."):
        raise argparse.ArgumentTypeError(
            f"--exp-name must not contain '/' or '\\\\' or be '.'/'..', got {value!r}"
        )
    return value


def _parse_group_col(value: str) -> str | None:
    """Convert ``"none"`` (case-insensitive) to ``None`` for ``--group-col``."""
    return None if value.lower() == "none" else value


def _unique_scalar(df: pd.DataFrame, col: str, cast: Callable[[Any], Any]) -> Any:
    """Return the single unique non-null value in ``df[col]`` cast via ``cast``, else ``None``."""
    if col not in df.columns:
        return None
    values = df[col].dropna().unique()
    if len(values) != 1:
        return None
    return cast(values[0])


def _infer_metadata(df: pd.DataFrame, dataset_path: Path) -> dict[str, Any]:
    """Infer dataset metadata to store in ``config.json`` alongside the checkpoint."""
    return {
        "dataset_path": dataset_path.as_posix(),
        "two_way": _unique_scalar(df, "two_way", bool),
        "objective": _unique_scalar(df, "objective", str),
        "switch_time": _unique_scalar(df, "switch_time", float),
    }


def train_seq2seq(
    df: pd.DataFrame,
    *,
    model_config: Any = None,
    train_config: Any = None,
) -> Any:
    """Lazily import PyTorch-backed ``aim.seq2seq.train_seq2seq`` and train a model."""
    from aim.seq2seq import (
        Seq2SeqConfig,
        TrainConfig,
    )
    from aim.seq2seq import (
        train_seq2seq as _train_seq2seq,
    )

    eff_model_cfg = (
        Seq2SeqConfig(**model_config) if isinstance(model_config, dict) else model_config
    )
    eff_train_cfg = TrainConfig(**train_config) if isinstance(train_config, dict) else train_config
    return _train_seq2seq(df, model_config=eff_model_cfg, train_config=eff_train_cfg)


def save_seq2seq_model(
    model_dir: str | Path,
    result: Any,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Lazily import PyTorch-backed ``aim.seq2seq.save_seq2seq_model`` and save a checkpoint."""
    from aim.seq2seq import save_seq2seq_model as _save_seq2seq_model

    return _save_seq2seq_model(model_dir, result, metadata=metadata)


def load_seq2seq_predictor(model_path: str | Path, *, device: str = "cpu") -> Any:
    """Lazily import PyTorch-backed ``aim.seq2seq.load_seq2seq_predictor`` and load a model."""
    from aim.seq2seq import load_seq2seq_predictor as _load_seq2seq_predictor

    return _load_seq2seq_predictor(model_path, device=device)


def _fmt_optional(value: float | None, digits: int = 2, suffix: str = "") -> str:
    """Format an optional float for stdout summary lines."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def _print_summary(
    *,
    exp_name: str,
    two_way: bool,
    cal_source: str | None,
    collection_meta: dict[str, Any] | None,
    train_meta: dict[str, Any] | None,
    offline: OfflineEvalResult,
    sumo: SumoEvalResult | None,
    out_dir: Path,
) -> None:
    """Print a concise human-readable pipeline summary to stdout."""
    print(f"exp_name:      {exp_name}   two_way: {'yes' if two_way else 'no'}")
    if cal_source is not None:
        print(f"calibration:   {cal_source}")

    if collection_meta is not None:
        print(
            f"collect:       {collection_meta['n_runs_executed']} runs "
            f"({collection_meta['n_runs_kept']} kept) | "
            f"{collection_meta['n_snapshots']} snapshots -> {collection_meta['dataset_path']}"
        )

    if train_meta is not None:
        print(
            f"train:         best_epoch={train_meta['best_epoch']} | "
            f"val_loss={train_meta['best_val_loss']:.4f} | "
            f"val_exact={train_meta['val_exact_match']:.4f} -> {train_meta['model_dir']}"
        )

    s = offline.summary
    inf_mean = s["inference_time_ms"]["mean"]
    print(
        f"offline:       {s['n_snapshots']} snapshots | "
        f"valid={s['constrained_valid_rate']:.4f} (free={s['free_valid_rate']:.4f}) | "
        f"exact={s['constrained_exact_match_rate']:.4f} | "
        f"gain_vs_fcfs={_fmt_optional(s['mean_gain_vs_fcfs_pct'], 2, '%')} | "
        f"gap_vs_target={_fmt_optional(s['mean_gap_vs_target_pct'], 2, '%')} | "
        f"inf={inf_mean:.3f} ms | "
        f"speedup_vs_ga={_fmt_optional(s['speedup_vs_ga'], 2, 'x')}"
    )

    if sumo is not None:
        ss = sumo.summary
        print(
            f"sumo:          {ss['n_runs']} runs | "
            f"collisions={ss['total_collisions']} | "
            f"teleports={ss['total_teleports']}"
        )
        print("  rate | method         | clearing(s) | avg_wait(s) | decision(ms) | col | tel")
        for row in ss["by_method_rate"]:
            dec = _fmt_optional(row["average_decision_time_ms_mean"], 3)
            print(
                f"  {row['arrival_rate']:<4g} | {row['method']:<14s} | "
                f"{row['clearing_time_mean']:>11.2f} | "
                f"{row['average_waiting_time_mean']:>11.2f} | "
                f"{dec:>12s} | "
                f"{row['collisions_total']:>3d} | "
                f"{row['teleports_total']:>3d}"
            )
        paired = ss.get("paired_vs_baselines", {})
        for ref, comp in paired.items():
            ct_gain = comp["clearing_time"]["gain_pct_mean"]
            wt_gain = comp["average_waiting_time"]["gain_pct_mean"]
            speedup = _fmt_optional(comp["decision_speedup"], 2, "x")
            print(
                f"  vs {ref:<14s} ({comp['n_pairs']} pairs): "
                f"clearing_gain={ct_gain:.2f}% | "
                f"wait_gain={wt_gain:.2f}% | "
                f"speedup={speedup}"
            )

    print(f"report_dir:    {out_dir.as_posix()}")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with all Stage 1-4 spec defaults."""
    parser = argparse.ArgumentParser(
        description=(
            "End-to-end Seq2Seq MLOps pipeline: collect snapshots, train, "
            "evaluate offline and optionally benchmark live in SUMO."
        )
    )
    parser.add_argument(
        "--exp-name",
        type=_validate_exp_name,
        required=True,
        help="experiment name (non-empty, no '/' or '\\\\'); names model, dataset and report dirs",
    )
    parser.add_argument(
        "--two-way",
        action="store_true",
        help="two-way roads (Stage 2: 4 lanes, turns); default is one-way roads",
    )
    parser.add_argument(
        "--placeholder-values",
        action="store_true",
        help="use DEFAULT_CROSSING_TIME and SWITCH_TIME instead of loading a calibration file",
    )

    # Stage 1: Snapshot collection.
    stage1 = parser.add_argument_group("Stage 1: snapshot collection")
    stage1.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="existing labelled JSONL dataset (skips Stage 1 collection if provided)",
    )
    stage1.add_argument(
        "--collect-methods",
        nargs="+",
        choices=CONTROLLER_METHODS,
        default=list(DEFAULT_COLLECT_METHODS),
        help="controller methods for Stage 1 collection (default: hybrid)",
    )
    stage1.add_argument(
        "--collect-rates",
        nargs="+",
        type=float,
        default=list(DEFAULT_COLLECT_RATES),
        help="arrival rates in cars/s per lane for collection (default: 0.1 0.15 0.2 0.25)",
    )
    stage1.add_argument(
        "--collect-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_COLLECT_SEEDS),
        help="scenario seeds for collection (default: 0 1 2 3 4)",
    )
    stage1.add_argument(
        "--collect-n-cars",
        type=int,
        default=60,
        help="number of cars per Stage 1 collection run (default: 60)",
    )
    stage1.add_argument(
        "--min-cars",
        type=int,
        default=DEFAULT_MIN_CARS,
        help="minimum vehicles in a kept snapshot (default: 2)",
    )
    stage1.add_argument(
        "--min-codes",
        type=int,
        default=DEFAULT_MIN_CODES,
        help="minimum valid codes in a kept snapshot (default: 2)",
    )
    stage1.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="disable snapshot deduplication in build_snapshot_dataset",
    )
    stage1.add_argument(
        "--brute-force-max-codes",
        type=int,
        default=DEFAULT_BRUTE_FORCE_MAX_CODES,
        help="maximum number of valid codes solved by brute force (default: 10000)",
    )
    stage1.add_argument(
        "--strict",
        action="store_true",
        help="abort Stage 1 immediately if any collection run has collisions or teleports",
    )

    # Stage 2: Seq2Seq training.
    stage2 = parser.add_argument_group("Stage 2: Seq2Seq training")
    stage2.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="existing checkpoint dir or weights.pt (skips Stage 2 and Stage 1)",
    )
    stage2.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="GRU hidden state size per direction (default: 64)",
    )
    stage2.add_argument(
        "--embed-dim",
        type=int,
        default=16,
        help="decoder token embedding size (default: 16)",
    )
    stage2.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="number of stacked GRU layers (default: 1)",
    )
    stage2.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="dropout probability in [0.0, 0.5] (default: 0.1)",
    )
    stage2.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="maximum number of training epochs (default: 40)",
    )
    stage2.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="mini-batch size (default: 64)",
    )
    stage2.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="AdamW learning rate (default: 1e-3)",
    )
    stage2.add_argument(
        "--patience",
        type=int,
        default=8,
        help="early stopping patience in epochs (default: 8)",
    )
    stage2.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="fraction of groups for validation (default: 0.15)",
    )
    stage2.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="fraction of groups for held-out test (default: 0.15)",
    )
    stage2.add_argument(
        "--group-col",
        type=_parse_group_col,
        default="seed",
        help='column for grouped split; pass "none" to split by row (default: seed)',
    )
    stage2.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for split, weights, shuffling and offline GA benchmark (default: 0)",
    )
    stage2.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device (default: cpu)",
    )

    # Stage 3: Offline evaluation.
    stage3 = parser.add_argument_group("Stage 3: offline evaluation")
    stage3.add_argument(
        "--ga-benchmark-samples",
        type=int,
        default=50,
        help="number of offline test snapshots timed live with GA (default: 50)",
    )

    # Stage 4: Live SUMO evaluation.
    stage4 = parser.add_argument_group("Stage 4: live SUMO evaluation")
    stage4.add_argument(
        "--skip-sumo",
        action="store_true",
        help="skip live SUMO evaluation (offline-only iteration)",
    )
    stage4.add_argument(
        "--eval-methods",
        nargs="+",
        choices=RUN_METHODS,
        default=list(DEFAULT_EVAL_METHODS),
        help="methods benchmarked live in SUMO (default: seq2seq fcfs ga hybrid traffic_lights)",
    )
    stage4.add_argument(
        "--eval-rates",
        nargs="+",
        type=float,
        default=list(DEFAULT_EVAL_RATES),
        help="arrival rates in cars/s per lane for live SUMO eval (default: 0.1 0.2)",
    )
    stage4.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_EVAL_SEEDS),
        help="unseen scenario seeds for live SUMO eval (default: 100 101 102 103 104)",
    )
    stage4.add_argument(
        "--eval-n-cars",
        type=int,
        default=60,
        help="number of cars per live SUMO evaluation run (default: 60)",
    )
    stage4.add_argument(
        "--allow-seen-seeds",
        action="store_true",
        help="allow live SUMO evaluation on seeds seen during collection/training",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Seq2Seq MLOps pipeline stages, save reports, print summary, and return 0."""
    parser = build_parser()
    args = parser.parse_args(argv)

    run_stage_1 = args.dataset is None and args.model_path is None
    run_stage_2 = args.model_path is None
    run_stage_4 = not args.skip_sumo

    # Step 1: fail fast before any SUMO/PyTorch work if collect and eval seeds overlap.
    if run_stage_1 and run_stage_4 and not args.allow_seen_seeds:
        overlap = sorted(set(args.collect_seeds) & set(args.eval_seeds))
        if overlap:
            parser.error(
                f"--eval-seeds must not overlap --collect-seeds "
                f"(overlapping seeds: {overlap}); pass --allow-seen-seeds to override"
            )

    # Step 2: resolve calibration times whenever Stage 1 or Stage 4 will talk to SUMO.
    crossing_time: float | None = None
    switch_time: float | None = None
    cal_source: str | None = None
    if run_stage_1 or run_stage_4:
        if args.placeholder_values:
            crossing_time = DEFAULT_CROSSING_TIME
            switch_time = SWITCH_TIME
            cal_source = "placeholders"
        else:
            cal_path = CALIBRATION_TWO_WAY_PATH if args.two_way else CALIBRATION_PATH
            try:
                values = load_calibration(cal_path)
            except FileNotFoundError as exc:
                raise SystemExit(str(exc)) from exc
            crossing_time = values["crossing_time"]
            switch_time = values["switch_time"]
            cal_source = cal_path.as_posix()

    dataset_path: Path | None = (
        args.dataset
        if args.dataset is not None
        else (Path("data") / f"snapshots_{args.exp_name}.jsonl" if run_stage_1 else None)
    )
    model_dir: Path = (
        args.model_path if args.model_path is not None else Path("models") / args.exp_name
    )

    # Step 3: Stage 1 (collect SUMO snapshots and label them).
    collection_meta: dict[str, Any] | None = None
    if run_stage_1:
        assert dataset_path is not None
        assert crossing_time is not None and switch_time is not None
        run_dirs: list[Path] = []
        n_runs_executed = 0
        for method in args.collect_methods:
            for rate in args.collect_rates:
                for seed in args.collect_seeds:
                    result = run_one(
                        method,
                        seed=seed,
                        arrival_rate=rate,
                        crossing_time=crossing_time,
                        switch_time=switch_time,
                        n_cars=args.collect_n_cars,
                        two_way=args.two_way,
                        record_snapshots=True,
                    )
                    n_runs_executed += 1
                    if result.collisions > 0 or result.teleports > 0:
                        if args.strict:
                            raise RuntimeError(
                                f"run {result.run_id!r} failed --strict check: "
                                f"{result.collisions} collisions, {result.teleports} teleports"
                            )
                        logger.warning(
                            "run %s: %d collisions, %d teleports, run excluded from the dataset",
                            result.run_id,
                            result.collisions,
                            result.teleports,
                        )
                    else:
                        run_dirs.append(Path(LOGS_DIR) / result.run_id)

        collected_df = build_snapshot_dataset(
            run_dirs,
            min_cars=args.min_cars,
            min_codes=args.min_codes,
            deduplicate=not args.no_deduplicate,
            brute_force_max_codes=args.brute_force_max_codes,
        )
        save_dataset(collected_df, dataset_path)
        collection_meta = {
            "n_runs_executed": n_runs_executed,
            "n_runs_kept": len(run_dirs),
            "n_snapshots": int(len(collected_df)),
            "dataset_path": dataset_path.as_posix(),
        }

    # Step 4: Stage 2 (train Seq2Seq model and save checkpoint).
    train_meta: dict[str, Any] | None = None
    if run_stage_2:
        assert dataset_path is not None
        train_df = load_dataset(dataset_path)
        model_config = {
            "hidden_size": args.hidden_size,
            "embed_dim": args.embed_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        }
        train_config = {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "group_col": args.group_col,
            "seed": args.seed,
            "device": args.device,
        }
        train_result = train_seq2seq(
            train_df,
            model_config=model_config,
            train_config=train_config,
        )
        metadata = _infer_metadata(train_df, dataset_path)
        save_seq2seq_model(model_dir, train_result, metadata=metadata)
        train_meta = {
            "model_dir": model_dir.as_posix(),
            "best_epoch": int(train_result.best_epoch),
            "best_val_loss": float(train_result.best_val_loss),
            "val_token_accuracy": float(train_result.val_token_accuracy),
            "val_exact_match": float(train_result.val_exact_match),
            "train_time_s": float(train_result.train_time_s),
        }

    # Step 5: Stage 3 (leak-free held-out test-split offline evaluation).
    test_df, all_dataset_seeds, split_meta = load_test_split(model_dir, dataset_path=dataset_path)
    raw_target = split_meta.get("target_col")
    target_col = str(raw_target) if raw_target else "best_code"
    predictor = (
        load_seq2seq_predictor(model_dir)
        if args.device == "cpu"
        else load_seq2seq_predictor(model_dir, device=args.device)
    )
    offline_result = evaluate_offline(
        predictor,
        test_df,
        target_col=target_col,
        ga_benchmark_samples=args.ga_benchmark_samples,
        seed=args.seed,
    )

    # Step 6: Stage 4 (optional live SUMO evaluation on unseen seeds).
    sumo_result: SumoEvalResult | None = None
    if run_stage_4:
        assert crossing_time is not None and switch_time is not None
        forbidden_seeds = None if args.allow_seen_seeds else all_dataset_seeds
        sumo_result = evaluate_sumo(
            model_dir,
            methods=args.eval_methods,
            arrival_rates=args.eval_rates,
            seeds=args.eval_seeds,
            n_cars=args.eval_n_cars,
            crossing_time=crossing_time,
            switch_time=switch_time,
            two_way=args.two_way,
            forbidden_seeds=forbidden_seeds,
        )

    # Step 7: save reports and print concise summary.
    out_dir = Path("results") / "seq2seq" / args.exp_name
    pipeline_meta: dict[str, Any] = {
        "exp_name": args.exp_name,
        "model_path": model_dir.as_posix(),
        "model_id": offline_result.model_id,
        "two_way": args.two_way,
        "stages": {
            "collect": run_stage_1,
            "train": run_stage_2,
            "offline_eval": True,
            "sumo_eval": run_stage_4,
        },
        "allow_seen_seeds": args.allow_seen_seeds,
    }
    if dataset_path is not None:
        pipeline_meta["dataset_path"] = dataset_path.as_posix()
    elif split_meta.get("dataset_path") is not None:
        pipeline_meta["dataset_path"] = split_meta["dataset_path"]
    if cal_source is not None:
        pipeline_meta["calibration_source"] = cal_source
    if collection_meta is not None:
        pipeline_meta["collection"] = collection_meta
    if train_meta is not None:
        pipeline_meta["training"] = train_meta

    save_eval_report(
        out_dir,
        offline=offline_result,
        sumo=sumo_result,
        pipeline_meta=pipeline_meta,
    )
    _print_summary(
        exp_name=args.exp_name,
        two_way=args.two_way,
        cal_source=cal_source,
        collection_meta=collection_meta,
        train_meta=train_meta,
        offline=offline_result,
        sumo=sumo_result,
        out_dir=out_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
