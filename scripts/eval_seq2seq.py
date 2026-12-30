"""Evaluate a trained Seq2Seq checkpoint offline and/or live in SUMO.

See ``specs/seq2seq_eval.md#5-standalone-evaluation-cli-scriptseval_seq2seqpy``.
Never imports ``torch`` or ``traci`` at import time: ``load_seq2seq_predictor`` is
imported lazily only when offline evaluation runs.

Usage, from the repo root with the virtual environment active:
    python scripts/eval_seq2seq.py --model-path models/two_way_v1
    python scripts/eval_seq2seq.py --model-path models/two_way_v1 --skip-sumo
    python scripts/eval_seq2seq.py --model-path models/two_way_v1 --two-way --placeholder-values
    python scripts/eval_seq2seq.py --model-path models/two_way_v1 \
        --external-test-dataset data/ext_test.jsonl --skip-sumo
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH, load_calibration
from aim.dataset import load_dataset
from aim.fitness import SWITCH_TIME
from aim.runner import RUN_METHODS
from aim.seq2seq_eval import (
    OfflineEvalResult,
    SumoEvalResult,
    evaluate_offline,
    evaluate_sumo,
    load_test_split,
    save_eval_report,
)
from aim.sumo_env import DEFAULT_CROSSING_TIME

DEFAULT_SUMO_METHODS: tuple[str, ...] = ("seq2seq", "fcfs", "ga", "hybrid", "traffic_lights")
"""Default methods benchmarked in live SUMO."""

DEFAULT_ARRIVAL_RATES: tuple[float, ...] = (0.1, 0.2)
"""Default arrival rates (cars/s per lane) for live SUMO evaluation."""

DEFAULT_EVAL_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)
"""Default unseen scenario seeds for live SUMO evaluation."""


def load_seq2seq_predictor(model_path: str | Path) -> Any:
    """Lazily import PyTorch-backed ``aim.seq2seq.load_seq2seq_predictor`` and load a model."""
    from aim.seq2seq import load_seq2seq_predictor as _load_seq2seq_predictor

    return _load_seq2seq_predictor(model_path)


def _resolve_model_dir(model_path: Path) -> Path:
    """Return the checkpoint directory for either a directory path or its ``weights.pt``."""
    return model_path.parent if model_path.is_file() or model_path.suffix == ".pt" else model_path


def _infer_model_id(model_path: Path) -> str:
    """Infer ``model_id`` from a checkpoint directory or ``weights.pt`` path."""
    resolved_dir = _resolve_model_dir(model_path)
    return resolved_dir.name or str(model_path)


def _resolve_two_way(model_path: Path, cli_two_way: bool | None) -> bool:
    """Resolve Stage 2 flag from CLI override or ``config.json['metadata']['two_way']``."""
    if cli_two_way is not None:
        return cli_two_way
    config_path = _resolve_model_dir(model_path) / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        metadata = config.get("metadata")
        if isinstance(metadata, dict) and isinstance(metadata.get("two_way"), bool):
            return metadata["two_way"]
    return False


def _fmt_optional(value: float | None, digits: int = 2, suffix: str = "") -> str:
    """Format an optional float for stdout summary lines."""
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def _print_summary(
    *,
    model_id: str,
    two_way: bool,
    out_dir: Path,
    offline: OfflineEvalResult | None,
    sumo: SumoEvalResult | None,
    cal_source: str | None,
) -> None:
    """Print a concise human-readable evaluation summary to stdout."""
    print(f"model_id:      {model_id}   two_way: {'yes' if two_way else 'no'}")
    if cal_source is not None:
        print(f"calibration:   {cal_source}")

    if offline is not None:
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
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(
        description="Evaluate an existing Seq2Seq checkpoint offline and/or live in SUMO."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="checkpoint directory (e.g. models/two_way_v1) or its weights.pt file",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="override config.json's dataset_path for leak-free test-split reconstruction",
    )
    parser.add_argument(
        "--external-test-dataset",
        type=Path,
        default=None,
        help="evaluate offline on all rows of a separate JSONL file instead of load_test_split",
    )
    parser.add_argument(
        "--skip-offline",
        action="store_true",
        help="skip offline test-split evaluation",
    )
    parser.add_argument(
        "--skip-sumo",
        action="store_true",
        help="skip live SUMO evaluation",
    )
    parser.add_argument(
        "--ga-benchmark-samples",
        type=int,
        default=50,
        help="number of offline test snapshots timed live with GA (default: 50)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for offline GA benchmark subset and GA runs (default: 0)",
    )
    parser.add_argument(
        "--sumo-methods",
        nargs="+",
        choices=RUN_METHODS,
        default=list(DEFAULT_SUMO_METHODS),
        help="methods to benchmark live in SUMO (default: seq2seq fcfs ga hybrid traffic_lights)",
    )
    parser.add_argument(
        "--arrival-rates",
        nargs="+",
        type=float,
        default=list(DEFAULT_ARRIVAL_RATES),
        help="arrival rates in cars/s per lane for live SUMO evaluation (default: 0.1 0.2)",
    )
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_EVAL_SEEDS),
        help="scenario seeds for live SUMO evaluation (default: 100 101 102 103 104)",
    )
    parser.add_argument(
        "--n-cars",
        type=int,
        default=60,
        help="number of cars per live SUMO simulation (default: 60)",
    )
    parser.add_argument(
        "--two-way",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="force Stage 2 (--two-way) or Stage 1 (--no-two-way); "
        "omit to infer from config.json metadata (fallback: False)",
    )
    parser.add_argument(
        "--placeholder-values",
        action="store_true",
        help="use DEFAULT_CROSSING_TIME and SWITCH_TIME instead of loading a calibration file",
    )
    parser.add_argument(
        "--allow-seen-seeds",
        action="store_true",
        help="disable the forbidden_seeds check during live SUMO evaluation",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output report directory (default: results/seq2seq/<model_id>/)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run offline and/or live SUMO evaluation, save reports, print summary, and return 0."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.skip_offline and args.skip_sumo:
        parser.error("cannot pass both --skip-offline and --skip-sumo")

    two_way = _resolve_two_way(args.model_path, args.two_way)

    offline_result: OfflineEvalResult | None = None
    sumo_result: SumoEvalResult | None = None
    all_dataset_seeds: set[int] | None = None
    split_meta: dict[str, Any] | None = None

    if not args.skip_offline:
        if args.external_test_dataset is not None:
            test_df = load_dataset(args.external_test_dataset)
            if "seed" in test_df.columns:
                all_dataset_seeds = {int(s) for s in test_df["seed"].dropna().unique()}
            else:
                all_dataset_seeds = set()
            target_col = "best_code"
        else:
            test_df, all_dataset_seeds, split_meta = load_test_split(
                args.model_path, dataset_path=args.dataset
            )
            raw_target = split_meta.get("target_col")
            target_col = str(raw_target) if raw_target else "best_code"

        predictor = load_seq2seq_predictor(args.model_path)
        offline_result = evaluate_offline(
            predictor,
            test_df,
            target_col=target_col,
            ga_benchmark_samples=args.ga_benchmark_samples,
            seed=args.seed,
        )

    cal_source: str | None = None
    if not args.skip_sumo:
        if args.placeholder_values:
            crossing_time = DEFAULT_CROSSING_TIME
            switch_time = SWITCH_TIME
            cal_source = "placeholders"
        else:
            cal_path = CALIBRATION_TWO_WAY_PATH if two_way else CALIBRATION_PATH
            try:
                values = load_calibration(cal_path)
            except FileNotFoundError as exc:
                raise SystemExit(str(exc)) from exc
            crossing_time = values["crossing_time"]
            switch_time = values["switch_time"]
            cal_source = cal_path.as_posix()

        if args.allow_seen_seeds:
            forbidden_seeds: set[int] | None = None
        else:
            if all_dataset_seeds is None:
                _, all_dataset_seeds, split_meta = load_test_split(
                    args.model_path, dataset_path=args.dataset
                )
            forbidden_seeds = all_dataset_seeds

        sumo_result = evaluate_sumo(
            args.model_path,
            methods=args.sumo_methods,
            arrival_rates=args.arrival_rates,
            seeds=args.eval_seeds,
            n_cars=args.n_cars,
            crossing_time=crossing_time,
            switch_time=switch_time,
            two_way=two_way,
            forbidden_seeds=forbidden_seeds,
        )

    if offline_result is not None:
        model_id = offline_result.model_id
    elif sumo_result is not None:
        model_id = sumo_result.model_id
    else:
        model_id = _infer_model_id(args.model_path)

    out_dir = args.out if args.out is not None else Path("results") / "seq2seq" / model_id
    pipeline_meta: dict[str, Any] = {
        "model_path": args.model_path.as_posix(),
        "model_id": model_id,
        "two_way": two_way,
        "skip_offline": args.skip_offline,
        "skip_sumo": args.skip_sumo,
        "allow_seen_seeds": args.allow_seen_seeds,
    }
    if args.external_test_dataset is not None:
        pipeline_meta["external_test_dataset"] = args.external_test_dataset.as_posix()
    elif split_meta is not None and split_meta.get("dataset_path") is not None:
        pipeline_meta["dataset_path"] = split_meta["dataset_path"]
    if cal_source is not None:
        pipeline_meta["calibration_source"] = cal_source

    save_eval_report(
        out_dir,
        offline=offline_result,
        sumo=sumo_result,
        pipeline_meta=pipeline_meta,
    )
    _print_summary(
        model_id=model_id,
        two_way=two_way,
        out_dir=out_dir,
        offline=offline_result,
        sumo=sumo_result,
        cal_source=cal_source,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
