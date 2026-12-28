"""Run a grid of SUMO runs, then label their snapshots into one JSONL dataset.

See ``specs/snapshot_dataset.md#6-lightweight-collection-script``. The times come from the
same calibration files as in ``scripts/run_sumo.py``: ``results/calibration.json``, or
``results/calibration_two_way.json`` with ``--two-way`` (none with
``--placeholder-values``).

Usage, from the repo root with the virtual environment active:
    python scripts/collect_snapshots.py --two-way
    python scripts/collect_snapshots.py --two-way --methods hybrid fcfs --seeds 0 1 2
    python scripts/collect_snapshots.py --placeholder-values --arrival-rates 0.2 --seeds 0
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH, load_calibration
from aim.dataset import save_dataset
from aim.fitness import SWITCH_TIME
from aim.runner import CONTROLLER_METHODS, LOGS_DIR, run_one
from aim.snapshot_dataset import build_snapshot_dataset
from aim.sumo_env import DEFAULT_CROSSING_TIME

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(description="Collect a labelled dataset of SUMO snapshots.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=CONTROLLER_METHODS,
        default=["hybrid"],
        help="methods that drive the cars (default: hybrid)",
    )
    parser.add_argument(
        "--arrival-rates",
        nargs="+",
        type=float,
        default=[0.1, 0.15, 0.2, 0.25],
        help="mean arrival rates in cars/s per lane (default: 0.1 0.15 0.2 0.25)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="random seeds (default: 0 1 2 3 4)",
    )
    parser.add_argument("--n-cars", type=int, default=60, help="cars per run (default: 60)")
    parser.add_argument(
        "--two-way",
        action="store_true",
        help="two-way roads: 4 lanes, cars can turn (default: one-way roads)",
    )
    parser.add_argument(
        "--placeholder-values",
        action="store_true",
        help="use DEFAULT_CROSSING_TIME and SWITCH_TIME instead of the calibration file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="dataset file (default: data/snapshots_two_way.jsonl with --two-way, "
        "else data/snapshots_one_way.jsonl)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the grid, save the labelled dataset, print a summary and return 0."""
    args = build_parser().parse_args(argv)

    if args.placeholder_values:
        crossing_time = DEFAULT_CROSSING_TIME
        switch_time = SWITCH_TIME
    else:
        path = CALIBRATION_TWO_WAY_PATH if args.two_way else CALIBRATION_PATH
        try:
            values = load_calibration(path)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        crossing_time = values["crossing_time"]
        switch_time = values["switch_time"]

    out_path = args.out
    if out_path is None:
        out_path = Path(f"data/snapshots_{'two' if args.two_way else 'one'}_way.jsonl")

    run_dirs: list[Path] = []
    n_runs = 0
    for method in args.methods:
        for rate in args.arrival_rates:
            for seed in args.seeds:
                result = run_one(
                    method,
                    seed=seed,
                    arrival_rate=rate,
                    crossing_time=crossing_time,
                    switch_time=switch_time,
                    n_cars=args.n_cars,
                    two_way=args.two_way,
                    record_snapshots=True,
                )
                n_runs += 1
                if result.collisions > 0 or result.teleports > 0:
                    logger.warning(
                        "run %s: %d collisions, %d teleports, run excluded from the dataset",
                        result.run_id,
                        result.collisions,
                        result.teleports,
                    )
                else:
                    run_dirs.append(Path(LOGS_DIR) / result.run_id)

    df = build_snapshot_dataset(run_dirs)
    save_dataset(df, out_path)

    n_brute_force = (df["label_source"] == "brute_force").sum()
    n_ga = (df["label_source"] == "ga").sum()
    print(f"runs:          {n_runs} executed, {len(run_dirs)} kept")
    print(f"snapshots:     {len(df)} kept ({n_brute_force} brute force, {n_ga} GA)")
    print(f"n_cars:        {df['n_cars'].min()} to {df['n_cars'].max()}")
    print(f"gain_pct:      {df['gain_pct'].mean():.2f} % on average")
    print(f"dataset:       {out_path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
