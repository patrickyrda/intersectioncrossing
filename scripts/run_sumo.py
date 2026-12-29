"""Launch one SUMO run for one method and print a short summary.

See ``specs/run.md#command-line``. This script is the only part of the run code that
reads the calibration files: ``results/calibration.json``, or
``results/calibration_two_way.json`` with ``--two-way`` or ``--two-intersections`` (none
with ``--placeholder-values``).

Usage, from the repo root with the virtual environment active:
    python scripts/run_sumo.py --method ga --seed 3 --arrival-rate 0.2
    python scripts/run_sumo.py --method traffic_lights --placeholder-values --gui
    python scripts/run_sumo.py --method ga --two-way --placeholder-values
    python scripts/run_sumo.py --method seq2seq --model-path models/v1 --two-way
    python scripts/run_sumo.py --method hybrid --two-intersections --connecting-length 100
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH, load_calibration
from aim.fitness import SWITCH_TIME
from aim.runner import LOGS_DIR, RUN_METHODS, SCENARIO_ROOT, run_one, run_two_intersections
from aim.sumo_env import DEFAULT_CROSSING_TIME
from aim.two_intersection_network import CONNECTING_LENGTH


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(description="Run one SUMO run for one method.")
    parser.add_argument("--method", required=True, choices=RUN_METHODS, help="method to run")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument(
        "--arrival-rate",
        type=float,
        default=0.2,
        help="mean arrival rate in cars/s per lane (default: 0.2)",
    )
    parser.add_argument("--n-cars", type=int, default=60, help="number of cars (default: 60)")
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
    parser.add_argument("--gui", action="store_true", help="open sumo-gui to watch the run")
    parser.add_argument(
        "--record-snapshots",
        action="store_true",
        help="record per-replan snapshots into snapshots.jsonl",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help="Seq2Seq checkpoint folder or its weights.pt (only with --method seq2seq, required)",
    )
    parser.add_argument(
        "--two-intersections",
        action="store_true",
        help="two adjacent intersections, always on two-way roads",
    )
    parser.add_argument(
        "--connecting-length",
        type=float,
        help="distance in m between the two intersections "
        f"(default: {CONNECTING_LENGTH:g}, needs --two-intersections)",
    )
    parser.add_argument(
        "--hold-when-full",
        action="store_true",
        help="hold the cars that have no room on the connecting road (needs --two-intersections)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one SUMO run from the command-line arguments, print a summary and return 0."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.two_intersections and (args.record_snapshots or args.model_path is not None):
        parser.error("--record-snapshots and --model-path do not work with --two-intersections")
    if not args.two_intersections and (args.connecting_length is not None or args.hold_when_full):
        parser.error("--connecting-length and --hold-when-full need --two-intersections")

    if args.placeholder_values:
        crossing_time = DEFAULT_CROSSING_TIME
        switch_time = SWITCH_TIME
        source = "placeholders"
    else:
        two_way = args.two_way or args.two_intersections
        path = CALIBRATION_TWO_WAY_PATH if two_way else CALIBRATION_PATH
        try:
            values = load_calibration(path)
        except FileNotFoundError as exc:
            raise SystemExit(str(exc)) from exc
        crossing_time = values["crossing_time"]
        switch_time = values["switch_time"]
        source = path.as_posix()

    if args.two_intersections:
        length = CONNECTING_LENGTH if args.connecting_length is None else args.connecting_length
        result = run_two_intersections(
            args.method,
            seed=args.seed,
            arrival_rate=args.arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=args.n_cars,
            gui=args.gui,
            connecting_length=length,
            hold_when_full=args.hold_when_full,
        )[0]  # A and B have the same duration, collisions and teleports: one simulation
        run_id = result.run_id.removesuffix("-A")
        roads = f"two intersections: {length:g} m"
        logs = f"{run_id}-A/ and -B/"
    else:
        result = run_one(
            args.method,
            seed=args.seed,
            arrival_rate=args.arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=args.n_cars,
            gui=args.gui,
            two_way=args.two_way,
            record_snapshots=args.record_snapshots,
            model_path=args.model_path,
        )
        run_id = result.run_id
        roads = f"two_way: {'yes' if args.two_way else 'no'}"
        logs = f"{run_id}/ (vehicles.csv, queues.csv, decisions.csv, run.json)"

    scenario = (SCENARIO_ROOT / run_id).as_posix()
    print(f"run_id:        {run_id}")
    print(
        f"method:        {args.method}   seed: {args.seed}   "
        f"arrival_rate: {args.arrival_rate}   cars: {args.n_cars}   {roads}"
    )
    values = f"crossing_time {round(crossing_time, 6)}, switch_time {round(switch_time, 6)}"
    print(f"values:        {values} ({source})")
    print(f"duration:      {result.duration_s:.1f} s simulated, {result.steps_run} steps")
    print(f"collisions:    {result.collisions}   teleports: {result.teleports}")
    print(f"scenario:      {scenario}/")
    print(f"logs:          {LOGS_DIR}/{logs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
