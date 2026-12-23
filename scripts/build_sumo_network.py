"""Build a complete, runnable stage-1 SUMO scenario on disk (specs/sumo_network.md#build-script).

Writes `<prefix>.net.xml`, `<prefix>.rou.xml` and `<prefix>.sumocfg` (plus the plain
XML sources of the network) in `--out-dir`. Needs Eclipse SUMO's `netconvert` on
`PATH` or in `$SUMO_HOME/bin`.

Usage, from the repo root with the virtual environment active:
    python scripts/build_sumo_network.py
    python scripts/build_sumo_network.py --n-cars 50 --seed 3 --out-dir sumo/demo
    sumo-gui -c sumo/stage1/crossing.sumocfg
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from aim.generator import generate_batch
from aim.sumo_network import (
    JUNCTION_TYPES,
    MAX_SPEED,
    ROAD_LENGTH,
    STEP_LENGTH,
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    build_network,
    write_routes,
    write_sumocfg,
)

DEFAULT_OUT_DIR = Path("sumo") / "stage1"
DEFAULT_STAGE2_OUT_DIR = Path("sumo") / "stage2"


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(
        description="Build a runnable SUMO scenario (.net.xml, .rou.xml, .sumocfg)."
    )
    parser.add_argument(
        "--two-way",
        action="store_true",
        help="build the stage-2 two-way crossing (4 lanes, 12 manoeuvres)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output directory (default: sumo/stage1, or sumo/stage2 with --two-way)",
    )
    parser.add_argument("--prefix", default="crossing", help="file name prefix")
    parser.add_argument(
        "--road-length", type=float, default=ROAD_LENGTH, help="length of each road arm (m)"
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=MAX_SPEED,
        help="speed limit of every edge and max vehicle speed (m/s)",
    )
    parser.add_argument(
        "--junction-type",
        choices=JUNCTION_TYPES,
        default="priority",
        help="SUMO node type of the center junction",
    )
    parser.add_argument("--n-cars", type=int, default=20, help="number of cars to generate")
    parser.add_argument("--seed", type=int, default=0, help="seed of the car generator")
    parser.add_argument(
        "--arrival-rate", type=float, default=0.2, help="mean arrivals per second per lane"
    )
    parser.add_argument(
        "--step-length", type=float, default=STEP_LENGTH, help="simulation step (s)"
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=None,
        help="simulation end time (s); omitted = run until all cars have left",
    )
    return parser


def build_scenario(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Build the network, generate cars and write the route and config files.

    Args:
        args: Parsed command-line arguments (see ``build_parser``).

    Returns:
        Tuple ``(net_path, rou_path, cfg_path)``.

    Raises:
        ValueError: If an argument violates a config or generator rule.
    """
    net_config = NetworkConfig(
        road_length=args.road_length,
        max_speed=args.max_speed,
        junction_type=args.junction_type,
        two_way=args.two_way,
    )
    vtype = VehicleTypeConfig(max_speed=args.max_speed)
    sim_config = SimConfig(step_length=args.step_length, end_time=args.end_time)
    default_out_dir = DEFAULT_STAGE2_OUT_DIR if args.two_way else DEFAULT_OUT_DIR
    out_dir = default_out_dir if args.out_dir is None else Path(args.out_dir)

    net_path = build_network(out_dir, net_config, prefix=args.prefix)
    vehicles = generate_batch(n_cars=args.n_cars, seed=args.seed, arrival_rate=args.arrival_rate)
    rou_path = write_routes(
        vehicles, out_dir / f"{args.prefix}.rou.xml", vtype, two_way=args.two_way
    )
    cfg_path = write_sumocfg(net_path, rou_path, out_dir / f"{args.prefix}.sumocfg", sim_config)
    return net_path, rou_path, cfg_path


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, build the scenario and print the written paths; return the exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        paths = build_scenario(args)
    except ValueError as exc:
        parser.error(str(exc))
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
