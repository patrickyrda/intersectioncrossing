"""Run FCFS SUMO simulations to calibrate ``crossing_time`` and ``switch_time``.

See ``specs/calibration.md#calibration-script``. Builds one-way scenarios (two-way with
``--two-way``) under ``sumo/calibration/``, runs the V2I controller in FCFS mode through
``SumoEnv``, saves raw run logs under ``sumo_output/calibration/``, computes the medians
via ``aim.calibration`` and writes them to ``--out`` (default: ``results/calibration.json``,
or ``results/calibration_two_way.json`` with ``--two-way``).

Usage, from the repo root with the virtual environment active:
    python scripts/calibrate.py
    python scripts/calibrate.py --two-way
    python scripts/calibrate.py --arrival-rates 0.2 --seeds 0 --n-cars 20 --min-samples 1
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aim.calibration import (
    CALIBRATION_PATH,
    CALIBRATION_TWO_WAY_PATH,
    MIN_SAMPLES,
    compute_calibration,
    save_calibration,
)
from aim.controller import ControllerConfig, VehicleLogRow, run_controller, save_run_logs
from aim.generator import generate_batch
from aim.sumo_env import STOP_MARGIN, SumoEnv, SumoEnvConfig
from aim.sumo_network import (
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    build_network,
    write_routes,
    write_sumocfg,
)

DEFAULT_ARRIVAL_RATES: tuple[float, ...] = (0.1, 0.2)
"""Default arrival rates (cars/s/lane) used for calibration runs."""

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
"""Default random seeds used for calibration runs."""

DEFAULT_N_CARS: int = 60
"""Default number of vehicles generated per calibration run."""

SCENARIO_ROOT: Path = Path("sumo") / "calibration"
"""Directory under which per-run calibration SUMO scenarios are written."""

LOGS_DIR: Path = Path("sumo_output") / "calibration"
"""Directory under which raw calibration run logs are saved."""


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(
        description="Calibrate crossing_time and switch_time from SUMO FCFS runs."
    )
    parser.add_argument(
        "--arrival-rates",
        type=float,
        nargs="+",
        default=list(DEFAULT_ARRIVAL_RATES),
        help="mean arrival rates in cars/s per lane (default: 0.1 0.2)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="random seeds for scenario generation and SUMO (default: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--n-cars",
        type=int,
        default=DEFAULT_N_CARS,
        help="number of cars per run (default: 60)",
    )
    parser.add_argument(
        "--two-way",
        action="store_true",
        help="two-way roads: 4 lanes, cars can turn (default: one-way roads)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output JSON path (default: results/calibration.json, or "
        "results/calibration_two_way.json with --two-way)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=MIN_SAMPLES,
        help="minimum required samples for each gap kind (default: 30)",
    )
    return parser


def _build_setup(
    net_config: NetworkConfig,
    vtype: VehicleTypeConfig,
    sim_config: SimConfig,
    arrival_rates: list[float],
    seeds: list[int],
    n_cars: int,
) -> dict[str, Any]:
    """Return the informational ``setup`` dictionary stored in the calibration file."""
    return {
        "network": asdict(net_config),
        "vehicle_type": asdict(vtype),
        "step_length": sim_config.step_length,
        "stop_margin": STOP_MARGIN,
        "method": "fcfs",
        "arrival_rates": list(arrival_rates),
        "seeds": list(seeds),
        "n_cars": n_cars,
        "date": datetime.now(UTC).date().isoformat(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run calibration simulations, write the calibration JSON and print a summary."""
    args = build_parser().parse_args(argv)

    net_config = NetworkConfig(two_way=args.two_way)
    vtype = VehicleTypeConfig()
    sim_config = SimConfig()
    prefix = "two_way-" if args.two_way else ""

    all_logs: list[list[VehicleLogRow]] = []

    for rate in args.arrival_rates:
        for seed in args.seeds:
            scenario_dir = SCENARIO_ROOT / f"{prefix}r{rate}-s{seed}"
            net_path = build_network(scenario_dir, net_config)
            vehicles = generate_batch(args.n_cars, seed, rate, two_way=args.two_way)
            rou_path = write_routes(
                vehicles, scenario_dir / "crossing.rou.xml", vtype, two_way=args.two_way
            )
            cfg_path = write_sumocfg(
                net_path, rou_path, scenario_dir / "crossing.sumocfg", sim_config
            )

            run_id = f"{prefix}calib-r{rate}-s{seed}"
            env_config = SumoEnvConfig(sumocfg=cfg_path, seed=seed, two_way=args.two_way)
            controller_config = ControllerConfig(
                method="fcfs",
                seed=seed,
                arrival_rate=rate,
                run_id=run_id,
            )

            with SumoEnv(env_config) as env:
                result = run_controller(env, controller_config)

            missing_entries = sum(1 for row in result.vehicle_log if row.entry_time is None)
            if result.collisions > 0 or result.teleports > 0 or missing_entries > 0:
                raise RuntimeError(
                    f"Calibration run {run_id!r} failed validation: "
                    f"collisions={result.collisions}, teleports={result.teleports}, "
                    f"missing_entry_time={missing_entries}"
                )

            save_run_logs(result, LOGS_DIR)
            all_logs.append(result.vehicle_log)

    values = compute_calibration(all_logs, min_samples=args.min_samples)
    values["setup"] = _build_setup(
        net_config=net_config,
        vtype=vtype,
        sim_config=sim_config,
        arrival_rates=args.arrival_rates,
        seeds=args.seeds,
        n_cars=args.n_cars,
    )
    default_path = CALIBRATION_TWO_WAY_PATH if args.two_way else CALIBRATION_PATH
    out_path = save_calibration(values, args.out or default_path)
    print(
        f"crossing_time = {values['crossing_time']:.4f} s "
        f"(n={values['n_crossing_samples']}), "
        f"switch_time = {values['switch_time']:.4f} s "
        f"(n={values['n_switch_samples']}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
