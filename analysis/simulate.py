"""Two-way FCFS runs in SUMO for calibration_two_way.ipynb: one row per car.

It uses the project's own code (network, cars, controller). The only addition is
``min_speed``, the lowest speed of each car before the junction: SUMO writes every car's
speed at every step to a file (its "FCD output"), and we keep the lowest value.
"""

import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from aim.controller import ControllerConfig, run_controller
from aim.generator import generate_batch
from aim.sumo_env import SumoEnv, SumoEnvConfig
from aim.sumo_network import NetworkConfig, build_network, write_routes, write_sumocfg

WORKERS = 6
"""Simulations running at the same time (each one is a SUMO and a Python process)."""


def lowest_speeds(fcd_path: Path) -> dict[str, float]:
    """Return the lowest speed (m/s) of each car on its incoming road."""
    lowest: dict[str, float] = {}
    for _, element in ET.iterparse(fcd_path):
        if element.tag == "vehicle" and "_in_" in element.get("lane"):
            car, speed = element.get("id"), float(element.get("speed"))
            lowest[car] = min(speed, lowest.get(car, speed))
        elif element.tag == "timestep":
            element.clear()  # frees the memory of the steps already read
    return lowest


def simulate(rate: float, seed: int, n_cars: int) -> pd.DataFrame:
    """Run one two-way FCFS simulation and return one row per car."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        cars = generate_batch(n_cars, seed, rate, two_way=True)
        network = build_network(out, NetworkConfig(two_way=True))
        routes = write_routes(cars, out / "crossing.rou.xml", two_way=True)
        sumocfg = write_sumocfg(network, routes, out / "crossing.sumocfg")
        speeds = out / "speeds.xml"
        speed_output = ("--fcd-output", str(speeds), "--fcd-output.attributes", "id,speed,lane")
        config = SumoEnvConfig(sumocfg, seed=seed, two_way=True, extra_args=speed_output)
        with SumoEnv(config) as env:
            result = run_controller(env, ControllerConfig(method="fcfs", seed=seed))
        lowest = lowest_speeds(speeds)

    if result.collisions or result.teleports:
        raise RuntimeError(f"rate {rate}, seed {seed}: collision or teleport, data not usable")
    table = pd.DataFrame(result.vehicle_log)
    table = table[["id", "lane", "movement", "arrival_time", "entry_time", "exit_time"]]
    return table.assign(min_speed=table["id"].map(lowest), rate=rate, seed=seed)


def simulate_all(rates: list[float], seeds: range, n_cars: int) -> pd.DataFrame:
    """Run every (rate, seed) pair, several at the same time, and return all the cars."""
    jobs = [(rate, seed, n_cars) for rate in rates for seed in seeds]
    with ProcessPoolExecutor(WORKERS) as pool:
        return pd.concat(pool.map(simulate, *zip(*jobs, strict=True)), ignore_index=True)
