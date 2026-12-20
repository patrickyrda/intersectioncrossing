"""One stage-1 SUMO run for any method, with its raw logs saved.

See ``specs/run.md#run_one``. ``run_one`` is the single way to launch our methods
(``"fcfs"``, ``"ga"``, ``"hybrid"``) and the traffic-light baseline. It never reads
``results/calibration.json``: the caller passes ``crossing_time`` and ``switch_time``.
"""

from pathlib import Path

from aim.controller import ControllerConfig, RunResult, run_controller, save_run_logs
from aim.generator import generate_batch
from aim.sumo_env import SumoEnv, SumoEnvConfig
from aim.sumo_network import NetworkConfig, build_network, write_routes, write_sumocfg
from aim.trafficlight_baseline import run_baseline

__all__ = [
    "CONTROLLER_METHODS",
    "LOGS_DIR",
    "RUN_METHODS",
    "SCENARIO_ROOT",
    "make_run_id",
    "run_one",
]

CONTROLLER_METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid")
"""Methods run by the V2I controller (``run_controller``)."""

RUN_METHODS: tuple[str, ...] = (*CONTROLLER_METHODS, "traffic_lights")
"""All methods accepted by ``run_one``."""

SCENARIO_ROOT: Path = Path("sumo") / "runs"
"""Directory under which each run's SUMO scenario is written (``<root>/<run_id>/``)."""

LOGS_DIR: str = "sumo_output"
"""Base directory of the raw run logs (``<dir>/<run_id>/``)."""


def make_run_id(method: str, seed: int, arrival_rate: float) -> str:
    """Return the run identifier ``f"{method}-r{arrival_rate}-s{seed}"``."""
    return f"{method}-r{arrival_rate}-s{seed}"


def run_one(
    method: str,
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    switch_time: float,
    n_cars: int = 60,
    gui: bool = False,
) -> RunResult:
    """Build the stage-1 scenario, run one method in SUMO and save its raw logs.

    Args:
        method: ``"fcfs"``, ``"ga"``, ``"hybrid"`` or ``"traffic_lights"``.
        seed: Seed of the car batch, of SUMO and of the controller.
        arrival_rate: Mean arrival rate in cars/s per lane.
        crossing_time: Crossing time (s) given to ``SumoEnv``.
        switch_time: Switching time (s) between conflicting movements (our methods only).
        n_cars: Number of cars of the batch.
        gui: Open ``sumo-gui`` instead of ``sumo``.

    Returns:
        The ``RunResult`` of the run (collisions and teleports are reported, not raised).

    Raises:
        ValueError: If ``method`` is not one of ``RUN_METHODS`` (checked before anything
            is built or started).
    """
    if method not in RUN_METHODS:
        raise ValueError(f"method must be one of {RUN_METHODS}, got {method!r}")

    is_lights = method == "traffic_lights"
    run_id = make_run_id(method, seed, arrival_rate)
    scenario_dir = SCENARIO_ROOT / run_id

    junction_type = "traffic_light" if is_lights else "priority"
    net_path = build_network(scenario_dir, NetworkConfig(junction_type=junction_type))
    rou_path = write_routes(
        generate_batch(n_cars, seed, arrival_rate), scenario_dir / "crossing.rou.xml"
    )
    cfg_path = write_sumocfg(net_path, rou_path, scenario_dir / "crossing.sumocfg")

    env_config = SumoEnvConfig(
        sumocfg=cfg_path,
        gui=gui,
        crossing_time=crossing_time,
        disable_right_of_way=not is_lights,
        seed=seed,
    )
    with SumoEnv(env_config) as env:
        if is_lights:
            result = run_baseline(env, seed=seed, arrival_rate=arrival_rate, run_id=run_id)
        else:
            result = run_controller(
                env,
                ControllerConfig(
                    method=method,
                    switch_time=switch_time,
                    seed=seed,
                    arrival_rate=arrival_rate,
                    run_id=run_id,
                ),
            )

    save_run_logs(result, LOGS_DIR)
    return result
