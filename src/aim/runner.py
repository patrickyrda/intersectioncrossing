"""One SUMO run for any method, on one-way or two-way roads, with its raw logs saved.

See ``specs/run.md#run_one``. ``run_one`` is the single way to launch our methods
(``"fcfs"``, ``"ga"``, ``"hybrid"``, ``"seq2seq"``) and the traffic-light baseline. It
never reads a calibration file: the caller passes ``crossing_time`` and ``switch_time``.
Importing this module never imports ``torch``: only a ``"seq2seq"`` run does.
``run_two_intersections`` does the same for two adjacent intersections (stage 3).
"""

from dataclasses import replace
from pathlib import Path

from aim.controller import (
    ControllerConfig,
    RunResult,
    run_controller,
    run_controllers,
    save_run_logs,
)
from aim.generator import generate_batch
from aim.sumo_env import SumoEnv, SumoEnvConfig
from aim.sumo_network import NetworkConfig, build_network, write_routes, write_sumocfg
from aim.trafficlight_baseline import run_baseline, run_baselines
from aim.two_intersection_network import (
    CONNECTING_LENGTH,
    build_two_intersection_network,
    generate_trips,
    write_trips,
)

__all__ = [
    "CONTROLLER_METHODS",
    "LOGS_DIR",
    "RUN_METHODS",
    "SCENARIO_ROOT",
    "make_run_id",
    "run_one",
    "run_two_intersections",
]

CONTROLLER_METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid", "seq2seq")
"""Methods run by the V2I controller (``run_controller``)."""

RUN_METHODS: tuple[str, ...] = (*CONTROLLER_METHODS, "traffic_lights")
"""All methods accepted by ``run_one``."""

SCENARIO_ROOT: Path = Path("sumo") / "runs"
"""Directory under which each run's SUMO scenario is written (``<root>/<run_id>/``)."""

LOGS_DIR: str = "sumo_output"
"""Base directory of the raw run logs (``<dir>/<run_id>/``)."""


def make_run_id(
    method: str,
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    switch_time: float,
    n_cars: int,
    two_way: bool,
    model_id: str | None = None,
) -> str:
    """Return the run identifier, e.g. ``"ga-r0.2-n60-ct1.75-st0.65-s3"``.

    It contains every input of ``run_one`` except ``gui`` and ``record_snapshots``, so two
    different runs never overwrite each other. On two-way roads it starts with
    ``"two_way-"``. With ``"seq2seq"``, ``model_id`` follows the method:
    ``"seq2seq-v1-r0.2-n60-ct1.75-st0.65-s3"``. ``:g`` writes the times without rounding
    noise (``0.6499999999999999`` gives ``0.65``).
    """
    prefix = "two_way-" if two_way else ""
    name = f"seq2seq-{model_id}" if method == "seq2seq" else method
    times = f"ct{crossing_time:g}-st{switch_time:g}"
    return f"{prefix}{name}-r{arrival_rate}-n{n_cars}-{times}-s{seed}"


def run_one(
    method: str,
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    switch_time: float,
    n_cars: int = 60,
    gui: bool = False,
    two_way: bool = False,
    record_snapshots: bool = False,
    model_path: str | Path | None = None,
) -> RunResult:
    """Build the scenario, run one method in SUMO and save its raw logs.

    Args:
        method: ``"fcfs"``, ``"ga"``, ``"hybrid"``, ``"seq2seq"`` or ``"traffic_lights"``.
        seed: Seed of the car batch, of SUMO and of the controller.
        arrival_rate: Mean arrival rate in cars/s per lane.
        crossing_time: Crossing time (s) given to ``SumoEnv``.
        switch_time: Switching time (s) between conflicting movements (our methods only).
        n_cars: Number of cars of the batch.
        gui: Open ``sumo-gui`` instead of ``sumo``.
        two_way: ``True`` for two-way roads (4 lanes, turns), ``False`` for one-way roads.
            Set here only, so the network, the cars and ``SumoEnv`` always agree.
        record_snapshots: Record per-replan snapshots into ``snapshots.jsonl`` (controller
            methods only; never alters ``run_id`` or simulation behavior).
        model_path: Seq2Seq checkpoint folder, or its ``weights.pt`` file. Required with
            ``"seq2seq"``, ``None`` with every other method.

    Returns:
        The ``RunResult`` of the run (collisions and teleports are reported, not raised).

    Raises:
        ValueError: If ``method`` is not one of ``RUN_METHODS``, ``record_snapshots`` is
            not a ``bool``, ``record_snapshots=True`` with ``method="traffic_lights"``, or
            ``model_path`` is missing with ``"seq2seq"`` or given with another method
            (all checked before anything is built or started).
        FileNotFoundError: If ``model_path`` holds no complete checkpoint (also before
            anything is built).
    """
    if method not in RUN_METHODS:
        raise ValueError(f"method must be one of {RUN_METHODS}, got {method!r}")
    if not isinstance(record_snapshots, bool):
        raise ValueError(f"record_snapshots must be a bool, got {record_snapshots!r}")
    if record_snapshots and method == "traffic_lights":
        raise ValueError("record_snapshots cannot be True when method is 'traffic_lights'")
    if (method == "seq2seq") != (model_path is not None):
        raise ValueError(
            "model_path is required when method is 'seq2seq' and must be None otherwise, "
            f"got {model_path!r} with method {method!r}"
        )

    predictor = model_id = None
    if method == "seq2seq":
        # Imported here so that importing this module never imports torch.
        from aim.seq2seq import load_seq2seq_predictor

        predictor = load_seq2seq_predictor(model_path)
        model_id = predictor.model_id

    is_lights = method == "traffic_lights"
    run_id = make_run_id(
        method, seed, arrival_rate, crossing_time, switch_time, n_cars, two_way, model_id
    )
    scenario_dir = SCENARIO_ROOT / run_id

    junction_type = "traffic_light" if is_lights else "priority"
    net_path = build_network(
        scenario_dir, NetworkConfig(junction_type=junction_type, two_way=two_way)
    )
    rou_path = write_routes(
        generate_batch(n_cars, seed, arrival_rate, two_way=two_way),
        scenario_dir / "crossing.rou.xml",
        two_way=two_way,
    )
    cfg_path = write_sumocfg(net_path, rou_path, scenario_dir / "crossing.sumocfg")

    env_config = SumoEnvConfig(
        sumocfg=cfg_path,
        gui=gui,
        crossing_time=crossing_time,
        disable_right_of_way=not is_lights,
        seed=seed,
        two_way=two_way,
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
                    record_snapshots=record_snapshots,
                    two_way=two_way,
                    seq2seq_predictor=predictor,
                    seq2seq_model_id=model_id,
                ),
            )

    save_run_logs(result, LOGS_DIR)
    return result


def run_two_intersections(
    method: str,
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    switch_time: float,
    n_cars: int = 60,
    gui: bool = False,
    connecting_length: float = CONNECTING_LENGTH,
    hold_when_full: bool = False,
) -> list[RunResult]:
    """Run one method on two adjacent intersections, A and B, and save the logs of each.

    Args:
        method: ``"fcfs"``, ``"ga"``, ``"hybrid"`` or ``"traffic_lights"``.
        seed: Seed of the cars, of SUMO and of both controllers.
        arrival_rate: Mean arrival rate in cars/s per entry road.
        crossing_time: Crossing time (s) given to both ``SumoEnv``.
        switch_time: Switching time (s) between conflicting movements (our methods only).
        n_cars: Number of cars that enter the network.
        gui: Open ``sumo-gui`` instead of ``sumo``.
        connecting_length: Distance (m) between the centres of the two intersections.
        hold_when_full: Hold the cars that have no room on the connecting road (our methods
            only).

    Returns:
        The results of A and of B, with the run identifiers ``<run_id>-A`` and ``<run_id>-B``.

    Raises:
        ValueError: If ``method`` is not one of the four above (``"seq2seq"`` is not
            supported here), or ``hold_when_full=True`` with ``method="traffic_lights"``
            (both checked before anything is built or started).
    """
    methods = ("fcfs", "ga", "hybrid", "traffic_lights")
    if method not in methods:
        raise ValueError(f"method must be one of {methods}, got {method!r}")
    if hold_when_full and method == "traffic_lights":
        raise ValueError("hold_when_full cannot be True when method is 'traffic_lights'")

    is_lights = method == "traffic_lights"
    hold = "hold-" if hold_when_full else ""
    usual_id = make_run_id(
        method, seed, arrival_rate, crossing_time, switch_time, n_cars, two_way=False
    )
    run_id = f"two_intersections-c{connecting_length:g}-{hold}{usual_id}"
    scenario_dir = SCENARIO_ROOT / run_id

    junction_type = "traffic_light" if is_lights else "priority"
    net_path = build_two_intersection_network(
        scenario_dir,
        NetworkConfig(junction_type=junction_type, two_way=True),
        connecting_length=connecting_length,
    )
    rou_path = write_trips(
        generate_trips(n_cars, seed, arrival_rate), scenario_dir / "crossing.rou.xml"
    )
    cfg_path = write_sumocfg(net_path, rou_path, scenario_dir / "crossing.sumocfg")

    env_config = SumoEnvConfig(
        sumocfg=cfg_path,
        gui=gui,
        crossing_time=crossing_time,
        disable_right_of_way=not is_lights,
        seed=seed,
        two_way=True,
    )
    run_ids = [f"{run_id}-A", f"{run_id}-B"]
    with SumoEnv(env_config, "A_") as env_a, SumoEnv(env_config, "B_", main=env_a) as env_b:
        if is_lights:
            results = run_baselines([env_a, env_b], run_ids, seed, arrival_rate)
        else:
            config_a, config_b = [
                ControllerConfig(
                    method=method,
                    switch_time=switch_time,
                    seed=seed,
                    arrival_rate=arrival_rate,
                    run_id=name,
                    two_way=True,
                    hold_when_full=hold_when_full,
                )
                for name in run_ids
            ]
            results = run_controllers([(env_a, config_a), (env_b, config_b)])

    # Only this function knows the length: the controllers and the lights do not use it.
    results = [replace(result, connecting_length=connecting_length) for result in results]
    for result in results:
        save_run_logs(result, LOGS_DIR)
    return results
