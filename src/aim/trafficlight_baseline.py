"""Traffic-light baseline: SUMO's own fixed-time light runs junction ``J``.

See ``specs/baseline_lights.md``. The scenario is the stage-1 one built with
``NetworkConfig(junction_type="traffic_light")``, so ``netconvert`` gives ``J`` SUMO's
default fixed-time program, and cars obey it with SUMO's normal driving rules
(``SumoEnvConfig(disable_right_of_way=False)``). ``run_baseline`` only steps the simulation
and returns the same raw logs as ``run_controller``: it never holds, releases or plans a
car. It never imports ``traci`` either: it only uses ``SumoEnv``'s public methods, so a
fake environment can stand in for SUMO in tests. ``run_baselines`` does the same with one
light per intersection (stage 3).
"""

import numbers

from aim.controller import MAX_STEPS, RunResult, VehicleLogRow
from aim.sumo_env import SumoEnv

__all__ = ["run_baseline", "run_baselines"]

_METHOD: str = "traffic_lights"
"""``RunResult.method`` of every traffic-light baseline run."""


def run_baseline(
    env: SumoEnv,
    seed: int = 0,
    arrival_rate: float | None = None,
    run_id: str | None = None,
    max_steps: int = MAX_STEPS,
) -> RunResult:
    """Step an already-started ``SumoEnv`` under SUMO's fixed-time light until it is done.

    Steps while ``not env.is_done()`` and fewer than ``max_steps`` steps have run, without
    ever holding, releasing or planning a car. Does not start or close ``env``.

    Args:
        env: Running ``SumoEnv`` (or compatible test double) of the traffic-light scenario,
            built with ``disable_right_of_way=False`` so that cars obey the light.
        seed: Scenario seed, stored in the result and used in the default ``run_id``.
        arrival_rate: Demand metadata (veh/s/lane) copied into the result.
        run_id: Identifier written into every log; ``None`` (or ``""``) gives
            ``f"traffic_lights-s{seed}"``.
        max_steps: Hard limit on simulation steps; an ``int >= 1``.

    Returns:
        A ``RunResult`` with ``method == "traffic_lights"``, one ``vehicle_log`` row per
        recorded car sorted by ``(arrival_time, id)`` with ``planned_entry_time=None``,
        ``objective``, ``switch_time`` and ``ga_config`` set to ``None`` and an empty
        ``decision_log``.

    Raises:
        ValueError: If ``max_steps`` is not an ``int >= 1`` (the message names it).
        SumoError: If ``env`` is not running or a SUMO/TraCI error occurs.
    """
    run_ids = [run_id or f"{_METHOD}-s{seed}"]
    return run_baselines([env], run_ids, seed, arrival_rate, max_steps)[0]


def run_baselines(
    envs: list[SumoEnv],
    run_ids: list[str],
    seed: int = 0,
    arrival_rate: float | None = None,
    max_steps: int = MAX_STEPS,
) -> list[RunResult]:
    """Step every environment in turn under its own light until the simulation is done.

    Args:
        envs: Running environments, one per intersection (see ``run_baseline``). The one that
            moves the simulation must be first.
        run_ids: Identifier written into the logs of each environment, in the same order.
        seed: Scenario seed, stored in every result.
        arrival_rate: Demand metadata copied into every result.
        max_steps: Hard limit on simulation steps; an ``int >= 1``.

    Returns:
        One ``RunResult`` per environment, in the order of ``envs`` (see ``run_baseline``).

    Raises:
        ValueError: If ``max_steps`` is not an ``int >= 1`` (the message names it).
        SumoError: If an environment is not running or a SUMO/TraCI error occurs.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, numbers.Integral) or max_steps < 1:
        raise ValueError(f"max_steps must be an int >= 1, got {max_steps!r}")

    steps_run = 0
    duration_s = 0.0
    while not envs[0].is_done() and steps_run < max_steps:
        for env in envs:
            step_info = env.step()
        steps_run += 1
        duration_s = step_info.time  # the same for every environment: one simulation

    results: list[RunResult] = []
    for env, run_id in zip(envs, run_ids, strict=True):
        records = sorted(env.vehicle_records(), key=lambda r: (r.arrival_time, r.id))
        vehicle_log = [
            VehicleLogRow(
                run_id=run_id,
                id=rec.id,
                lane=rec.lane,
                movement=rec.movement,
                arrival_time=rec.arrival_time,
                crossing_time=rec.crossing_time,
                planned_entry_time=None,
                entry_time=rec.entry_time,
                exit_time=rec.exit_time,
            )
            for rec in records
        ]

        # A light has no objective and no switch time: RunResult types them str and float, but
        # save_run_logs writes None as "" (CSV) and null (JSON) (specs/baseline_lights.md).
        result = RunResult(
            run_id=run_id,
            method=_METHOD,
            seed=seed,
            arrival_rate=arrival_rate,
            n_vehicles=len(vehicle_log),
            duration_s=duration_s,
            steps_run=steps_run,
            collisions=env.total_collisions,
            teleports=env.total_teleports,
            objective=None,  # type: ignore[arg-type]
            switch_time=None,  # type: ignore[arg-type]
            crossing_time=vehicle_log[0].crossing_time if vehicle_log else None,
            ga_config=None,
            vehicle_log=vehicle_log,
            queue_log=list(env.queue_records()),
            decision_log=[],
        )
        results.append(result)
    return results
