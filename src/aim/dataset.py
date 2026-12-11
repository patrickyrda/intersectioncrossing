"""Dataset records: one solved instance as one table row (specs/dataset.md#records)."""

import dataclasses
from typing import Any

from aim.brute_force import brute_force
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import evaluate
from aim.ga import GAConfig, run_ga
from aim.model import Vehicle

_OPTIMAL_TOL: float = 1e-9
"""Largest fitness gap for which the GA's best is counted as optimal."""


def _gain_pct(fcfs_fitness: float, best_fitness: float) -> float:
    """Return the gain of ``best_fitness`` over ``fcfs_fitness`` in percent.

    Returns ``0.0`` when ``fcfs_fitness`` is 0.
    """
    if fcfs_fitness == 0:
        return 0.0
    return 100.0 * (fcfs_fitness - best_fitness) / fcfs_fitness


def make_record(
    vehicles: list[Vehicle],
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    ga_config: GAConfig | None = None,
    brute_force_max: int = 14,
) -> dict[str, Any]:
    """Solve one instance with FCFS, the GA and brute force, and return one row.

    The GA runs with ``ga_config`` (or ``GAConfig()``) whose ``seed`` is
    replaced by ``seed``. Brute force runs only when there are at most
    ``brute_force_max`` cars; otherwise the ``optimal_*`` and ``ga_is_optimal``
    columns are ``None``. The objective and switch time of that config are
    used everywhere.

    Args:
        vehicles: Cars of the instance; not modified.
        seed: Instance seed, also used as the GA seed.
        arrival_rate: Generator parameter, stored as is.
        crossing_time: Generator parameter, stored as is.
        ga_config: GA configuration; ``None`` uses ``GAConfig()``.
        brute_force_max: Largest number of cars solved by brute force.

    Returns:
        A plain dict with the columns of the spec table, in order.
    """
    config = dataclasses.replace(GAConfig() if ga_config is None else ga_config, seed=seed)

    fcfs_code = fcfs(vehicles)
    fcfs_fitness = evaluate(fcfs_code, vehicles, config.objective, config.switch_time)

    ga_result = run_ga(vehicles, config)

    optimal_code: str | None = None
    optimal_fitness: float | None = None
    ga_is_optimal: bool | None = None
    if len(vehicles) <= brute_force_max:
        exact = brute_force(vehicles, config.objective, config.switch_time)
        optimal_code = exact.best_code
        optimal_fitness = exact.best_fitness
        ga_is_optimal = abs(ga_result.best_fitness - optimal_fitness) <= _OPTIMAL_TOL

    return {
        "id": f"n{len(vehicles)}-s{seed}",
        "seed": seed,
        "n_cars": len(vehicles),
        "arrival_rate": float(arrival_rate),
        "crossing_time": float(crossing_time),
        "switch_time": config.switch_time,
        "objective": config.objective,
        "vehicles": [dataclasses.asdict(v) for v in decode(fcfs_code, vehicles)],
        "fcfs_code": fcfs_code,
        "fcfs_fitness": fcfs_fitness,
        "best_code": ga_result.best_code,
        "best_fitness": ga_result.best_fitness,
        "gain_pct": _gain_pct(fcfs_fitness, ga_result.best_fitness),
        "optimal_code": optimal_code,
        "optimal_fitness": optimal_fitness,
        "ga_is_optimal": ga_is_optimal,
        "top_codes": [[code, fitness] for code, fitness in ga_result.top_codes],
        "history": list(ga_result.history),
        "generations_run": ga_result.generations_run,
        "stop_reason": ga_result.stop_reason,
        "runtime_s": ga_result.runtime_s,
        "ga_config": dataclasses.asdict(config),
    }
