"""Dataset of solved instances: records, table, JSONL save and load (specs/dataset.md)."""

import dataclasses
from pathlib import Path
from typing import Any

import pandas as pd

from aim.brute_force import brute_force
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import evaluate
from aim.ga import GAConfig, run_ga
from aim.generator import generate_batch
from aim.model import Vehicle

_OPTIMAL_TOL: float = 1e-9
"""Largest fitness gap for which the GA's best is counted as optimal."""

_DOUBLE_PRECISION: int = 15
"""Decimal places written for floats in JSONL files (pandas maximum)."""

COLUMNS: tuple[str, ...] = (
    "id",
    "seed",
    "n_cars",
    "arrival_rate",
    "crossing_time",
    "two_way",
    "movement_weights",
    "switch_time",
    "objective",
    "vehicles",
    "fcfs_code",
    "fcfs_fitness",
    "best_code",
    "best_fitness",
    "gain_pct",
    "optimal_code",
    "optimal_fitness",
    "ga_is_optimal",
    "top_codes",
    "history",
    "generations_run",
    "stop_reason",
    "runtime_s",
    "ga_config",
)
"""Columns of a record and of the dataset table, in the order of the spec table."""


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
    brute_force_max: int | None = None,
    two_way: bool = False,
    straight: float = 1.0,
    left: float = 1.0,
    right: float = 1.0,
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
        brute_force_max: Largest number of cars solved by brute force; ``None``
            means 14 on one-way roads and 10 on two-way roads, where there are
            many more possible orders.
        two_way: Generator parameter, stored as is.
        straight: Generator parameter, stored as is in ``movement_weights``.
        left: Same as ``straight``.
        right: Same as ``straight``.

    Returns:
        A plain dict with the columns of the spec table, in order.

    Raises:
        ValueError: If a given ``brute_force_max`` lets through an instance with
            too many codes for ``brute_force``.
    """
    config = dataclasses.replace(GAConfig() if ga_config is None else ga_config, seed=seed)
    if brute_force_max is None:
        brute_force_max = 10 if two_way else 14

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
        "two_way": two_way,
        "movement_weights": {"straight": straight, "left": left, "right": right},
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


def build_dataset(
    n_instances: int,
    n_cars_range: tuple[int, int] = (4, 16),
    first_seed: int = 0,
    arrival_rate: float = 0.2,
    crossing_time: float = 2.0,
    ga_config: GAConfig | None = None,
    brute_force_max: int | None = None,
    two_way: bool = False,
    straight: float = 1.0,
    left: float = 1.0,
    right: float = 1.0,
) -> pd.DataFrame:
    """Generate and solve ``n_instances`` random instances, one table row each.

    Instance ``i`` uses ``seed = first_seed + i`` and
    ``n_cars = low + i % (high - low + 1)``, so the sizes cycle through
    ``low, ..., high`` and every size gets the same number of instances.

    Args:
        n_instances: Number of instances (rows), ``>= 0``.
        n_cars_range: ``(low, high)`` car counts, with ``0 <= low <= high``.
        first_seed: Seed of the first instance.
        arrival_rate: Generator parameter, passed to ``generate_batch``.
        crossing_time: Generator parameter, passed to ``generate_batch``.
        ga_config: GA configuration given to ``make_record``.
        brute_force_max: Largest number of cars solved by brute force, given to
            ``make_record`` (``None``: 14 on one-way roads, 10 on two-way roads).
        two_way: Generator parameter, passed to ``generate_batch``.
        straight: Generator parameter, passed to ``generate_batch``.
        left: Generator parameter, passed to ``generate_batch``.
        right: Generator parameter, passed to ``generate_batch``.

    Returns:
        A DataFrame with one row per instance and the columns ``COLUMNS``,
        in order (no row but the same columns when ``n_instances`` is 0).

    Raises:
        ValueError: If ``n_instances`` or ``n_cars_range`` is invalid, or if
            ``generate_batch`` or ``make_record`` raises it.
    """
    if n_instances < 0:
        raise ValueError(f"n_instances must be >= 0, got {n_instances!r}")
    low, high = n_cars_range
    if not 0 <= low <= high:
        raise ValueError(f"n_cars_range must satisfy 0 <= low <= high, got {n_cars_range!r}")

    n_sizes = high - low + 1
    rows: list[dict[str, Any]] = []
    for i in range(n_instances):
        seed = first_seed + i
        n_cars = low + i % n_sizes
        vehicles = generate_batch(
            n_cars, seed, arrival_rate, crossing_time, two_way, straight, left, right
        )
        rows.append(
            make_record(
                vehicles,
                seed,
                arrival_rate,
                crossing_time,
                ga_config,
                brute_force_max,
                two_way,
                straight,
                left,
                right,
            )
        )
    return pd.DataFrame(rows, columns=list(COLUMNS))


def save_dataset(df: pd.DataFrame, path: str | Path) -> None:
    """Write ``df`` as a JSONL file (one row per line), keeping 15 decimals.

    The parent folder is created if needed.

    Args:
        df: The table to save, e.g. from ``build_dataset``.
        path: Destination file, usually ``data/<name>.jsonl``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(path, orient="records", lines=True, double_precision=_DOUBLE_PRECISION)


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read a JSONL file written by ``save_dataset`` back into a DataFrame.

    Column types are kept as written (``dtype=False``) and floats are parsed
    precisely. A ``None`` saved in a column comes back as a missing value.

    Args:
        path: The JSONL file to read.

    Returns:
        The table, with the saved columns and rows.
    """
    return pd.read_json(Path(path), lines=True, dtype=False, precise_float=True)
