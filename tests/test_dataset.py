"""Tests for aim.dataset (specs/dataset.md#records)."""

import pytest

from aim.dataset import make_record
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, evaluate
from aim.ga import GAConfig
from aim.generator import generate_batch
from aim.model import Vehicle

COLUMNS: list[str] = [
    "id",
    "seed",
    "n_cars",
    "arrival_rate",
    "crossing_time",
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
]
"""Columns of the spec table, in order."""

VEHICLE_KEYS: list[str] = ["id", "lane", "movement", "arrival_time", "crossing_time"]
"""Keys of each entry of the ``vehicles`` column."""


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car with the given arrival time in the lane named by its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


def example_cars() -> list[Vehicle]:
    """Return the ticket's instance: L1 at 0, L2 at 1, U1 at 0.5, all crossing in 2 s."""
    return [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]


def test_make_record_ticket_example() -> None:
    """The ticket's 3-car example gives the hand-computed FCFS, GA and optimal values."""
    # Switch time 1 s. FCFS "LUL": L1 0-2, U1 3-5, L2 6-8 -> 8.
    # "LLU": L1 0-2, L2 2-4, U1 5-7 -> 7 (best; "ULL" gives 7.5).
    # gain = 100 * (8 - 7) / 8 = 12.5.
    row = make_record(example_cars(), seed=7, arrival_rate=0.2, crossing_time=2.0)
    assert row["id"] == "n3-s7"
    assert row["fcfs_code"] == "LUL"
    assert row["fcfs_fitness"] == pytest.approx(8.0)
    assert row["best_code"] == "LLU"
    assert row["best_fitness"] == pytest.approx(7.0)
    assert row["optimal_code"] == "LLU"
    assert row["optimal_fitness"] == pytest.approx(7.0)
    assert row["ga_is_optimal"] is True
    assert row["gain_pct"] == pytest.approx(12.5)


def test_make_record_columns_in_order_and_vehicles_rebuild_in_fcfs_order() -> None:
    """The row has exactly the spec columns in order; vehicles are dicts in FCFS order."""
    vehicles = example_cars()
    row = make_record(vehicles, seed=7, arrival_rate=0.2, crossing_time=2.0)
    assert list(row) == COLUMNS
    assert all(list(v) == VEHICLE_KEYS for v in row["vehicles"])
    rebuilt = [Vehicle(**v) for v in row["vehicles"]]
    assert rebuilt == [car("L1", 0.0), car("U1", 0.5), car("L2", 1.0)]
    assert rebuilt == decode(fcfs(vehicles), vehicles)
    assert vehicles == example_cars()  # input not modified


@pytest.mark.parametrize(
    ("brute_force_max", "solved"),
    [(2, False), (3, True), (14, True)],
)
def test_make_record_optimal_columns_none_above_brute_force_max(
    brute_force_max: int, solved: bool
) -> None:
    """optimal_* and ga_is_optimal are None exactly when n_cars > brute_force_max."""
    row = make_record(
        example_cars(), seed=7, arrival_rate=0.2, crossing_time=2.0, brute_force_max=brute_force_max
    )
    optional = [row["optimal_code"], row["optimal_fitness"], row["ga_is_optimal"]]
    if solved:
        assert all(value is not None for value in optional)
    else:
        assert all(value is None for value in optional)


def test_make_record_config_seed_replaced_and_objective_used() -> None:
    """ga_config["seed"] is the row seed; the config's objective is used for every fitness."""
    # Average waiting time, switch 1 s. FCFS "LUL": waits 0, 2.5, 5 -> 2.5.
    # "LLU": waits 0, 1, 4.5 -> 5.5 / 3 (best; "ULL" gives 8 / 3).
    given = GAConfig(seed=99, pop_size=10, objective="average_waiting_time")
    row = make_record(example_cars(), seed=7, arrival_rate=0.2, crossing_time=2.0, ga_config=given)
    assert row["seed"] == 7
    assert row["ga_config"]["seed"] == 7
    assert row["ga_config"]["pop_size"] == 10
    assert row["ga_config"]["objective"] == "average_waiting_time"
    assert row["objective"] == "average_waiting_time"
    assert row["fcfs_fitness"] == pytest.approx(2.5)
    assert row["best_fitness"] == pytest.approx(5.5 / 3)
    assert row["optimal_fitness"] == pytest.approx(5.5 / 3)
    assert given.seed == 99  # the given config is not modified


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("seed", range(15))
def test_make_record_properties_on_random_batches(seed: int, objective: str) -> None:
    """On random batches: best <= FCFS, gain >= 0 and optimal <= best within 1e-9."""
    vehicles = generate_batch(2 + seed % 9, seed)
    row = make_record(vehicles, seed, 0.2, 2.0, GAConfig(objective=objective))
    assert row["best_fitness"] <= row["fcfs_fitness"]
    assert row["gain_pct"] >= 0
    assert row["optimal_fitness"] is not None
    assert row["optimal_fitness"] <= row["best_fitness"] + 1e-9
    assert row["ga_is_optimal"] == (abs(row["best_fitness"] - row["optimal_fitness"]) <= 1e-9)
    assert row["fcfs_fitness"] == pytest.approx(
        evaluate(row["fcfs_code"], vehicles, objective, row["switch_time"])
    )
    assert row["best_fitness"] == pytest.approx(
        evaluate(row["best_code"], vehicles, objective, row["switch_time"])
    )


@pytest.mark.parametrize(
    ("vehicles", "objective"),
    [([], "clearing_time"), ([car("U1", 3.0)], "average_waiting_time")],
)
def test_make_record_zero_fcfs_fitness_gives_zero_gain(
    vehicles: list[Vehicle], objective: str
) -> None:
    """With an FCFS fitness of 0 (no car, or one car that never waits), gain_pct is 0.0."""
    row = make_record(vehicles, 3, 0.2, 2.0, GAConfig(objective=objective))
    assert row["id"] == f"n{len(vehicles)}-s3"
    assert row["fcfs_fitness"] == 0.0
    assert row["gain_pct"] == 0.0
    assert row["ga_is_optimal"] is True


def test_make_record_column_types() -> None:
    """Every column has the type given in the spec table (plain Python values only)."""
    row = make_record(example_cars(), seed=7, arrival_rate=0.2, crossing_time=2.0)
    expected = {
        "id": str,
        "seed": int,
        "n_cars": int,
        "arrival_rate": float,
        "crossing_time": float,
        "switch_time": float,
        "objective": str,
        "vehicles": list,
        "fcfs_code": str,
        "fcfs_fitness": float,
        "best_code": str,
        "best_fitness": float,
        "gain_pct": float,
        "optimal_code": str,
        "optimal_fitness": float,
        "ga_is_optimal": bool,
        "top_codes": list,
        "history": list,
        "generations_run": int,
        "stop_reason": str,
        "runtime_s": float,
        "ga_config": dict,
    }
    for column, kind in expected.items():
        assert isinstance(row[column], kind), column
    assert all(isinstance(entry, list) and len(entry) == 2 for entry in row["top_codes"])
    assert row["top_codes"][0] == [row["best_code"], row["best_fitness"]]
    assert all(isinstance(value, float) for value in row["history"])


def test_make_record_is_reproducible() -> None:
    """The same arguments give the same row, except the measured runtime."""
    vehicles = generate_batch(8, seed=5)
    first = make_record(vehicles, 5, 0.2, 2.0)
    second = make_record(vehicles, 5, 0.2, 2.0)
    first.pop("runtime_s")
    second.pop("runtime_s")
    assert first == second
