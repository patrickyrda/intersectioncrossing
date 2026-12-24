"""Tests for aim.dataset (specs/dataset.md#records and #the-table)."""

import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aim.dataset import build_dataset, load_dataset, make_record, save_dataset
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


def test_make_record_stores_the_one_way_defaults() -> None:
    """Without the new parameters, a row stores two_way False and three weights of 1.0."""
    row = make_record(example_cars(), seed=7, arrival_rate=0.2, crossing_time=2.0)
    assert row["two_way"] is False
    assert row["movement_weights"] == {"straight": 1.0, "left": 1.0, "right": 1.0}


SMALL = GAConfig(pop_size=6, generations=5, patience=None)
"""A small GA config so the table tests stay fast."""


def records_without_runtime(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return the table rows as plain dicts, without the measured ``runtime_s``."""
    return df.drop(columns="runtime_s").to_dict(orient="records")


def assert_same_value(got: Any, want: Any) -> None:
    """Assert two nested values are equal: same types and keys, floats within 1e-9."""
    stack = [(got, want)]
    while stack:
        got, want = stack.pop()
        if isinstance(want, float):
            assert isinstance(got, float)
            assert got == pytest.approx(want, abs=1e-9)
        elif isinstance(want, list):
            assert isinstance(got, list)
            assert len(got) == len(want)
            stack.extend(zip(got, want, strict=True))
        elif isinstance(want, dict):
            assert isinstance(got, dict)
            assert list(got) == list(want)
            stack.extend((got[key], want[key]) for key in want)
        else:
            assert type(got) is type(want)
            assert got == want


def test_build_dataset_seeds_sizes_column_order_and_id() -> None:
    """Six instances from seed 10 with sizes 4..6: seeds 10..15, sizes cycle, spec columns."""
    df = build_dataset(6, n_cars_range=(4, 6), first_seed=10, ga_config=SMALL)
    assert len(df) == 6
    assert list(df["seed"]) == [10, 11, 12, 13, 14, 15]
    assert list(df["n_cars"]) == [4, 5, 6, 4, 5, 6]
    assert list(df.columns) == COLUMNS
    assert df["id"].iloc[0] == "n4-s10"
    assert list(df["id"]) == [f"n{n}-s{s}" for n, s in zip(df["n_cars"], df["seed"], strict=True)]
    assert all(row["ga_config"]["seed"] == row["seed"] for row in df.to_dict(orient="records"))


def test_build_dataset_is_reproducible_and_zero_instances_is_empty() -> None:
    """Same arguments give equal tables (bar runtime_s); 0 instances give no row, same columns."""
    first = build_dataset(4, n_cars_range=(3, 5), first_seed=2, ga_config=SMALL)
    second = build_dataset(4, n_cars_range=(3, 5), first_seed=2, ga_config=SMALL)
    assert records_without_runtime(first) == records_without_runtime(second)

    empty = build_dataset(0, ga_config=SMALL)
    assert len(empty) == 0
    assert list(empty.columns) == COLUMNS


@pytest.mark.parametrize(
    ("n_instances", "n_cars_range", "name"),
    [
        (-1, (4, 16), "n_instances"),
        (3, (-1, 4), "n_cars_range"),
        (3, (5, 4), "n_cars_range"),
        (0, (-1, 2), "n_cars_range"),  # checked even when no instance is built
    ],
)
def test_build_dataset_invalid_arguments_raise_value_error_naming_them(
    n_instances: int, n_cars_range: tuple[int, int], name: str
) -> None:
    """Negative n_instances, or n_cars_range with low < 0 or low > high, raise ValueError."""
    with pytest.raises(ValueError, match=name):
        build_dataset(n_instances, n_cars_range=n_cars_range, ga_config=SMALL)


@pytest.mark.parametrize("as_str", [False, True])
def test_save_dataset_creates_parent_folder_and_keeps_full_float_precision(
    tmp_path: Path, as_str: bool
) -> None:
    """save_dataset creates missing folders; 3.141592653589793 and 2.0 come back unchanged."""
    path = tmp_path / "data" / "nested" / "table.jsonl"
    df = pd.DataFrame({"name": ["pi", "two"], "value": [math.pi, 2.0], "whole": [2.0, 4.0]})

    save_dataset(df, str(path) if as_str else path)
    assert path.is_file()
    assert "3.141592653589793" in path.read_text(encoding="utf-8")
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2  # one line per row

    loaded = load_dataset(str(path) if as_str else path)
    assert list(loaded.columns) == ["name", "value", "whole"]
    assert loaded["value"].iloc[0] == 3.141592653589793
    assert loaded["whole"].dtype == float  # a column of 2.0 is not turned into ints
    assert loaded["whole"].tolist() == [2.0, 4.0]


def test_save_then_load_round_trip_keeps_columns_rows_and_values(tmp_path: Path) -> None:
    """A built table survives save/load: values unchanged (floats to 1e-9), None is missing."""
    # brute_force_max=4: the 4-car rows are solved, the 5-car rows have None columns.
    df = build_dataset(4, n_cars_range=(4, 5), first_seed=3, ga_config=SMALL, brute_force_max=4)
    path = tmp_path / "data" / "round_trip.jsonl"
    save_dataset(df, path)
    loaded = load_dataset(path)

    assert list(loaded.columns) == list(df.columns)
    assert len(loaded) == len(df)
    missing = 0
    for got_row, want_row in zip(
        loaded.to_dict(orient="records"), df.to_dict(orient="records"), strict=True
    ):
        for column in COLUMNS:
            got, want = got_row[column], want_row[column]
            if want is None or (isinstance(want, float) and math.isnan(want)):
                assert pd.isna(got), column
                missing += 1
            else:
                assert_same_value(got, want)
    assert missing == 2 * 3  # optimal_code, optimal_fitness, ga_is_optimal of two rows


@pytest.mark.parametrize("n_cars_range", [(3, 3), (0, 2)])
def test_build_dataset_rows_are_make_record_of_generate_batch(
    n_cars_range: tuple[int, int],
) -> None:
    """Each row equals make_record on generate_batch with the given parameters passed through."""
    df = build_dataset(
        3,
        n_cars_range=n_cars_range,
        first_seed=7,
        arrival_rate=0.3,
        crossing_time=1.5,
        ga_config=SMALL,
        brute_force_max=2,
    )
    low, high = n_cars_range
    for i, row in enumerate(records_without_runtime(df)):
        seed = 7 + i
        n_cars = low + i % (high - low + 1)
        vehicles = generate_batch(n_cars, seed, 0.3, 1.5)
        expected = make_record(vehicles, seed, 0.3, 1.5, SMALL, brute_force_max=2)
        expected.pop("runtime_s")
        assert list(row) == list(expected)
        for column, want in expected.items():
            if want is None:
                assert pd.isna(row[column]), column
            else:
                assert row[column] == want, column


def test_build_dataset_two_way_rows_regenerate_their_cars_and_solve_up_to_10() -> None:
    """Two-way rows store the parameters that give their cars again; 10 cars solved, 11 not."""
    df = build_dataset(
        2,
        n_cars_range=(10, 11),
        ga_config=SMALL,
        two_way=True,
        straight=2.0,
        left=1.0,
        right=0.0,
    )
    rows = df.to_dict("records")
    for row in rows:
        assert row["two_way"] is True
        assert row["movement_weights"] == {"straight": 2.0, "left": 1.0, "right": 0.0}
        again = generate_batch(
            row["n_cars"],
            row["seed"],
            row["arrival_rate"],
            row["crossing_time"],
            row["two_way"],
            **row["movement_weights"],
        )
        assert [Vehicle(**v) for v in row["vehicles"]] == again
    assert [row["n_cars"] for row in rows] == [10, 11]
    assert [pd.isna(row["optimal_code"]) for row in rows] == [False, True]
