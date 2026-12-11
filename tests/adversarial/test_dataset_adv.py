"""Adversarial tests for aim.dataset.make_record (specs/dataset.md#records)."""

import ast
import dataclasses
import json
import random
from pathlib import Path

import pytest

import aim.dataset
from aim.brute_force import brute_force
from aim.dataset import make_record
from aim.fitness import OBJECTIVES, evaluate
from aim.ga import GAConfig, run_ga
from aim.generator import generate_batch
from aim.model import LANES, Vehicle


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car in the lane named by the first letter of its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


def example_cars() -> list[Vehicle]:
    """The ticket's instance: L1 at 0, L2 at 1, U1 at 0.5, all crossing in 2 s."""
    return [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]


FAST = GAConfig(pop_size=10, generations=20, patience=None, seed=12345)
"""A small GA config so the tests stay fast."""


@pytest.mark.parametrize(
    ("switch_time", "objective", "fcfs_fitness", "best_code", "best_fitness", "gain"),
    [
        # Switch 3 s. LUL: L1 0-2, U1 5-7, L2 10-12 -> 12. LLU: 0-2, 2-4, U1 7-9 -> 9.
        # ULL: U1 0.5-2.5, L1 5.5-7.5, L2 7.5-9.5 -> 9.5. Gain 100 * 3 / 12 = 25.
        (3.0, "clearing_time", 12.0, "LLU", 9.0, 25.0),
        # Switch 0 s, waiting. LUL: waits 0, 1.5, 3 -> 1.5. LLU: waits 0, 1, 3.5 -> 1.5.
        # ULL: waits 0, 2.5, 3.5 -> 2. Tie LLU/LUL: "LLU" wins alphabetically. Gain 0.
        (0.0, "average_waiting_time", 1.5, "LLU", 1.5, 0.0),
    ],
)
def test_switch_time_of_config_used_everywhere(
    switch_time: float,
    objective: str,
    fcfs_fitness: float,
    best_code: str,
    best_fitness: float,
    gain: float,
) -> None:
    """Risk: FCFS, GA or brute force run with the default switch time (1 s).

    The author only ever uses the default switch time, so a forgotten
    ``switch_time`` argument (or ``config.switch_time or SWITCH_TIME``, which
    drops 0.0) would go unnoticed. Hand-computed values differ from those with
    1 s. Also checks that ``arrival_rate`` and ``crossing_time`` are stored as
    given (not taken from the cars), which no author test checks.
    """
    config = GAConfig(seed=99, switch_time=switch_time, objective=objective)
    row = make_record(example_cars(), 4, 0.35, 2.5, config)
    assert row["switch_time"] == switch_time
    assert row["ga_config"]["switch_time"] == switch_time
    assert row["objective"] == objective
    assert row["arrival_rate"] == 0.35
    assert row["crossing_time"] == 2.5
    assert row["fcfs_code"] == "LUL"
    assert row["fcfs_fitness"] == pytest.approx(fcfs_fitness)
    assert row["best_code"] == best_code
    assert row["best_fitness"] == pytest.approx(best_fitness)
    assert row["optimal_code"] == best_code
    assert row["optimal_fitness"] == pytest.approx(best_fitness)
    assert row["ga_is_optimal"] is True
    assert row["gain_pct"] == pytest.approx(gain)


def test_ga_columns_come_from_run_ga_with_the_row_seed() -> None:
    """Risk: the GA runs with the given config's seed, not the row seed.

    The author only checks ``row["ga_config"]["seed"]``, which a record could
    get right while still running the GA with the old seed. Here every GA
    column must equal ``run_ga`` with the seed replaced, on 12-car instances
    where the seed changes the run (checked at the end so the test can fail).
    """
    given = GAConfig(seed=999, pop_size=8, generations=15, patience=None, top_k=4)
    seed_matters = False
    for seed in range(5):
        vehicles = generate_batch(12, seed)
        row = make_record(vehicles, seed, 0.2, 2.0, given)
        config = dataclasses.replace(given, seed=seed)
        expected = run_ga(vehicles, config)
        assert row["ga_config"] == dataclasses.asdict(config)
        assert row["best_code"] == expected.best_code
        assert row["best_fitness"] == expected.best_fitness
        assert row["top_codes"] == [[code, fit] for code, fit in expected.top_codes]
        assert row["history"] == expected.history
        assert row["generations_run"] == expected.generations_run
        assert row["stop_reason"] == expected.stop_reason
        other = run_ga(vehicles, given)
        if (other.history, other.top_codes) != (expected.history, expected.top_codes):
            seed_matters = True
    assert seed_matters


@pytest.mark.parametrize("seed", range(20))
def test_row_is_a_self_contained_example(seed: int) -> None:
    """Risk: the stored cars, codes and fitnesses do not match each other.

    Stronger than the author's tests: the input list is shuffled, arrival
    times collide (cross-lane and same-lane ties), crossing times differ, the
    switch time is not the default, and a weak GA makes ``ga_is_optimal``
    sometimes ``False``. Everything is checked from the row alone (cars
    rebuilt with ``Vehicle(**v)``), as a Seq2Seq consumer would do.
    """
    rng = random.Random(seed)
    counters = dict.fromkeys(LANES, 0)
    vehicles = []
    for _ in range(rng.randint(1, 8)):
        lane = rng.choice(LANES)
        counters[lane] += 1
        arrival = rng.randint(0, 8) * 0.5
        vehicles.append(car(f"{lane}{counters[lane]}", arrival, rng.choice([0.5, 1.0, 2.0, 3.0])))
    rng.shuffle(vehicles)
    objective = OBJECTIVES[seed % 2]
    switch_time = (0.0, 0.5, 2.0)[seed % 3]
    config = dataclasses.replace(FAST, objective=objective, switch_time=switch_time)

    row = make_record(vehicles, seed, 0.2, 2.0, config)

    assert row["id"] == f"n{len(vehicles)}-s{seed}"
    assert row["n_cars"] == len(vehicles)
    rebuilt = [Vehicle(**v) for v in row["vehicles"]]
    assert rebuilt == sorted(vehicles, key=lambda v: (v.arrival_time, v.lane, v.id))
    assert "".join(v.lane for v in rebuilt) == row["fcfs_code"]
    assert row["fcfs_fitness"] == evaluate(row["fcfs_code"], rebuilt, objective, switch_time)
    assert row["best_fitness"] == evaluate(row["best_code"], rebuilt, objective, switch_time)
    exact = brute_force(vehicles, objective, switch_time)
    assert row["optimal_code"] == exact.best_code
    assert row["optimal_fitness"] == exact.best_fitness
    assert row["best_fitness"] <= row["fcfs_fitness"]
    assert row["optimal_fitness"] <= row["best_fitness"] + 1e-9
    assert row["ga_is_optimal"] is (abs(row["best_fitness"] - row["optimal_fitness"]) <= 1e-9)
    if row["fcfs_fitness"] == 0:
        assert row["gain_pct"] == 0.0
    else:
        gain = 100 * (row["fcfs_fitness"] - row["best_fitness"]) / row["fcfs_fitness"]
        assert row["gain_pct"] == pytest.approx(gain)
    assert row["gain_pct"] >= 0


@pytest.mark.parametrize(
    ("switch_time", "fitness"),
    [
        (1.0, {"LLU": 7.0, "LUL": 8.0, "ULL": 7.5}),
        (0.0, {"LLU": 6.0, "LUL": 6.0, "ULL": 6.5}),
    ],
)
def test_ga_is_optimal_compares_fitness_not_codes(switch_time: float, fitness: dict) -> None:
    """Risk: ``ga_is_optimal`` wrong when the GA misses the optimum, or compares codes.

    The author's rows always have an optimal GA. Here a 2-code population and
    no generation make the GA miss the optimum for some seeds (1 s switch:
    ``ga_is_optimal`` must be ``False``, gain hand-computed from the table),
    or find an optimal code that is not the brute-force code (0 s switch:
    ``"LUL"`` ties ``"LLU"`` at 6.0, so ``ga_is_optimal`` must be ``True``).
    """
    config = GAConfig(
        pop_size=2, generations=0, tournament_size=1, elite=0, switch_time=switch_time
    )
    best_codes = set()
    for seed in range(20):
        row = make_record(example_cars(), seed, 0.2, 2.0, config)
        best = fitness[row["best_code"]]
        assert row["best_fitness"] == pytest.approx(best)
        assert row["optimal_code"] == "LLU"
        assert row["optimal_fitness"] == pytest.approx(fitness["LLU"])
        assert row["ga_is_optimal"] is (best == fitness["LLU"])
        assert row["gain_pct"] == pytest.approx(100 * (fitness["LUL"] - best) / fitness["LUL"])
        best_codes.add(row["best_code"])
    assert len(best_codes) >= 2  # the GA does miss "LLU" for some seeds


def test_default_brute_force_max_is_14() -> None:
    """Risk: wrong default ``brute_force_max`` (author tests only pass it explicitly).

    14 cars must be solved by brute force with the default, 15 must not.
    """
    fourteen = generate_batch(14, seed=3)
    row = make_record(fourteen, 3, 0.2, 2.0, FAST)
    exact = brute_force(fourteen, FAST.objective, FAST.switch_time)
    assert row["optimal_code"] == exact.best_code
    assert row["optimal_fitness"] == exact.best_fitness
    assert row["ga_is_optimal"] is not None

    row = make_record(generate_batch(15, seed=3), 3, 0.2, 2.0, FAST)
    assert row["n_cars"] == 15
    assert row["optimal_code"] is None
    assert row["optimal_fitness"] is None
    assert row["ga_is_optimal"] is None


def test_one_lane_with_tied_arrivals() -> None:
    """Risk: one-lane instances (GA ``single_solution``) or same-lane ties break the row.

    The author covers 0 and 1 car only. Three cars of one lane all arrive at
    0: lane order is by id in string order (``L1``, ``L10``, ``L2``); they
    cross at 0-2, 2-4, 4-6, so the waits are 0, 2, 4 (average 2.0).
    """
    vehicles = [car("L2", 0.0), car("L10", 0.0), car("L1", 0.0)]
    config = GAConfig(objective="average_waiting_time")
    row = make_record(vehicles, 0, 0.2, 2.0, config)
    assert [v["id"] for v in row["vehicles"]] == ["L1", "L10", "L2"]
    assert row["fcfs_code"] == row["best_code"] == row["optimal_code"] == "LLL"
    assert row["fcfs_fitness"] == pytest.approx(2.0)
    assert row["best_fitness"] == pytest.approx(2.0)
    assert row["gain_pct"] == 0.0
    assert row["ga_is_optimal"] is True
    assert row["stop_reason"] == "single_solution"
    assert row["generations_run"] == 0
    assert row["top_codes"] == [["LLL", row["best_fitness"]]]
    assert row["history"] == [row["best_fitness"]]


@pytest.mark.parametrize("brute_force_max", [0, 14])
def test_row_is_plain_json_data(brute_force_max: int) -> None:
    """Risk: nested values are not plain Python (tuples, dataclasses, numpy types).

    The author checks only top-level types. The spec types (``list[list]``,
    ``list[dict]``, ``dict``, ``None``) mean the row survives a JSON round
    trip unchanged, with and without the brute-force columns.
    """
    row = make_record(generate_batch(6, seed=8), 8, 0.2, 2.0, FAST, brute_force_max)
    assert json.loads(json.dumps(row)) == row


def test_dataset_module_does_not_import_pandas() -> None:
    """Risk: ``dataset.py`` imports pandas (forbidden by the ticket until the table ticket)."""
    tree = ast.parse(Path(aim.dataset.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "pandas" not in imported
