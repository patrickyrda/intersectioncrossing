"""Tests for aim.ga (specs/ga.md#skeleton)."""

import random

import pytest

from aim import ga as ga_module
from aim.brute_force import brute_force
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, evaluate
from aim.ga import GAConfig, GAResult, run_ga
from aim.generator import generate_batch
from aim.model import Vehicle


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car with the given arrival time in the lane named by its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"pop_size": 1}, "pop_size"),
        ({"pop_size": 0}, "pop_size"),
        ({"generations": -1}, "generations"),
        ({"tournament_size": 0}, "tournament_size"),
        ({"pop_size": 5, "tournament_size": 6}, "tournament_size"),
        ({"elite": -1}, "elite"),
        ({"pop_size": 10, "elite": 10}, "elite"),
        ({"crossover_rate": -0.1}, "crossover_rate"),
        ({"crossover_rate": 1.5}, "crossover_rate"),
        ({"crossover_rate": float("nan")}, "crossover_rate"),
        ({"mutation_rate": -0.1}, "mutation_rate"),
        ({"mutation_rate": 1.1}, "mutation_rate"),
        ({"mutation_rate": float("inf")}, "mutation_rate"),
        ({"patience": 0}, "patience"),
        ({"patience": -5}, "patience"),
        ({"time_limit_s": 0.0}, "time_limit_s"),
        ({"time_limit_s": -1.0}, "time_limit_s"),
        ({"time_limit_s": float("nan")}, "time_limit_s"),
        ({"time_limit_s": float("inf")}, "time_limit_s"),
        ({"objective": "speed"}, "objective"),
        ({"switch_time": -0.5}, "switch_time"),
        ({"switch_time": float("nan")}, "switch_time"),
        ({"top_k": 0}, "top_k"),
    ],
)
def test_ga_config_rejects_invalid_values(kwargs: dict[str, object], field: str) -> None:
    """An invalid GAConfig value raises ValueError naming the faulty field."""
    with pytest.raises(ValueError, match=field):
        GAConfig(**kwargs)  # type: ignore[arg-type]


def test_ga_config_and_result_are_frozen() -> None:
    """GAConfig and GAResult are immutable dataclasses."""
    cfg = GAConfig()
    with pytest.raises(AttributeError):
        cfg.pop_size = 10  # type: ignore[misc]
    res = run_ga([])
    with pytest.raises(AttributeError):
        res.best_code = "L"  # type: ignore[misc]


def test_run_ga_three_cars_spec_example() -> None:
    """The spec's three-car example gives LLU (7.0), ranked top_codes and stop_reason patience."""
    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]
    result = run_ga(vehicles)
    assert isinstance(result, GAResult)
    assert result.best_code == "LLU"
    assert result.best_fitness == pytest.approx(7.0)
    assert [code for code, _ in result.top_codes] == ["LLU", "ULL", "LUL"]
    assert [fit for _, fit in result.top_codes] == pytest.approx([7.0, 7.5, 8.0])
    assert result.stop_reason == "patience"
    assert result.generations_run == 50
    assert len(result.history) == result.generations_run + 1
    assert result.seed == 0
    assert result.runtime_s >= 0.0


def test_run_ga_no_car_single_solution() -> None:
    """With no car, run_ga returns empty code, fitness 0.0 and single_solution."""
    result = run_ga([])
    assert result.best_code == ""
    assert result.best_fitness == 0.0
    assert result.top_codes == [("", 0.0)]
    assert result.history == [0.0]
    assert result.generations_run == 0
    assert result.stop_reason == "single_solution"


@pytest.mark.parametrize(
    "vehicles",
    [
        [car("L1", 1.0)],
        [car("U1", 0.5)],
        [car("L1", 0.0), car("L2", 1.0), car("L3", 2.5)],
        [car("U1", 0.0), car("U2", 3.0)],
    ],
)
def test_run_ga_single_car_or_single_lane_returns_fcfs(vehicles: list[Vehicle]) -> None:
    """With one car or one lane only, run_ga returns FCFS immediately."""
    expected_code = fcfs(vehicles)
    expected_fitness = evaluate(expected_code, vehicles)
    result = run_ga(vehicles)
    assert result.best_code == expected_code
    assert result.best_fitness == pytest.approx(expected_fitness)
    assert result.top_codes == [(expected_code, expected_fitness)]
    assert result.history == [pytest.approx(expected_fitness)]
    assert result.generations_run == 0
    assert result.stop_reason == "single_solution"


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("seed", range(10))
def test_run_ga_matches_brute_force_on_small_batches(seed: int, objective: str) -> None:
    """For batches of 6 cars or fewer, best_fitness matches brute_force and is reproducible."""
    rng = random.Random(seed)
    n_cars = rng.randint(2, 6)
    vehicles = generate_batch(n_cars, seed=seed, arrival_rate=0.5)
    snapshot = list(vehicles)
    cfg = GAConfig(seed=seed, objective=objective)

    result1 = run_ga(vehicles, cfg)
    result2 = run_ga(vehicles, cfg)
    bf = brute_force(vehicles, objective=objective)

    assert vehicles == snapshot
    assert result1.best_fitness == pytest.approx(bf.best_fitness)
    assert result1.best_code == result2.best_code
    assert result1.best_fitness == result2.best_fitness
    assert result1.top_codes == result2.top_codes
    assert result1.history == result2.history
    assert result1.generations_run == result2.generations_run
    assert result1.stop_reason == result2.stop_reason
    assert result1.seed == result2.seed == seed


@pytest.mark.parametrize("seed", range(10))
def test_run_ga_invariants_on_random_batches(seed: int) -> None:
    """best_code is valid and <= FCFS; history is non-increasing; top_codes is unique and ranked."""
    vehicles = generate_batch(10, seed=100 + seed, arrival_rate=0.5)
    cfg = GAConfig(pop_size=30, generations=40, patience=15, top_k=5, seed=seed)
    result = run_ga(vehicles, cfg)

    # Valid code (decode must succeed) and never worse than FCFS.
    decoded = decode(result.best_code, vehicles)
    assert len(decoded) == len(vehicles)
    fcfs_fitness = evaluate(fcfs(vehicles), vehicles, cfg.objective, cfg.switch_time)
    assert result.best_fitness <= fcfs_fitness + 1e-9
    assert result.best_fitness == pytest.approx(
        evaluate(result.best_code, vehicles, cfg.objective, cfg.switch_time)
    )

    # History invariants.
    assert len(result.history) == result.generations_run + 1
    for prev, curr in zip(result.history, result.history[1:], strict=False):
        assert curr <= prev

    # top_codes invariants: no duplicates, <= top_k, ranked, starts with best.
    assert 1 <= len(result.top_codes) <= cfg.top_k
    codes = [code for code, _ in result.top_codes]
    assert len(codes) == len(set(codes))
    rank_keys = [(round(fit, 9), code) for code, fit in result.top_codes]
    assert rank_keys == sorted(rank_keys)
    assert result.top_codes[0] == (result.best_code, result.best_fitness)


def test_run_ga_generations_zero_and_exact_generations() -> None:
    """generations=0 stops immediately; patience=None with generations=5 runs 5 generations."""
    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]

    res0 = run_ga(vehicles, GAConfig(generations=0, seed=0))
    assert res0.stop_reason == "generations"
    assert res0.generations_run == 0
    assert len(res0.history) == 1

    res5 = run_ga(vehicles, GAConfig(generations=5, patience=None, seed=0))
    assert res5.stop_reason == "generations"
    assert res5.generations_run == 5
    assert len(res5.history) == 6


def test_run_ga_stop_reason_priority_generations_before_patience() -> None:
    """When generations and patience trigger together, stop_reason is generations."""
    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]
    res = run_ga(vehicles, GAConfig(generations=5, patience=5, seed=0))
    assert res.generations_run == 5
    assert res.stop_reason == "generations"


def test_run_ga_time_limit_stops_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exceeding time_limit_s stops the run with stop_reason='time_limit'."""
    ticks = iter([0.0, 0.2, 0.6, 1.1, 1.2])
    monkeypatch.setattr(ga_module.time, "perf_counter", lambda: next(ticks))

    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]
    res = run_ga(
        vehicles,
        GAConfig(pop_size=10, generations=100, patience=None, time_limit_s=1.0, seed=0),
    )
    assert res.stop_reason == "time_limit"
    assert res.generations_run == 2
    assert len(res.history) == 3
    assert res.runtime_s == pytest.approx(1.2)


def test_run_ga_tie_breaks_alphabetically() -> None:
    """Among equal-fitness codes, the alphabetically smallest code ranks first."""
    vehicles = [car("U1", 0.0), car("L1", 0.0)]
    res = run_ga(vehicles, GAConfig(pop_size=10, generations=10, seed=0))
    assert res.best_code == "LU"
    assert [code for code, _ in res.top_codes] == ["LU", "UL"]


def test_run_ga_caches_evaluations(monkeypatch: pytest.MonkeyPatch) -> None:
    """No code is evaluated more than once during a run."""
    seen: list[str] = []

    def spy(code: str, *args: object) -> float:
        seen.append(code)
        return evaluate(code, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(ga_module, "evaluate", spy)
    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]
    run_ga(vehicles, GAConfig(pop_size=20, generations=10, patience=None, seed=0))
    assert len(seen) == len(set(seen))
    assert len(seen) <= 3


def test_run_ga_custom_operators_and_zero_elite() -> None:
    """Plug-in crossover and mutation are called, and elite=0 is supported."""
    crossover_calls = 0
    mutation_calls = 0

    def custom_crossover(p1: str, p2: str, rng: random.Random) -> str:
        nonlocal crossover_calls
        crossover_calls += 1
        return p1 if rng.random() < 0.5 else p2

    def custom_mutation(code: str, rng: random.Random) -> str:
        nonlocal mutation_calls
        mutation_calls += 1
        return code

    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5), car("U2", 1.5)]
    cfg = GAConfig(
        pop_size=10,
        generations=3,
        elite=0,
        crossover_rate=1.0,
        mutation_rate=1.0,
        patience=None,
        seed=0,
    )
    res = run_ga(vehicles, cfg, crossover=custom_crossover, mutation=custom_mutation)
    assert crossover_calls == 30
    assert mutation_calls == 30
    assert res.generations_run == 3
    assert res.best_fitness <= evaluate(fcfs(vehicles), vehicles) + 1e-9
