"""Tests for aim.brute_force (specs/brute_force.md)."""

import random

import pytest

from aim.brute_force import brute_force, count_codes
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, evaluate
from aim.generator import generate_batch
from aim.model import Vehicle


def car(id: str, arrival: float) -> Vehicle:
    """Build a straight 2 s vehicle whose lane is the first letter of its id."""
    return Vehicle(id, id[0], "straight", arrival, 2.0)


def cars(n_l: int, n_u: int) -> list[Vehicle]:
    """Build ``n_l`` cars in lane L and ``n_u`` cars in lane U."""
    return [car(f"L{i}", float(i)) for i in range(n_l)] + [
        car(f"U{i}", float(i)) for i in range(n_u)
    ]


@pytest.mark.parametrize(
    ("n_l", "n_u", "expected"),
    [(2, 1, 3), (4, 4, 70), (0, 0, 1), (1, 0, 1), (5, 0, 1)],
)
def test_count_codes(n_l: int, n_u: int, expected: int) -> None:
    """count_codes gives the multinomial count, 1 for no car or a single lane."""
    assert count_codes(cars(n_l, n_u)) == expected


def test_brute_force_three_car_example() -> None:
    """The spec's three-car example gives "LLU" with 7.0 after 3 codes."""
    result = brute_force([car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)], switch_time=1.0)
    assert result.best_code == "LLU"
    assert result.best_fitness == pytest.approx(7.0)
    assert result.codes_evaluated == 3


def test_brute_force_tie_picks_alphabetically_smallest() -> None:
    """When "LU" and "UL" both give 5.0, "LU" wins."""
    vehicles = [car("U1", 0.0), car("L1", 0.0)]
    assert evaluate("LU", vehicles, switch_time=1.0) == pytest.approx(5.0)
    assert evaluate("UL", vehicles, switch_time=1.0) == pytest.approx(5.0)
    result = brute_force(vehicles, switch_time=1.0)
    assert result.best_code == "LU"
    assert result.best_fitness == pytest.approx(5.0)


def test_brute_force_no_car() -> None:
    """No car gives the empty code, fitness 0.0 and one code evaluated."""
    result = brute_force([])
    assert result.best_code == ""
    assert result.best_fitness == 0.0
    assert result.codes_evaluated == 1


def test_brute_force_too_many_codes_raises() -> None:
    """More codes than max_codes raises ValueError naming max_codes."""
    with pytest.raises(ValueError, match="max_codes"):
        brute_force(cars(2, 1), max_codes=2)


@pytest.mark.parametrize("vehicles", [[], cars(2, 1)])
def test_brute_force_invalid_objective_raises(vehicles: list[Vehicle]) -> None:
    """An unknown objective raises ValueError, with or without cars."""
    with pytest.raises(ValueError, match="objective"):
        brute_force(vehicles, objective="speed")


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("seed", range(30))
def test_brute_force_random_batches(seed: int, objective: str) -> None:
    """On random batches the result beats FCFS and random codes and ignores input order."""
    rng = random.Random(seed)
    vehicles = generate_batch(rng.randint(1, 8), seed, arrival_rate=0.5)
    original = list(vehicles)
    result = brute_force(vehicles, objective)
    assert vehicles == original
    assert result.codes_evaluated == count_codes(vehicles)
    assert result.best_fitness == evaluate(result.best_code, vehicles, objective)

    codes = [fcfs(vehicles)]
    for _ in range(10):
        codes.append("".join(rng.sample(codes[0], len(codes[0]))))
    for code in codes:
        # Fitness values equal to 9 decimals count as ties (spec).
        assert round(result.best_fitness, 9) <= round(evaluate(code, vehicles, objective), 9)

    shuffled = rng.sample(vehicles, len(vehicles))
    assert brute_force(shuffled, objective) == result


def test_brute_force_max_codes_equal_to_count_is_allowed() -> None:
    """The safety limit only rejects counts strictly above max_codes."""
    assert brute_force(cars(2, 1), max_codes=3).codes_evaluated == 3


def test_brute_force_invalid_switch_time_raises() -> None:
    """A negative switch_time raises the ValueError from evaluate."""
    with pytest.raises(ValueError, match="switch_time"):
        brute_force(cars(1, 1), switch_time=-1.0)


def test_brute_force_checks_limit_before_evaluating(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is evaluated when the safety limit is exceeded."""

    def fail(*args: object) -> float:
        """Fail the test if brute_force evaluates a code."""
        raise AssertionError("evaluate must not be called")

    monkeypatch.setattr("aim.brute_force.evaluate", fail)
    with pytest.raises(ValueError, match="max_codes"):
        brute_force(cars(2, 1), max_codes=2)
