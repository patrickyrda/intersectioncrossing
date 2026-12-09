"""Tests for aim.brute_force (specs/brute_force.md)."""

import random

import pytest

from aim import brute_force as brute_force_module
from aim.brute_force import BruteForceResult, brute_force, count_codes
from aim.fcfs import fcfs
from aim.fitness import OBJECTIVES, evaluate
from aim.generator import generate_batch
from aim.model import Vehicle


def car(id: str, arrival: float) -> Vehicle:
    """Build a straight car with a 2 s crossing time, in the lane named by its id."""
    return Vehicle(id, id[0], "straight", arrival, 2.0)


@pytest.mark.parametrize(
    ("n_l", "n_u", "expected"),
    [(2, 1, 3), (4, 4, 70), (0, 0, 1), (3, 0, 1), (0, 3, 1)],
)
def test_count_codes(n_l: int, n_u: int, expected: int) -> None:
    """count_codes returns the number of distinct arrangements of the lane labels."""
    vehicles = [car(f"L{i}", i) for i in range(n_l)] + [car(f"U{i}", i) for i in range(n_u)]
    assert count_codes(vehicles) == expected


def test_brute_force_three_cars_returns_llu() -> None:
    """The spec's three-car example gives "LLU" with 7.0 after 3 codes."""
    vehicles = [car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)]
    result = brute_force(vehicles, switch_time=1.0)
    assert result.best_code == "LLU"
    assert result.best_fitness == pytest.approx(7.0)
    assert result.codes_evaluated == 3


def test_brute_force_tie_returns_alphabetically_smallest_code() -> None:
    """Both orders give 5.0, so the tie rule picks "LU"."""
    vehicles = [car("U1", 0.0), car("L1", 0.0)]
    assert evaluate("LU", vehicles, switch_time=1.0) == pytest.approx(5.0)
    assert evaluate("UL", vehicles, switch_time=1.0) == pytest.approx(5.0)
    result = brute_force(vehicles, switch_time=1.0)
    assert result.best_code == "LU"
    assert result.best_fitness == pytest.approx(5.0)


def test_brute_force_no_car() -> None:
    """No car gives the empty code, fitness 0.0 and one code evaluated."""
    assert brute_force([]) == BruteForceResult(best_code="", best_fitness=0.0, codes_evaluated=1)


def test_brute_force_over_max_codes_raises_before_evaluating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Too many codes raise a ValueError naming max_codes, with no evaluation."""

    def fail(*args: object) -> float:
        """Fail the test if any code gets evaluated."""
        pytest.fail("evaluate must not be called")

    monkeypatch.setattr(brute_force_module, "evaluate", fail)
    with pytest.raises(ValueError, match="max_codes"):
        brute_force([car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)], max_codes=2)


@pytest.mark.parametrize("vehicles", [[], [car("L1", 0.0), car("U1", 0.0)]])
def test_brute_force_invalid_objective_raises(vehicles: list[Vehicle]) -> None:
    """An unknown objective raises a ValueError, with or without cars."""
    with pytest.raises(ValueError, match="objective"):
        brute_force(vehicles, objective="speed")


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("seed", range(20))
def test_brute_force_random_batches(seed: int, objective: str) -> None:
    """The result beats FCFS and random codes, counts all codes, ignores input order."""
    rng = random.Random(seed)
    vehicles = generate_batch(rng.randint(1, 8), seed, arrival_rate=0.5)
    original = list(vehicles)
    result = brute_force(vehicles, objective)
    assert vehicles == original

    codes = [fcfs(vehicles)]
    labels = [v.lane for v in vehicles]
    for _ in range(10):
        rng.shuffle(labels)
        codes.append("".join(labels))
    for code in codes:
        # Fitness values equal to 9 decimals are ties (specs/brute_force.md).
        assert round(result.best_fitness, 9) <= round(evaluate(code, vehicles, objective), 9)
    assert result.best_fitness == evaluate(result.best_code, vehicles, objective)
    assert result.codes_evaluated == count_codes(vehicles)

    shuffled = list(vehicles)
    rng.shuffle(shuffled)
    assert brute_force(shuffled, objective) == result


def test_brute_force_evaluates_every_code_once_in_alphabetical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every valid code is evaluated exactly once, and max_codes itself is allowed."""
    seen: list[str] = []

    def spy(code: str, *args: object) -> float:
        """Record the code and delegate to the real evaluate."""
        seen.append(code)
        return evaluate(code, *args)

    monkeypatch.setattr(brute_force_module, "evaluate", spy)
    vehicles = [car("U1", 0.0), car("U2", 1.0), car("L1", 0.0), car("L2", 1.0)]
    brute_force(vehicles, max_codes=6)
    assert seen == ["LLUU", "LULU", "LUUL", "ULLU", "ULUL", "UULL"]
