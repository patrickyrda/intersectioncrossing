"""Adversarial tests for aim.brute_force (specs/brute_force.md)."""

import random
from itertools import combinations

import pytest

from aim.brute_force import brute_force
from aim.fitness import OBJECTIVES, evaluate
from aim.model import Vehicle


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car in the lane named by the first letter of its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


def all_codes(n_l: int, n_u: int) -> list[str]:
    """List every code independently of the code under test: choose the ``L`` positions."""
    length = n_l + n_u
    return [
        "".join("L" if i in positions else "U" for i in range(length))
        for positions in map(set, combinations(range(length), n_l))
    ]


@pytest.mark.parametrize("seed", range(20))
def test_matches_independent_oracle(seed: int) -> None:
    """Risk: switch_time not passed on, or a non-optimal code returned.

    Stronger than the author's random test: it compares with every code (not a
    sample), uses unequal crossing times and a non-default switch_time (the
    author only ever uses the default value), and checks the exact best code.
    """
    rng = random.Random(seed)
    n_l, n_u = rng.randint(0, 4), rng.randint(0, 4)
    vehicles = [
        car(f"{lane}{i}", round(rng.uniform(0, 8), 1), rng.choice([0.5, 1.0, 2.0, 3.5]))
        for lane, n in (("L", n_l), ("U", n_u))
        for i in range(n)
    ]
    rng.shuffle(vehicles)
    for objective in OBJECTIVES:
        for switch_time in (0.0, 0.3, 5.0):
            fitness, code = min(
                (round(evaluate(c, vehicles, objective, switch_time), 9), c)
                for c in all_codes(n_l, n_u)
            )
            result = brute_force(vehicles, objective, switch_time)
            assert result.best_code == code
            assert result.best_fitness == pytest.approx(fitness)
            assert result.codes_evaluated == len(all_codes(n_l, n_u))


def test_float_noise_counts_as_a_tie() -> None:
    """Risk: fitness compared without rounding to 9 decimals.

    "LU" is (0.1 + 0.2) + 0.3 and "UL" is (0.3 + 0.2) + 0.1: the same value on
    paper, but "UL" is lower by one float ulp. The author's tie is bit-exact.
    """
    vehicles = [car("L1", 0.0, 0.1), car("U1", 0.0, 0.3)]
    assert evaluate("UL", vehicles, switch_time=0.2) < evaluate("LU", vehicles, switch_time=0.2)
    assert brute_force(vehicles, switch_time=0.2).best_code == "LU"


def test_small_real_difference_is_not_a_tie() -> None:
    """Risk: rounding too coarse. "UL" gives 5.0 and "LU" 5.000001, so "UL" wins."""
    vehicles = [car("L1", 1e-6), car("U1", 0.0)]
    result = brute_force(vehicles, switch_time=1.0)
    assert result.best_code == "UL"
    assert result.best_fitness == pytest.approx(5.0, abs=1e-9)


@pytest.mark.parametrize("switch_time", [-1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("vehicles", [[], [car("L1", 0.0), car("U1", 0.0)]])
def test_invalid_switch_time_raises(vehicles: list[Vehicle], switch_time: float) -> None:
    """Risk: invalid switch_time silently accepted (spec: the ValueError from evaluate)."""
    with pytest.raises(ValueError, match="switch_time"):
        brute_force(vehicles, switch_time=switch_time)
