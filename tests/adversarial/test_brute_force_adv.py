"""Adversarial tests for aim.brute_force (specs/brute_force.md)."""

import itertools
import random

import pytest

from aim import brute_force as module
from aim.fitness import OBJECTIVES, evaluate
from aim.model import Vehicle


def random_cars(rng: random.Random) -> list[Vehicle]:
    """Up to 7 cars with uneven crossing times and many equal arrival times."""
    cars = []
    for i in range(rng.randint(1, 7)):
        lane = rng.choice("LU")
        arrival = rng.choice([0.0, 0.0, 1.0, 2.5, 6.0])
        cars.append(Vehicle(f"{lane}{i}", lane, "straight", arrival, rng.choice([0.5, 2.0, 3.5])))
    return cars


def all_codes(vehicles: list[Vehicle]) -> list[str]:
    """Independent oracle: every distinct arrangement of the lane labels."""
    labels = [v.lane for v in vehicles]
    return sorted({"".join(p) for p in itertools.permutations(labels)})


@pytest.mark.parametrize("seed", range(20))
def test_matches_independent_oracle(seed: int) -> None:
    """Risk: not the true optimum, wrong tie winner, objective or switch_time ignored.

    Stronger than the author's test, which only compares with FCFS and 10 random
    codes at the default switch_time: here every code is checked.
    """
    rng = random.Random(seed)
    vehicles = random_cars(rng)
    switch_time = rng.choice([0.0, 0.5, 4.0])
    for objective in OBJECTIVES:
        scores = {c: evaluate(c, vehicles, objective, switch_time) for c in all_codes(vehicles)}
        expected = min(scores, key=lambda c: (round(scores[c], 9), c))
        result = module.brute_force(vehicles, objective, switch_time)
        assert result.best_code == expected
        assert result.best_fitness == pytest.approx(scores[expected])
        assert result.codes_evaluated == len(scores)


def test_evaluates_every_valid_code_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Risk: a code skipped or tried twice while codes_evaluated still looks right."""
    vehicles = [
        Vehicle(f"{lane}{i}", lane, "straight", float(i), 2.0) for i, lane in enumerate("ULULLUL")
    ]
    seen: list[str] = []

    def spy(code: str, *args: object) -> float:
        """Record the code, then evaluate it normally."""
        seen.append(code)
        return evaluate(code, *args)

    monkeypatch.setattr(module, "evaluate", spy)
    result = module.brute_force(vehicles)
    assert sorted(seen) == all_codes(vehicles)
    assert result.codes_evaluated == len(seen) == 35


def test_tie_with_float_noise_picks_alphabetically_smallest() -> None:
    """Risk: ties compared without rounding to 9 decimals.

    Both codes are worth 0.6, but "LU" sums to 0.6000000000000001.
    """
    vehicles = [
        Vehicle("L1", "L", "straight", 0.0, 0.1),
        Vehicle("U1", "U", "straight", 0.0, 0.3),
    ]
    assert evaluate("LU", vehicles, switch_time=0.2) > evaluate("UL", vehicles, switch_time=0.2)
    assert module.brute_force(vehicles, switch_time=0.2).best_code == "LU"
