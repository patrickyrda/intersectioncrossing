"""Adversarial tests for aim.fitness.schedule (specs/fitness.md#schedule)."""

import random

import pytest

from aim.encoding import decode
from aim.fitness import schedule
from aim.model import Vehicle


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight vehicle whose lane is the first letter of its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


def batch(
    rng: random.Random, arrive_zero: bool = False, lanes: str = "LU"
) -> tuple[list[Vehicle], str]:
    """Random cars and a random valid code."""
    cars = [
        Vehicle(
            f"{ln}{i}",
            ln,
            "straight",
            0.0 if arrive_zero else round(rng.uniform(0, 15), 2),
            round(rng.uniform(0.5, 4), 2),
        )
        for ln in lanes
        for i in range(rng.randint(1, 4))
    ]
    code = list("".join(v.lane for v in cars))
    rng.shuffle(code)
    return cars, "".join(code)


def test_single_car() -> None:
    """Risk: one car must enter at arrival, no gap applied."""
    p = schedule([car("L1", 3.5, 1.5)], 5.0)
    assert (p[0].entry_time, p[0].release_time, p[0].waiting_time) == (3.5, 5.0, 0.0)


def test_equal_arrival_times_and_zero_switch() -> None:
    """Risk: ties in arrival; switch_time=0 must be accepted (boundary)."""
    r = schedule([car("L1", 0.0), car("U1", 0.0), car("L2", 0.0)], 0.0)
    assert [p.entry_time for p in r] == [0.0, 2.0, 4.0]


def test_integer_switch_time_accepted() -> None:
    """Risk: int switch_time rejected or mishandled."""
    r = schedule([car("L1", 0.0), car("U1", 0.0)], 2)
    assert r[1].entry_time == 4.0


def test_cars_not_mutated_and_result_not_aliasing_input() -> None:
    """Risk: vehicles or input list mutated / returned list is the input."""
    order = [car("L1", 0.0), car("U1", 1.0)]
    snapshot = list(order)
    r = schedule(order, 1.0)
    assert order == snapshot and r is not order
    assert [p.vehicle for p in r] == snapshot


def test_no_overtaking_check_does_not_raise() -> None:
    """Risk: schedule must not validate overtaking (spec); later car first."""
    r = schedule([car("L2", 5.0), car("L1", 0.0)], 1.0)
    assert [p.entry_time for p in r] == [5.0, 7.0]


def test_bad_switch_time_checked_even_for_empty_order() -> None:
    """Risk: validation skipped when order is empty."""
    with pytest.raises(ValueError, match="switch_time"):
        schedule([], -0.5)
    with pytest.raises(ValueError, match="switch_time"):
        schedule([], float("-inf"))


@pytest.mark.parametrize("seed", range(20))
def test_single_lane_independent_of_switch_time(seed: int) -> None:
    """Risk: switch time paid within one lane."""
    rng = random.Random(seed)
    cars, code = batch(rng, lanes="L")
    order = decode(code, cars)
    assert schedule(order, 0.0) == schedule(order, 7.3)


@pytest.mark.parametrize("seed", range(20))
def test_zero_switch_all_arrive_at_zero_gives_sum(seed: int) -> None:
    """Risk: spec property: every such order gives the sum of crossing times."""
    rng = random.Random(seed)
    cars, code = batch(rng, arrive_zero=True, lanes="LU")
    r = schedule(decode(code, cars), 0.0)
    assert r[-1].release_time == pytest.approx(sum(v.crossing_time for v in cars))


@pytest.mark.parametrize("seed", range(20))
def test_release_strictly_increasing_and_exact_formula(seed: int) -> None:
    """Risk: release != entry + crossing; wrong entry formula; releases not increasing."""
    rng = random.Random(seed)
    cars, code = batch(rng, lanes="LU")
    order = decode(code, cars)
    sw = rng.uniform(0, 3)
    r = schedule(order, sw)
    assert r[0].entry_time == order[0].arrival_time
    for p in r:
        assert p.release_time == pytest.approx(p.entry_time + p.vehicle.crossing_time)
    for a, b in zip(r, r[1:], strict=False):
        gap = sw if a.vehicle.lane != b.vehicle.lane else 0.0
        assert b.release_time > a.release_time
        expected = max(b.vehicle.arrival_time, a.release_time + gap)
        assert b.entry_time == pytest.approx(expected)
