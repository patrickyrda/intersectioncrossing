"""Adversarial tests for aim.fitness.schedule (specs/fitness.md#schedule)."""

import random

import pytest

from aim.brute_force import brute_force
from aim.encoding import decode
from aim.fitness import clearing_time, evaluate, schedule
from aim.ga import run_ga
from aim.model import LANES, MOVEMENTS, Vehicle

# Compatible manoeuvres copied from the table of specs/compatibility.md, not imported from
# aim.compatibility, so that a wrong conflict lookup in schedule cannot hide.
# "Ls" = lane L, straight; "l" = left; "r" = right.
SPEC_COMPATIBLE = {
    "Ls": "Rs Rr Ur",
    "Ll": "Ur Dr",
    "Lr": "Rs Rr Ul Ur Ds Dl Dr",
    "Rs": "Ls Lr Dr",
    "Rl": "Ur Dr",
    "Rr": "Ls Lr Us Ul Ur Dl Dr",
    "Us": "Rr Ds Dr",
    "Ul": "Lr Rr",
    "Ur": "Ls Ll Lr Rl Rr Ds Dr",
    "Ds": "Lr Us Ur",
    "Dl": "Lr Rr",
    "Dr": "Ll Lr Rs Rl Rr Us Ur",
}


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


def spec_times(order: list[Vehicle], switch: float) -> list[tuple[float, float]]:
    """Own reference: (entry, release) per car, from every earlier car and the spec's table."""
    times: list[tuple[float, float]] = []
    for v in order:
        bounds = [v.arrival_time]
        for u, (_, release) in zip(order, times, strict=False):
            if u.lane == v.lane:
                bounds.append(release)
            elif v.lane + v.movement[0] not in SPEC_COMPATIBLE[u.lane + u.movement[0]].split():
                bounds.append(release + switch)
        times.append((max(bounds), max(bounds) + v.crossing_time))
    return times


@pytest.mark.parametrize("seed", range(20))
def test_long_stage2_orders_wait_for_far_back_cars(seed: int) -> None:
    """Risk: a constraint from many cars back is lost by the O(n) bookkeeping.

    Stronger than the author's random test: 15 to 30 cars instead of 8 at most (a schedule that
    only looks at the last 6 cars passes theirs), some very slow cars, and the spec's own table.
    """
    rng = random.Random(seed)
    order = [
        Vehicle(
            f"{lane}{i:02d}",
            lane,
            rng.choice(MOVEMENTS),
            round(rng.uniform(0, 20), 2),
            rng.choice([1.5, 2.0, 3.3, 25.0]),
        )
        for i, lane in enumerate(rng.choices(LANES, k=rng.randint(15, 30)))
    ]
    switch = rng.choice([0.0, 1.0, 2.7])
    passages = schedule(order, switch)
    expected = spec_times(order, switch)
    assert [(p.entry_time, p.release_time) for p in passages] == expected
    assert clearing_time(passages) == max(release for _, release in expected)


@pytest.mark.parametrize("switch", [0.0, 1.0, 50.0])
def test_pairwise_compatible_cars_never_wait(switch: float) -> None:
    """Risk: compatible cars still delayed, or switch_time paid without a conflict."""
    names = {"s": "straight", "l": "left", "r": "right"}
    groups = [(a, b) for a, others in SPEC_COMPATIBLE.items() for b in others.split()]
    for group in [*groups, ("Lr", "Rr", "Ur", "Dr")]:
        order = [Vehicle(m, m[0], names[m[1]], 0.0, 5.0 - i) for i, m in enumerate(group)]
        passages = schedule(order, switch)
        assert [p.entry_time for p in passages] == [0.0] * len(group), group
        assert clearing_time(passages) == 5.0


def test_optimizers_group_compatible_cars() -> None:
    """Risk: brute force or the GA cannot use parallel crossing through evaluate."""
    # Two straight cars (2 s) per lane, all at t=0. L with R, and U with D, cross together:
    # first pair of lanes 0-4, switch 1 s, second pair 5-9 -> 9. One car at a time needs 16 or more.
    cars = [car(f"{lane}{i}", 0.0) for lane in LANES for i in (1, 2)]
    assert evaluate("LRLRUDUD", cars) == 9.0
    assert brute_force(cars).best_fitness == 9.0
    assert run_ga(cars).best_fitness == 9.0
