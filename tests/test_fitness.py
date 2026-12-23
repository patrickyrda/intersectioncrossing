"""Tests for aim.fitness (specs/fitness.md)."""

import itertools
import random

import pytest

from aim.compatibility import vehicles_conflict
from aim.encoding import decode
from aim.fitness import (
    OBJECTIVES,
    SWITCH_TIME,
    Passage,
    average_waiting_time,
    clearing_time,
    evaluate,
    schedule,
)
from aim.model import LANES, MOVEMENTS, Vehicle


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight vehicle whose lane is the first letter of its id."""
    return Vehicle(id, id[0], "straight", arrival, crossing)


L1, L2, U1 = car("L1", 0.0), car("L2", 1.0), car("U1", 0.5)


def random_batch(rng: random.Random) -> tuple[list[Vehicle], str]:
    """Build a random batch of vehicles and a random valid code for it."""
    cars = [
        Vehicle(
            f"{lane}{i}",
            lane,
            "straight",
            round(rng.uniform(0, 20), 2),
            round(rng.uniform(0.5, 4), 2),
        )
        for lane in "LU"
        for i in range(rng.randint(1, 5))
    ]
    code = list("".join(v.lane for v in cars))
    rng.shuffle(code)
    return cars, "".join(code)


def random_stage2_order(rng: random.Random) -> list[Vehicle]:
    """Build a random valid order of 1 to 8 cars, with any lanes and movements."""
    cars = [
        Vehicle(
            f"{lane}{i}",
            lane,
            rng.choice(MOVEMENTS),
            round(rng.uniform(0, 10), 2),
            round(rng.uniform(0.5, 4), 2),
        )
        for i, lane in enumerate(rng.choices(LANES, k=rng.randint(1, 8)))
    ]
    code = [v.lane for v in cars]
    rng.shuffle(code)
    return decode("".join(code), cars)


def all_pairs_schedule(order: list[Vehicle], switch_time: float) -> list[Passage]:
    """Reference: the spec's rule, looping over every earlier passage."""
    passages: list[Passage] = []
    for v in order:
        entry = v.arrival_time
        for p in passages:
            if p.vehicle.lane == v.lane:
                entry = max(entry, p.release_time)
            elif vehicles_conflict(p.vehicle, v):
                entry = max(entry, p.release_time + switch_time)
        passages.append(Passage(v, entry, entry + v.crossing_time))
    return passages


def sequential_schedule(order: list[Vehicle], switch_time: float) -> list[Passage]:
    """Reference: the old Stage-1 rule, looking only at the previous passage."""
    passages: list[Passage] = []
    for v in order:
        entry = v.arrival_time
        if passages:
            gap = switch_time if v.lane != passages[-1].vehicle.lane else 0.0
            entry = max(entry, passages[-1].release_time + gap)
        passages.append(Passage(v, entry, entry + v.crossing_time))
    return passages


def test_default_switch_time() -> None:
    """The default switch time is 1.0 s."""
    assert SWITCH_TIME == 1.0


def test_schedule_with_switches() -> None:
    """Order L1, U1, L2 gives the spec's entry, release and waiting times."""
    result = schedule([L1, U1, L2], 1.0)
    assert [p.entry_time for p in result] == [0.0, 3.0, 6.0]
    assert [p.release_time for p in result] == [2.0, 5.0, 8.0]
    assert [p.waiting_time for p in result] == [0.0, 2.5, 5.0]
    assert [p.vehicle for p in result] == [L1, U1, L2]


def test_schedule_same_lane_gap_is_zero() -> None:
    """Order L1, L2, U1 uses no gap between cars of the same lane."""
    result = schedule([L1, L2, U1], 1.0)
    assert [p.entry_time for p in result] == [0.0, 2.0, 5.0]
    assert [p.release_time for p in result] == [2.0, 4.0, 7.0]


def test_schedule_zone_can_stay_empty() -> None:
    """A late car does not wait when the zone is empty."""
    result = schedule([L1, car("U1", 10.0)], 1.0)
    assert [p.entry_time for p in result] == [0.0, 10.0]


def test_schedule_empty() -> None:
    """An empty order gives an empty schedule."""
    assert schedule([]) == []


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_schedule_rejects_bad_switch_time(bad: float) -> None:
    """A negative or non-finite switch_time raises ValueError naming it."""
    with pytest.raises(ValueError, match="switch_time"):
        schedule([L1], bad)


def test_schedule_does_not_modify_input() -> None:
    """The input list is left unchanged."""
    order = [L1, U1, L2]
    schedule(order, 1.0)
    assert order == [L1, U1, L2]


def test_passage_is_frozen() -> None:
    """Passage is immutable."""
    with pytest.raises(AttributeError):
        schedule([L1])[0].entry_time = 5.0  # type: ignore[misc]


def test_schedule_uses_default_switch_time() -> None:
    """Omitting switch_time uses SWITCH_TIME."""
    assert schedule([L1, U1]) == schedule([L1, U1], SWITCH_TIME)


@pytest.mark.parametrize("seed", range(20))
def test_schedule_properties_on_random_batches(seed: int) -> None:
    """Entry follows release (+ switch), waits >= 0, makespan bound, monotone in switch_time."""
    rng = random.Random(seed)
    cars, code = random_batch(rng)
    order = decode(code, cars)
    switch = rng.uniform(0, 3)
    result = schedule(order, switch)
    assert len(result) == len(order)
    for prev, cur in zip(result, result[1:], strict=False):
        gap = switch if prev.vehicle.lane != cur.vehicle.lane else 0.0
        assert cur.entry_time >= prev.release_time + gap - 1e-9
    assert all(isinstance(p, Passage) and p.waiting_time >= 0 for p in result)
    assert result[-1].release_time >= sum(v.crossing_time for v in order) - 1e-9
    larger = schedule(order, switch + 1.0)
    assert larger[-1].release_time >= result[-1].release_time - 1e-9


EXAMPLE_1 = [L1, L2, U1]
EXAMPLE_2 = [L1, car("U1", 0.2), car("R1", 0.5)]
EXAMPLE_3 = [car("L1", 0.0, 4.0), car("R1", 0.0), Vehicle("D1", "D", "right", 0.0, 2.0)]


@pytest.mark.parametrize(
    ("cars", "code", "times", "clearing", "average"),
    [
        (EXAMPLE_1, "LUL", [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0)], 8.0, 2.5),
        (EXAMPLE_1, "LLU", [(0.0, 2.0), (2.0, 4.0), (5.0, 7.0)], 7.0, 5.5 / 3),
        (EXAMPLE_1, "ULL", [(0.5, 2.5), (3.5, 5.5), (5.5, 7.5)], 7.5, 8.0 / 3),
        (EXAMPLE_2, "LUR", [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0)], 8.0, 8.3 / 3),
        (EXAMPLE_2, "LRU", [(0.0, 2.0), (0.5, 2.5), (3.5, 5.5)], 5.5, 1.1),
        (EXAMPLE_2, "ULR", [(0.2, 2.2), (3.2, 5.2), (3.2, 5.2)], 5.2, 5.9 / 3),
        (EXAMPLE_3[:2], "LR", [(0.0, 4.0), (0.0, 2.0)], 4.0, 0.0),
        (EXAMPLE_3, "LRD", [(0.0, 4.0), (0.0, 2.0), (5.0, 7.0)], 7.0, 5.0 / 3),
    ],
)
def test_worked_examples(
    cars: list[Vehicle],
    code: str,
    times: list[tuple[float, float]],
    clearing: float,
    average: float,
) -> None:
    """Spec examples 1 (Stage 1), 2 (parallel) and 3 (non-adjacent conflict, max release)."""
    passages = schedule(decode(code, cars), 1.0)
    for passage, expected in zip(passages, times, strict=True):
        assert (passage.entry_time, passage.release_time) == pytest.approx(expected)
    assert clearing_time(passages) == pytest.approx(clearing)
    assert average_waiting_time(passages) == pytest.approx(average)


def test_same_lane_is_checked_before_conflict() -> None:
    """Two movements of one lane also conflict, but the next car pays no switch_time."""
    order = [Vehicle("L1", "L", "straight", 0.0, 2.0), Vehicle("L2", "L", "left", 0.0, 2.0)]
    assert schedule(order, 1.0)[1].entry_time == 2.0


@pytest.mark.parametrize("seed", range(50))
def test_stage2_random_batches(seed: int) -> None:
    """Equals the all-pairs rule; safe for every pair; waits >= 0; monotone in switch_time."""
    rng = random.Random(seed)
    order = random_stage2_order(rng)
    switch = rng.choice([0.0, 1.0, rng.uniform(0, 3)])
    result = schedule(order, switch)
    assert result == all_pairs_schedule(order, switch)
    for p, q in itertools.combinations(result, 2):
        if p.vehicle.lane == q.vehicle.lane:
            assert q.entry_time >= p.release_time
        elif vehicles_conflict(p.vehicle, q.vehicle):
            assert q.entry_time >= p.release_time + switch
    assert all(p.waiting_time >= 0 for p in result)
    larger = schedule(order, switch + 1.0)
    assert all(b.entry_time >= a.entry_time for a, b in zip(result, larger, strict=True))


@pytest.mark.parametrize("seed", range(20))
def test_stage1_random_batches_match_old_rule(seed: int) -> None:
    """On Stage-1 batches, schedule gives exactly the old sequential passages."""
    rng = random.Random(seed)
    cars, code = random_batch(rng)
    order = decode(code, cars)
    for switch in (0.0, 1.0, rng.uniform(0, 3)):
        assert schedule(order, switch) == sequential_schedule(order, switch)


def test_objectives_constant() -> None:
    """OBJECTIVES lists the two supported objective names."""
    assert OBJECTIVES == ("clearing_time", "average_waiting_time")


@pytest.mark.parametrize(
    ("code", "expected"),
    [("LUL", 8.0), ("LLU", 7.0), ("ULL", 7.5)],
)
def test_evaluate_clearing_time_examples(code: str, expected: float) -> None:
    """Spec examples for clearing_time on LUL, LLU and ULL."""
    vehicles = [L1, L2, U1]
    assert evaluate(code, vehicles, switch_time=1.0) == pytest.approx(expected)
    assert evaluate(code, vehicles) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("code", "expected"),
    [("LUL", 2.5), ("LLU", 5.5 / 3), ("ULL", 8.0 / 3)],
)
def test_evaluate_average_waiting_time_examples(code: str, expected: float) -> None:
    """Spec examples for average_waiting_time on LUL, LLU and ULL."""
    vehicles = [L1, L2, U1]
    assert evaluate(
        code, vehicles, objective="average_waiting_time", switch_time=1.0
    ) == pytest.approx(expected)


def test_objectives_empty() -> None:
    """Empty passages and empty evaluate inputs return 0.0."""
    assert clearing_time([]) == 0.0
    assert average_waiting_time([]) == 0.0
    assert evaluate("", [], objective="clearing_time") == 0.0
    assert evaluate("", [], objective="average_waiting_time") == 0.0


@pytest.mark.parametrize("bad_objective", ["unknown", "", "CLEARING_TIME"])
def test_evaluate_rejects_unknown_objective(bad_objective: str) -> None:
    """An objective not in OBJECTIVES raises ValueError naming objective."""
    with pytest.raises(ValueError, match="objective"):
        evaluate("LUL", [L1, L2, U1], objective=bad_objective)
    with pytest.raises(ValueError, match="objective"):
        evaluate("", [], objective=bad_objective)


@pytest.mark.parametrize("bad_code", ["UL", "LULL", "LUR", "LUU", ""])
def test_evaluate_rejects_invalid_code(bad_code: str) -> None:
    """An invalid code raises ValueError from decode."""
    with pytest.raises(ValueError):
        evaluate(bad_code, [L1, L2, U1])


@pytest.mark.parametrize("seed", range(20))
def test_evaluate_clearing_time_lower_bound_random(seed: int) -> None:
    """Clearing time is always at least the sum of crossing times on random batches."""
    rng = random.Random(seed)
    cars, code = random_batch(rng)
    snapshot = cars[:]
    total_crossing = sum(v.crossing_time for v in cars)
    assert evaluate(code, cars) >= total_crossing - 1e-9
    assert cars == snapshot


def test_evaluate_all_orders_small_batch_and_zero_switch_invariance() -> None:
    """All valid orders satisfy the crossing-time bound and tie when switch_time=0 at t=0."""
    small = [
        car("L1", 0.0, 1.5),
        car("L2", 1.0, 2.0),
        car("U1", 0.5, 2.5),
        car("U2", 1.5, 1.0),
    ]
    codes = sorted({"".join(p) for p in itertools.permutations("LLUU")})
    total_crossing = sum(v.crossing_time for v in small)
    for code in codes:
        assert evaluate(code, small, switch_time=1.0) >= total_crossing - 1e-9

    at_zero = [
        car("L1", 0.0, 1.5),
        car("L2", 0.0, 2.0),
        car("U1", 0.0, 2.5),
        car("U2", 0.0, 1.0),
    ]
    for code in codes:
        assert evaluate(code, at_zero, switch_time=0.0) == pytest.approx(total_crossing)


def test_evaluate_single_lane_independent_of_switch_time() -> None:
    """With vehicles from one lane only, switch_time does not affect either objective."""
    cars = [car("L1", 0.0, 2.0), car("L2", 1.0, 1.5), car("L3", 3.0, 2.5)]
    for objective in OBJECTIVES:
        assert evaluate("LLL", cars, objective=objective, switch_time=0.0) == pytest.approx(
            evaluate("LLL", cars, objective=objective, switch_time=5.0)
        )
