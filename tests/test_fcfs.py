"""Tests for aim.fcfs (specs/encoding.md#fcfs)."""

import random
from collections import Counter

import pytest

from aim.encoding import decode, encode
from aim.fcfs import fcfs
from aim.model import LANES, Vehicle, lane_queues


def veh(vid: str, t: float) -> Vehicle:
    """Build a straight vehicle whose lane is the first letter of its id."""
    return Vehicle(vid, vid[0], "straight", t, 1.0)


def random_batch(rng: random.Random) -> list[Vehicle]:
    """Build a random batch respecting the per-lane arrival-time order rule."""
    vehicles: list[Vehicle] = []
    for lane in LANES:
        t = 0.0
        for i in range(rng.randint(0, 6)):
            t = round(t + rng.choice([0.0, 0.5, 1.0, 1.5, 2.0]), 2)
            vehicles.append(veh(f"{lane}{i}", t))
    rng.shuffle(vehicles)
    return vehicles


def test_fcfs_basic_order() -> None:
    """Vehicles are ordered by arrival_time."""
    vehicles = [veh("L1", 0.0), veh("L2", 1.0), veh("U1", 0.5)]
    assert fcfs(vehicles) == "LUL"


def test_fcfs_arrival_tie_breaks_by_lane_label() -> None:
    """On equal arrival_time, lane L precedes lane U."""
    assert fcfs([veh("L1", 0.0), veh("U1", 0.0)]) == "LU"


def test_fcfs_independent_of_input_order() -> None:
    """Input list order does not affect the FCFS code."""
    assert fcfs([veh("U1", 0.0), veh("L1", 0.0)]) == "LU"


def test_fcfs_full_tie_breaks_by_lane_then_id() -> None:
    """On full tie, decode(fcfs(vs), vs) orders by lane label then id."""
    l1, l2, u1 = veh("L1", 2.0), veh("L2", 2.0), veh("U1", 2.0)
    for batch in ([l1, l2, u1], [u1, l2, l1]):
        assert decode(fcfs(batch), batch) == [l1, l2, u1]


def test_fcfs_empty() -> None:
    """An empty input returns the empty code."""
    assert fcfs([]) == ""


def test_fcfs_single_vehicle() -> None:
    """A single vehicle returns its lane label."""
    assert fcfs([veh("L1", 0.0)]) == "L"


def test_fcfs_does_not_modify_input() -> None:
    """The input list keeps the same elements and order after the call."""
    vehicles = [veh("U1", 0.5), veh("L2", 1.0), veh("L1", 0.0)]
    snapshot = vehicles[:]
    fcfs(vehicles)
    assert vehicles == snapshot


@pytest.mark.parametrize("seed", range(50))
def test_fcfs_properties_on_random_batches(seed: int) -> None:
    """FCFS produces a valid code, no overtaking, and non-decreasing arrivals."""
    rng = random.Random(seed)
    batch = random_batch(rng)
    snapshot = batch[:]

    code = fcfs(batch)
    order = decode(code, batch)

    assert batch == snapshot
    assert encode(order) == code
    assert Counter(code) == Counter(v.lane for v in batch)
    for lane, queue in lane_queues(batch).items():
        assert [v for v in order if v.lane == lane] == queue
    for prev, cur in zip(order, order[1:], strict=False):
        assert prev.arrival_time <= cur.arrival_time
