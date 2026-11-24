"""Tests for aim.encoding."""

import random

import pytest

from aim.encoding import decode, encode
from aim.model import Vehicle, lane_queues


def veh(vid: str, t: float) -> Vehicle:
    """Build a straight vehicle whose lane is the first letter of its id."""
    return Vehicle(vid, vid[0], "straight", t, 1.0)


L1, L2, U1 = veh("L1", 0.0), veh("L2", 1.0), veh("U1", 0.5)
VEHICLES = [L1, L2, U1]


@pytest.mark.parametrize("seed", range(5))
def test_decode_lul_any_input_order(seed: int) -> None:
    batch = VEHICLES[:]
    random.Random(seed).shuffle(batch)
    assert decode("LUL", batch) == [L1, U1, L2]


@pytest.mark.parametrize("code", ["UL", "LULL", "LULR", ""])
def test_decode_invalid_code_raises(code: str) -> None:
    with pytest.raises(ValueError):
        decode(code, VEHICLES)


def test_decode_too_many_for_lane_raises() -> None:
    with pytest.raises(ValueError):
        decode("LLU", [L1, L2])


def test_empty_cases() -> None:
    assert decode("", []) == []
    assert encode([]) == ""


def test_decode_empty_vehicles_nonempty_code_raises() -> None:
    with pytest.raises(ValueError):
        decode("L", [])


def test_encode_lul() -> None:
    assert encode([L1, U1, L2]) == "LUL"


def test_encode_overtaking_raises() -> None:
    with pytest.raises(ValueError):
        encode([L2, U1, L1])


def test_tie_uses_id_order() -> None:
    l2, l10 = veh("L2", 1.0), veh("L10", 1.0)
    assert decode("LL", [l2, l10]) == [l10, l2]
    with pytest.raises(ValueError):
        encode([l2, l10])


@pytest.mark.parametrize("seed", range(50))
def test_round_trip_random(seed: int) -> None:
    rng = random.Random(seed)
    batch = [
        veh(f"{lane}{i}", round(rng.uniform(0, 10), 1))
        for lane in "LU"
        for i in range(rng.randint(0, 6))
    ]
    snapshot = batch[:]
    code_list = [v.lane for v in batch]
    rng.shuffle(code_list)
    code = "".join(code_list)

    order = decode(code, batch)

    assert encode(order) == code
    assert sorted(v.id for v in order) == sorted(v.id for v in batch)
    for lane, queue in lane_queues(batch).items():
        assert [v for v in order if v.lane == lane] == queue
    assert batch == snapshot
