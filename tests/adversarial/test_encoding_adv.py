"""Adversarial tests for aim.encoding."""

import random

import pytest

from aim.encoding import decode, encode
from aim.model import Vehicle


def veh(vid: str, t: float) -> Vehicle:
    return Vehicle(vid, vid[0], "straight", t, 1.0)


def test_single_lane_and_single_car() -> None:
    """Risk: degenerate inputs (one car, one lane only)."""
    a = veh("U1", 0.0)
    assert decode("U", [a]) == [a]
    assert encode([a]) == "U"
    cars = [veh(f"L{i}", float(i)) for i in range(4)]
    assert decode("LLLL", cars[::-1]) == cars
    assert encode(cars) == "LLLL"


@pytest.mark.parametrize("code", ["l", "LU ", " LU", "LUX", "LU\n", "LLU", "UU"])
def test_decode_rejects_malformed_labels(code: str) -> None:
    """Risk: lowercase/whitespace/unknown chars or wrong counts accepted."""
    with pytest.raises(ValueError):
        decode(code, [veh("L1", 0.0), veh("U1", 1.0)])


def test_decode_missing_lane_label() -> None:
    """Risk: right length but a lane with vehicles never appears."""
    with pytest.raises(ValueError):
        decode("LL", [veh("L1", 0.0), veh("U1", 1.0)])


def test_duplicate_ids_raise() -> None:
    """Risk: duplicate ids silently accepted by decode/encode."""
    a, b = veh("L1", 0.0), Vehicle("L1", "L", "straight", 2.0, 1.0)
    with pytest.raises(ValueError):
        decode("LL", [a, b])
    with pytest.raises(ValueError):
        encode([a, b])
    with pytest.raises(ValueError):
        encode([a, a])


def test_all_equal_arrival_ties_by_id() -> None:
    """Risk: ties in arrival time broken wrongly across many cars."""
    cars = [veh(f"L{i}", 1.0) for i in (10, 2, 1, 3)]
    expected = sorted(cars, key=lambda v: v.id)
    assert decode("LLLL", cars) == expected
    assert encode(expected) == "LLLL"
    with pytest.raises(ValueError):
        encode(cars)


def test_encode_swapped_adjacent_in_one_lane_with_other_lane() -> None:
    """Risk: overtaking detection fails when lanes interleave."""
    l1, l2, l3, u1 = veh("L1", 0), veh("L2", 1), veh("L3", 2), veh("U1", 0.5)
    assert encode([l1, u1, l2, l3]) == "LULL"
    for bad in ([l1, l3, u1, l2], [u1, l2, l1, l3], [l1, l2, l3, u1][::-1]):
        with pytest.raises(ValueError):
            encode(bad)


@pytest.mark.parametrize("seed", range(20))
def test_all_valid_codes_roundtrip_and_inputs_untouched(seed: int) -> None:
    """Risk: decode mutates inputs / non-injective on random codes."""
    rng = random.Random(seed)
    batch = [
        veh(f"{lane}{i}", float(rng.randint(0, 3)))
        for lane in "LU"
        for i in range(rng.randint(1, 5))
    ]
    snap = list(batch)
    code_chars = [v.lane for v in batch]
    rng.shuffle(code_chars)
    code = "".join(code_chars)
    order = decode(code, batch)
    assert batch == snap and len(order) == len(batch)
    assert order is not batch
    assert encode(order) == code
    assert [v.lane for v in order] == list(code)
