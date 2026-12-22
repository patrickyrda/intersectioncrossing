"""Tests for aim.compatibility: which manoeuvres can cross together (specs/compatibility.md)."""

from collections.abc import Callable

import pytest

from aim.compatibility import (
    COMPATIBLE_PAIRS,
    Manoeuvre,
    are_compatible,
    conflicts,
    vehicles_compatible,
    vehicles_conflict,
)
from aim.model import LANES, MOVEMENTS, Vehicle

ALL_MANOEUVRES: list[Manoeuvre] = [(lane, movement) for lane in LANES for movement in MOVEMENTS]

# The spec's table (specs/compatibility.md#compatibility-table), one entry per row.
SPEC_TABLE: dict[Manoeuvre, set[Manoeuvre]] = {
    ("L", "straight"): {("R", "straight"), ("R", "right"), ("U", "right")},
    ("L", "left"): {("U", "right"), ("D", "right")},
    ("L", "right"): {
        ("R", "straight"),
        ("R", "right"),
        ("U", "left"),
        ("U", "right"),
        ("D", "straight"),
        ("D", "left"),
        ("D", "right"),
    },
    ("R", "straight"): {("L", "straight"), ("L", "right"), ("D", "right")},
    ("R", "left"): {("U", "right"), ("D", "right")},
    ("R", "right"): {
        ("L", "straight"),
        ("L", "right"),
        ("U", "straight"),
        ("U", "left"),
        ("U", "right"),
        ("D", "left"),
        ("D", "right"),
    },
    ("U", "straight"): {("R", "right"), ("D", "straight"), ("D", "right")},
    ("U", "left"): {("L", "right"), ("R", "right")},
    ("U", "right"): {
        ("L", "straight"),
        ("L", "left"),
        ("L", "right"),
        ("R", "left"),
        ("R", "right"),
        ("D", "straight"),
        ("D", "right"),
    },
    ("D", "straight"): {("L", "right"), ("U", "straight"), ("U", "right")},
    ("D", "left"): {("L", "right"), ("R", "right")},
    ("D", "right"): {
        ("L", "left"),
        ("L", "right"),
        ("R", "straight"),
        ("R", "left"),
        ("R", "right"),
        ("U", "straight"),
        ("U", "right"),
    },
}

# Exit direction of each manoeuvre (specs/model.md#lanes-and-movements).
EXITS: dict[Manoeuvre, str] = {
    ("L", "straight"): "east",
    ("L", "left"): "north",
    ("L", "right"): "south",
    ("R", "straight"): "west",
    ("R", "left"): "south",
    ("R", "right"): "north",
    ("U", "straight"): "south",
    ("U", "left"): "east",
    ("U", "right"): "west",
    ("D", "straight"): "north",
    ("D", "left"): "west",
    ("D", "right"): "east",
}

# 90-degree clockwise rotation of the lanes: L -> U -> R -> D -> L.
ROTATED_LANE: dict[str, str] = {"L": "U", "U": "R", "R": "D", "D": "L"}


def make_vehicle(id: str, manoeuvre: Manoeuvre) -> Vehicle:
    """Build a vehicle doing ``manoeuvre``; its times do not matter for compatibility."""
    lane, movement = manoeuvre
    return Vehicle(id=id, lane=lane, movement=movement, arrival_time=0.0, crossing_time=2.0)


def rotate(manoeuvre: Manoeuvre) -> Manoeuvre:
    """Turn a manoeuvre by 90 degrees clockwise: same movement, next lane."""
    lane, movement = manoeuvre
    return (ROTATED_LANE[lane], movement)


def test_compatible_pairs_match_the_spec_table() -> None:
    """T28 AC1: 24 pairs of valid manoeuvres from different lanes, equal to the spec's rows."""
    assert len(COMPATIBLE_PAIRS) == 24
    for pair in COMPATIBLE_PAIRS:
        assert isinstance(pair, frozenset)
        assert len(pair) == 2
        assert pair <= set(ALL_MANOEUVRES)
        assert len({lane for lane, _ in pair}) == 2

    row_sizes = {"straight": 3, "left": 2, "right": 7}
    for manoeuvre in ALL_MANOEUVRES:
        partners = {m for pair in COMPATIBLE_PAIRS if manoeuvre in pair for m in pair - {manoeuvre}}
        assert partners == SPEC_TABLE[manoeuvre]
        assert len(partners) == row_sizes[manoeuvre[1]]


def test_spec_worked_example() -> None:
    """T28 AC2: the six vehicles of the spec's worked example."""
    l1 = Vehicle("L1", "L", "straight", 0.0, 2.0)
    r1 = Vehicle("R1", "R", "straight", 0.0, 2.0)
    d1 = Vehicle("D1", "D", "right", 0.0, 2.0)
    u1 = Vehicle("U1", "U", "right", 0.0, 2.0)
    l2 = Vehicle("L2", "L", "left", 1.0, 2.0)
    r2 = Vehicle("R2", "R", "left", 1.0, 2.0)
    assert vehicles_compatible(l1, r1) is True
    assert vehicles_compatible(l1, u1) is True
    assert vehicles_compatible(l1, d1) is False
    assert vehicles_compatible(l1, l2) is False
    assert vehicles_compatible(l2, r2) is False
    assert vehicles_conflict(l1, r1) is False


@pytest.mark.parametrize("b", ALL_MANOEUVRES)
@pytest.mark.parametrize("a", ALL_MANOEUVRES)
def test_properties_hold_for_every_ordered_pair(a: Manoeuvre, b: Manoeuvre) -> None:
    """T28 AC3: the spec's properties, on each of the 144 ordered pairs of manoeuvres."""
    compatible = are_compatible(a, b)
    assert compatible is (b in SPEC_TABLE[a])
    assert are_compatible(b, a) is compatible
    assert conflicts(a, b) is (not compatible)
    if a[0] == b[0] or EXITS[a] == EXITS[b]:  # includes a == b
        assert compatible is False
    assert are_compatible(rotate(a), rotate(b)) is compatible

    v1, v2 = make_vehicle("first", a), make_vehicle("second", b)
    assert vehicles_compatible(v1, v2) is compatible
    assert vehicles_conflict(v1, v2) is (not compatible)


def test_stage_1_lanes_still_conflict() -> None:
    """T28 AC4: Stage 1's two manoeuvres conflict, so every L/U switch is still a conflict."""
    assert conflicts(("L", "straight"), ("U", "straight")) is True


@pytest.mark.parametrize(
    "invalid",
    [
        ("X", "straight"),
        ("L", "uturn"),
        ("L",),
        ["L", "straight"],
        ("L", "straight", "left"),
        ("straight", "L"),
        (["L"], "straight"),
        None,
    ],
    ids=repr,
)
@pytest.mark.parametrize("function", [are_compatible, conflicts])
def test_invalid_manoeuvre_raises_naming_the_argument(
    function: Callable[[Manoeuvre, Manoeuvre], bool], invalid: object
) -> None:
    """T28 AC5: an invalid manoeuvre raises ValueError naming ``a`` or ``b``."""
    valid = ("L", "straight")
    with pytest.raises(ValueError, match=r"^a must be"):
        function(invalid, valid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"^b must be"):
        function(valid, invalid)  # type: ignore[arg-type]
