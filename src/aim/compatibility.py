"""Which manoeuvres can share the intersection at the same time (specs/compatibility.md)."""

from aim.model import Vehicle

Manoeuvre = tuple[str, str]
"""A ``(lane, movement)`` pair, e.g. ``("L", "straight")``."""

COMPATIBLE_PAIRS: frozenset[frozenset[Manoeuvre]] = frozenset(
    frozenset(pair)
    for pair in (
        (("L", "straight"), ("R", "straight")),
        (("L", "straight"), ("R", "right")),
        (("L", "straight"), ("U", "right")),
        (("L", "left"), ("U", "right")),
        (("L", "left"), ("D", "right")),
        (("L", "right"), ("R", "straight")),
        (("L", "right"), ("R", "right")),
        (("L", "right"), ("U", "left")),
        (("L", "right"), ("U", "right")),
        (("L", "right"), ("D", "straight")),
        (("L", "right"), ("D", "left")),
        (("L", "right"), ("D", "right")),
        (("R", "straight"), ("D", "right")),
        (("R", "left"), ("U", "right")),
        (("R", "left"), ("D", "right")),
        (("R", "right"), ("U", "straight")),
        (("R", "right"), ("U", "left")),
        (("R", "right"), ("U", "right")),
        (("R", "right"), ("D", "left")),
        (("R", "right"), ("D", "right")),
        (("U", "straight"), ("D", "straight")),
        (("U", "straight"), ("D", "right")),
        (("U", "right"), ("D", "straight")),
        (("U", "right"), ("D", "right")),
    )
)
"""The 24 unordered pairs of the spec's table; every other pair conflicts."""


def vehicles_compatible(v1: Vehicle, v2: Vehicle) -> bool:
    """Tell whether two vehicles may share the intersection at the same time."""
    pair = frozenset({(v1.lane, v1.movement), (v2.lane, v2.movement)})
    return pair in COMPATIBLE_PAIRS


def vehicles_conflict(v1: Vehicle, v2: Vehicle) -> bool:
    """Tell whether two vehicles conflict: the complement of ``vehicles_compatible``."""
    return not vehicles_compatible(v1, v2)
