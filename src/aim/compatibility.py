"""Which manoeuvres can share the intersection at the same time (specs/compatibility.md)."""

from aim.model import LANES, MOVEMENTS, Vehicle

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


def _check_manoeuvre(name: str, manoeuvre: Manoeuvre) -> None:
    """Raise ``ValueError`` naming the argument ``name`` if ``manoeuvre`` is not valid."""
    if (
        not isinstance(manoeuvre, tuple)
        or len(manoeuvre) != 2
        or manoeuvre[0] not in LANES
        or manoeuvre[1] not in MOVEMENTS
    ):
        raise ValueError(
            f"{name} must be one (lane, movement) tuple with lane in {LANES} "
            f"and movement in {MOVEMENTS}, got {manoeuvre!r}"
        )


def are_compatible(a: Manoeuvre, b: Manoeuvre) -> bool:
    """Tell whether two manoeuvres may share the intersection at the same time.

    Args:
        a: A ``(lane, movement)`` tuple.
        b: A ``(lane, movement)`` tuple.

    Returns:
        ``True`` if the pair is in ``COMPATIBLE_PAIRS``; always ``False`` for
        two manoeuvres from the same lane.

    Raises:
        ValueError: If ``a`` or ``b`` is not a valid manoeuvre.
    """
    _check_manoeuvre("a", a)
    _check_manoeuvre("b", b)
    return frozenset((a, b)) in COMPATIBLE_PAIRS


def conflicts(a: Manoeuvre, b: Manoeuvre) -> bool:
    """Tell whether two manoeuvres conflict: the exact complement of ``are_compatible``.

    Args:
        a: A ``(lane, movement)`` tuple.
        b: A ``(lane, movement)`` tuple.

    Returns:
        ``True`` if ``a`` and ``b`` cannot share the intersection.

    Raises:
        ValueError: If ``a`` or ``b`` is not a valid manoeuvre.
    """
    return not are_compatible(a, b)


def vehicles_compatible(v1: Vehicle, v2: Vehicle) -> bool:
    """Tell whether two vehicles may share the intersection at the same time."""
    return are_compatible((v1.lane, v1.movement), (v2.lane, v2.movement))


def vehicles_conflict(v1: Vehicle, v2: Vehicle) -> bool:
    """Tell whether two vehicles conflict: the complement of ``vehicles_compatible``."""
    return not vehicles_compatible(v1, v2)
