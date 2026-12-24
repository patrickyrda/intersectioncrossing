"""Intersection model: lane labels, vehicles and per-lane queues (specs/model.md)."""

import math
from dataclasses import dataclass

LANES: tuple[str, ...] = ("L", "R", "U", "D")
"""Incoming lane labels: from the west (``L``), east (``R``), north (``U``) and south (``D``)."""

STAGE1_LANES: tuple[str, ...] = ("L", "U")
"""Lane labels of stage 1, for the modules that only support stage 1."""

MOVEMENTS: tuple[str, ...] = ("straight", "left", "right")
"""Movements allowed at the intersection; U-turns are not allowed."""


@dataclass(frozen=True)
class Vehicle:
    """An autonomous vehicle approaching the intersection.

    Attributes:
        id: Unique, non-empty name, e.g. ``"L1"``.
        lane: Lane label, one of ``LANES``.
        movement: Where the vehicle goes, one of ``MOVEMENTS``.
        arrival_time: Earliest time (s) it could enter the conflict zone in
            free flow; finite and ``>= 0``.
        crossing_time: Time (s) it occupies the conflict zone; finite and ``> 0``.
    """

    id: str
    lane: str
    movement: str
    arrival_time: float
    crossing_time: float

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        if not self.id:
            raise ValueError(f"id must not be empty, got {self.id!r}")
        if self.lane not in LANES:
            raise ValueError(f"lane must be one of {LANES}, got {self.lane!r}")
        if self.movement not in MOVEMENTS:
            raise ValueError(f"movement must be one of {MOVEMENTS}, got {self.movement!r}")
        if not math.isfinite(self.arrival_time) or self.arrival_time < 0:
            raise ValueError(f"arrival_time must be finite and >= 0, got {self.arrival_time!r}")
        if not math.isfinite(self.crossing_time) or self.crossing_time <= 0:
            raise ValueError(f"crossing_time must be finite and > 0, got {self.crossing_time!r}")


def lane_queues(vehicles: list[Vehicle]) -> dict[str, list[Vehicle]]:
    """Group vehicles by lane, each lane in crossing order (no overtaking).

    Args:
        vehicles: Vehicles to group; not modified.

    Returns:
        One key per lane label that has at least one vehicle (in ``LANES``
        order). Each list is sorted by ``arrival_time``, ties broken by ``id``
        in string order.

    Raises:
        ValueError: If two vehicles share the same ``id``.
    """
    seen: set[str] = set()
    for vehicle in vehicles:
        if vehicle.id in seen:
            raise ValueError(f"duplicate vehicle id: {vehicle.id!r}")
        seen.add(vehicle.id)

    ordered = sorted(vehicles, key=lambda v: (v.arrival_time, v.id))
    queues: dict[str, list[Vehicle]] = {}
    for lane in LANES:
        queue = [v for v in ordered if v.lane == lane]
        if queue:
            queues[lane] = queue
    return queues
