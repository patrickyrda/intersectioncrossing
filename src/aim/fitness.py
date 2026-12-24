"""Fitness: schedule, objectives and evaluation (specs/fitness.md)."""

import math
from dataclasses import dataclass

from aim.compatibility import Manoeuvre, vehicles_conflict
from aim.encoding import decode
from aim.model import Vehicle

SWITCH_TIME: float = 1.0
"""Default extra time (s) when the right of way passes to a car of another lane."""

OBJECTIVES: tuple[str, ...] = ("clearing_time", "average_waiting_time")
"""Supported objective names accepted by ``evaluate``."""


@dataclass(frozen=True)
class Passage:
    """When a vehicle enters the conflict zone and releases it to the next car.

    Attributes:
        vehicle: The car.
        entry_time: When it enters the conflict zone (s).
        release_time: ``entry_time + vehicle.crossing_time`` (s).
    """

    vehicle: Vehicle
    entry_time: float
    release_time: float

    @property
    def waiting_time(self) -> float:
        """Time between the vehicle's arrival and its entry (s), always ``>= 0``."""
        return self.entry_time - self.vehicle.arrival_time


def schedule(order: list[Vehicle], switch_time: float = SWITCH_TIME) -> list[Passage]:
    """Compute entry and release times of each vehicle of a passing order.

    Each car enters as early as its arrival time and all the earlier cars allow:
    it waits for the release of an earlier car of its own lane, and for the
    release plus ``switch_time`` of an earlier conflicting car of another lane.
    An earlier compatible car does not delay it, so they can cross in parallel.
    The no-overtaking rule is not checked.

    Args:
        order: Vehicles in passing order; not modified.
        switch_time: Extra time (s) after a conflicting car of another lane;
            finite and ``>= 0``.

    Returns:
        One ``Passage`` per vehicle, in the same order.

    Raises:
        ValueError: If ``switch_time`` is not finite or is negative.
    """
    if not math.isfinite(switch_time) or switch_time < 0:
        raise ValueError(f"switch_time must be finite and >= 0, got {switch_time!r}")
    passages: list[Passage] = []
    # Release times never decrease within a lane, so the latest passage of each
    # manoeuvre (at most 12) is enough: it is the one that delays the most.
    latest: dict[Manoeuvre, Passage] = {}
    for vehicle in order:
        entry = vehicle.arrival_time
        for earlier in latest.values():
            if earlier.vehicle.lane == vehicle.lane:
                entry = max(entry, earlier.release_time)
            elif vehicles_conflict(earlier.vehicle, vehicle):
                entry = max(entry, earlier.release_time + switch_time)
        passage = Passage(vehicle, entry, entry + vehicle.crossing_time)
        passages.append(passage)
        latest[vehicle.lane, vehicle.movement] = passage
    return passages


def clearing_time(passages: list[Passage]) -> float:
    """Return the latest release time across ``passages``, or ``0.0`` if empty."""
    if not passages:
        return 0.0
    return float(max(p.release_time for p in passages))


def average_waiting_time(passages: list[Passage]) -> float:
    """Return the mean waiting time across ``passages``, or ``0.0`` if empty."""
    if not passages:
        return 0.0
    return sum(p.waiting_time for p in passages) / len(passages)


def evaluate(
    code: str,
    vehicles: list[Vehicle],
    objective: str = "clearing_time",
    switch_time: float = SWITCH_TIME,
) -> float:
    """Decode ``code``, schedule the vehicles and return the chosen objective.

    Args:
        code: Lane-label code for ``vehicles``.
        vehicles: Vehicles approaching the intersection; not modified.
        objective: Objective name, one of ``OBJECTIVES``.
        switch_time: Extra time (s) at each lane switch; finite and ``>= 0``.

    Returns:
        The objective value (lower is better).

    Raises:
        ValueError: If ``objective`` is unknown, ``code`` is invalid for
            ``vehicles``, or ``switch_time`` is negative or non-finite.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    order = decode(code, vehicles)
    passages = schedule(order, switch_time)
    if objective == "clearing_time":
        return clearing_time(passages)
    return average_waiting_time(passages)
