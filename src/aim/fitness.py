"""Fitness: schedule, objectives and evaluation (specs/fitness.md)."""

import math
from dataclasses import dataclass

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

    The first car enters at its arrival time. Each next car enters at
    ``max(arrival_time, previous release + gap)``, where ``gap`` is
    ``switch_time`` if its lane differs from the previous car's, else 0.
    The no-overtaking rule is not checked.

    Args:
        order: Vehicles in passing order; not modified.
        switch_time: Extra time (s) at each switch of lane; finite and ``>= 0``.

    Returns:
        One ``Passage`` per vehicle, in the same order.

    Raises:
        ValueError: If ``switch_time`` is not finite or is negative.
    """
    if not math.isfinite(switch_time) or switch_time < 0:
        raise ValueError(f"switch_time must be finite and >= 0, got {switch_time!r}")
    passages: list[Passage] = []
    for vehicle in order:
        if not passages:
            entry = vehicle.arrival_time
        else:
            previous = passages[-1]
            gap = switch_time if vehicle.lane != previous.vehicle.lane else 0.0
            entry = max(vehicle.arrival_time, previous.release_time + gap)
        passages.append(Passage(vehicle, entry, entry + vehicle.crossing_time))
    return passages


def clearing_time(passages: list[Passage]) -> float:
    """Return the release time of the last passage, or ``0.0`` if empty."""
    if not passages:
        return 0.0
    return float(passages[-1].release_time)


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
