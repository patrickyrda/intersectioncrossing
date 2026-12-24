"""Random vehicle batch generator with Poisson arrivals (specs/dataset.md#instance-generator)."""

import math
import random

from aim.model import LANES, MOVEMENTS, STAGE1_LANES, Vehicle


def generate_batch(
    n_cars: int,
    seed: int,
    arrival_rate: float = 0.2,
    crossing_time: float = 2.0,
    two_way: bool = False,
    straight: float = 1.0,
    left: float = 1.0,
    right: float = 1.0,
) -> list[Vehicle]:
    """Generate a random batch of vehicles with Poisson arrivals.

    One-way roads (``two_way=False``) use ``STAGE1_LANES`` and every car goes
    straight. Two-way roads (``two_way=True``) use ``LANES`` and each car gets a
    random movement, with the relative weights ``straight``, ``left`` and ``right``.

    Inter-arrival gaps follow an exponential distribution with combined rate
    ``arrival_rate`` times the number of lanes. Arrival times are rounded to 0.01 s
    and bumped by 0.01 s if needed so times strictly increase within each lane.

    Args:
        n_cars: Number of vehicles to generate (``>= 0``).
        seed: Seed for the local ``random.Random`` generator.
        arrival_rate: Mean arrivals per second per lane (finite and ``> 0``).
        crossing_time: Crossing time in seconds for every vehicle (finite and ``> 0``).
        two_way: ``True`` for two-way roads, ``False`` for one-way roads.
        straight: Weight of going straight (finite and ``>= 0``). The three weights
            need not sum to 1, but at least one must be ``> 0``. They are always
            checked, but only used when ``two_way`` is ``True``.
        left: Weight of turning left (same rules).
        right: Weight of turning right (same rules).

    Returns:
        Vehicles in non-decreasing arrival order.

    Raises:
        ValueError: If any parameter violates its domain rule.
    """
    if n_cars < 0:
        raise ValueError(f"n_cars must be >= 0, got {n_cars!r}")
    if not math.isfinite(arrival_rate) or arrival_rate <= 0:
        raise ValueError(f"arrival_rate must be finite and > 0, got {arrival_rate!r}")
    if not math.isfinite(crossing_time) or crossing_time <= 0:
        raise ValueError(f"crossing_time must be finite and > 0, got {crossing_time!r}")
    if not isinstance(two_way, bool):
        raise ValueError(f"two_way must be a bool, got {two_way!r}")
    for name, weight in (("straight", straight), ("left", left), ("right", right)):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {weight!r}")
    if straight + left + right <= 0:
        raise ValueError("straight, left and right must not all be 0")

    rng = random.Random(seed)
    lanes = LANES if two_way else STAGE1_LANES
    combined_rate = arrival_rate * len(lanes)
    t = 0.0
    last_arrival: dict[str, float] = {}
    lane_counts: dict[str, int] = {}
    vehicles: list[Vehicle] = []

    for _ in range(n_cars):
        t += rng.expovariate(combined_rate)
        lane = rng.choice(lanes)
        movement = "straight"  # one-way: no rng call, so each seed keeps its cars
        if two_way:
            movement = rng.choices(MOVEMENTS, weights=(straight, left, right))[0]
        arrival = round(t, 2)
        if lane in last_arrival and arrival <= last_arrival[lane]:
            arrival = round(last_arrival[lane] + 0.01, 2)
        last_arrival[lane] = arrival
        rank = lane_counts.get(lane, 0) + 1
        lane_counts[lane] = rank
        vehicles.append(
            Vehicle(
                id=f"{lane}{rank}",
                lane=lane,
                movement=movement,
                arrival_time=arrival,
                crossing_time=crossing_time,
            )
        )

    vehicles.sort(key=lambda v: v.arrival_time)
    return vehicles
