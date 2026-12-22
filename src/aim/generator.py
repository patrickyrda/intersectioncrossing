"""Random vehicle batch generator with Poisson arrivals (specs/dataset.md#instance-generator)."""

import math
import random

from aim.model import STAGE1_LANES, Vehicle


def generate_batch(
    n_cars: int,
    seed: int,
    arrival_rate: float = 0.2,
    crossing_time: float = 2.0,
) -> list[Vehicle]:
    """Generate a random batch of vehicles with Poisson arrivals.

    Inter-arrival gaps follow an exponential distribution with combined rate
    ``arrival_rate * len(STAGE1_LANES)``. Arrival times are rounded to 0.01 s and
    bumped by 0.01 s if needed so times strictly increase within each lane.

    Args:
        n_cars: Number of vehicles to generate (``>= 0``).
        seed: Seed for the local ``random.Random`` generator.
        arrival_rate: Mean arrivals per second per lane (finite and ``> 0``).
        crossing_time: Crossing time in seconds for every vehicle (finite and ``> 0``).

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

    rng = random.Random(seed)
    combined_rate = arrival_rate * len(STAGE1_LANES)
    t = 0.0
    last_arrival: dict[str, float] = {}
    lane_counts: dict[str, int] = {}
    vehicles: list[Vehicle] = []

    for _ in range(n_cars):
        t += rng.expovariate(combined_rate)
        lane = rng.choice(STAGE1_LANES)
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
                movement="straight",
                arrival_time=arrival,
                crossing_time=crossing_time,
            )
        )

    vehicles.sort(key=lambda v: v.arrival_time)
    return vehicles
