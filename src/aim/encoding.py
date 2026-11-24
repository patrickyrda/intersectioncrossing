"""Encode and decode passing orders as lane-label strings (specs/encoding.md)."""

from collections import Counter

from aim.model import Vehicle, lane_queues


def decode(code: str, vehicles: list[Vehicle]) -> list[Vehicle]:
    """Turn a lane-label code into vehicles in passing order.

    The k-th occurrence of label X is the k-th car of lane X (lane order).

    Args:
        code: Lane labels, one per vehicle, e.g. ``"LUL"``.
        vehicles: The vehicles to order; not modified.

    Returns:
        The vehicles in passing order.

    Raises:
        ValueError: If the code is not valid for these vehicles.
    """
    queues = lane_queues(vehicles)
    counts = Counter(code)
    expected = {lane: len(queue) for lane, queue in queues.items()}
    if dict(counts) != expected:
        raise ValueError(f"code {code!r} is not valid for lanes with vehicle counts {expected}")
    position = dict.fromkeys(queues, 0)
    order: list[Vehicle] = []
    for label in code:
        order.append(queues[label][position[label]])
        position[label] += 1
    return order


def encode(order: list[Vehicle]) -> str:
    """Turn vehicles in passing order into a lane-label code (inverse of ``decode``).

    Args:
        order: Vehicles in passing order; not modified.

    Returns:
        The lane label of each vehicle, in order.

    Raises:
        ValueError: If two cars of one lane are not in lane order (overtaking),
            or if two vehicles share an id.
    """
    queues = lane_queues(order)
    position = dict.fromkeys(queues, 0)
    for vehicle in order:
        expected = queues[vehicle.lane][position[vehicle.lane]]
        if vehicle != expected:
            raise ValueError(
                f"overtaking in lane {vehicle.lane}: {vehicle.id} before {expected.id}"
            )
        position[vehicle.lane] += 1
    return "".join(v.lane for v in order)
