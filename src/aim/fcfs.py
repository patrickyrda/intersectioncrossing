"""First-come-first-served (FCFS) passing-order baseline (specs/encoding.md#fcfs)."""

from aim.model import Vehicle


def fcfs(vehicles: list[Vehicle]) -> str:
    """Return the first-come-first-served lane-label code for ``vehicles``.

    Vehicles are sorted by ``arrival_time``, breaking ties by lane label
    (alphabetical) and then by ``id``. The input list is not modified.

    Args:
        vehicles: Vehicles approaching the intersection; not modified.

    Returns:
        A valid lane-label code in FCFS order, or ``""`` if ``vehicles`` is empty.
    """
    ordered = sorted(vehicles, key=lambda v: (v.arrival_time, v.lane, v.id))
    return "".join(v.lane for v in ordered)
