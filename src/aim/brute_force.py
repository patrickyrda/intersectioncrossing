"""Exact solver: try every valid passing order (specs/brute_force.md)."""

import math
from collections.abc import Iterator
from dataclasses import dataclass

from aim.fitness import SWITCH_TIME, evaluate
from aim.model import Vehicle, lane_queues


@dataclass(frozen=True)
class BruteForceResult:
    """Outcome of an exhaustive search.

    Attributes:
        best_code: The best lane-label code.
        best_fitness: Its fitness (lower is better).
        codes_evaluated: How many codes were tried.
    """

    best_code: str
    best_fitness: float
    codes_evaluated: int


def count_codes(vehicles: list[Vehicle]) -> int:
    """Return the number of valid codes: ``n! / (n_1! * n_2! * ...)``.

    Args:
        vehicles: Vehicles approaching the intersection; not modified.

    Returns:
        The number of distinct arrangements of the lane labels (``1`` for no
        car or a single lane).

    Raises:
        ValueError: If two vehicles share the same ``id``.
    """
    count = math.factorial(len(vehicles))
    for queue in lane_queues(vehicles).values():
        count //= math.factorial(len(queue))
    return count


def _codes(remaining: dict[str, int]) -> Iterator[str]:
    """Yield every code using the remaining label counts, in alphabetical order."""
    if not any(remaining.values()):
        yield ""
        return
    for label in sorted(remaining):
        if remaining[label]:
            rest = {**remaining, label: remaining[label] - 1}
            for tail in _codes(rest):
                yield label + tail


def brute_force(
    vehicles: list[Vehicle],
    objective: str = "clearing_time",
    switch_time: float = SWITCH_TIME,
    max_codes: int = 1_000_000,
) -> BruteForceResult:
    """Evaluate every valid code once and return the best one.

    Codes whose fitness is equal when rounded to 9 decimals are ties; the
    alphabetically smallest wins.

    Args:
        vehicles: Vehicles approaching the intersection; not modified.
        objective: Objective name, one of ``fitness.OBJECTIVES``.
        switch_time: Extra time (s) at each lane switch; finite and ``>= 0``.
        max_codes: Safety limit on the number of codes to try.

    Returns:
        The best code, its fitness and the number of codes evaluated.

    Raises:
        ValueError: If there are more than ``max_codes`` codes, if ``objective``
            or ``switch_time`` is invalid, or if two vehicles share an id.
    """
    total = count_codes(vehicles)
    if total > max_codes:
        raise ValueError(f"{total} codes to try, more than max_codes={max_codes}")

    labels = {lane: len(queue) for lane, queue in lane_queues(vehicles).items()}
    best_code = ""
    best_fitness = math.inf
    evaluated = 0
    for code in _codes(labels):
        fitness = evaluate(code, vehicles, objective, switch_time)
        evaluated += 1
        # Codes come in alphabetical order, so only a strict improvement replaces the best.
        if round(fitness, 9) < round(best_fitness, 9):
            best_code, best_fitness = code, fitness
    return BruteForceResult(best_code, best_fitness, evaluated)
