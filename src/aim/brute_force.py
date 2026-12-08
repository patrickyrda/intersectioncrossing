"""Brute force: the exact passing-order solver (specs/brute_force.md)."""

import math
from collections.abc import Iterator
from dataclasses import dataclass

from aim.fitness import SWITCH_TIME, evaluate
from aim.model import Vehicle, lane_queues


@dataclass(frozen=True)
class BruteForceResult:
    """Outcome of a brute-force search.

    Attributes:
        best_code: The best code.
        best_fitness: Its fitness.
        codes_evaluated: How many codes were tried.
    """

    best_code: str
    best_fitness: float
    codes_evaluated: int


def count_codes(vehicles: list[Vehicle]) -> int:
    """Return the number of valid codes for ``vehicles``: ``n! / (n_1! * n_2! * ...)``.

    Raises:
        ValueError: If two vehicles share the same ``id``.
    """
    count = math.factorial(len(vehicles))
    for queue in lane_queues(vehicles).values():
        count //= math.factorial(len(queue))
    return count


def _codes(lane_sizes: dict[str, int]) -> Iterator[str]:
    """Yield every code with these label counts once, in alphabetical order."""
    length = sum(lane_sizes.values())
    stack: list[tuple[str, dict[str, int]]] = [("", lane_sizes)]
    while stack:
        prefix, left = stack.pop()
        if len(prefix) == length:
            yield prefix
            continue
        # Pushed in reverse so that the smallest label is popped first.
        for label in sorted(left, reverse=True):
            if left[label] > 0:
                stack.append((prefix + label, {**left, label: left[label] - 1}))


def brute_force(
    vehicles: list[Vehicle],
    objective: str = "clearing_time",
    switch_time: float = SWITCH_TIME,
    max_codes: int = 1_000_000,
) -> BruteForceResult:
    """Evaluate every valid code once and return the best one.

    Among codes with the same fitness (rounded to 9 decimals), the
    alphabetically smallest wins.

    Args:
        vehicles: Vehicles approaching the intersection; not modified.
        objective: Objective name accepted by ``evaluate``.
        switch_time: Extra time (s) at each lane switch; finite and ``>= 0``.
        max_codes: Largest number of codes the search is allowed to try.

    Returns:
        The best code, its fitness and the number of codes evaluated.

    Raises:
        ValueError: If there are more than ``max_codes`` codes, two vehicles
            share an id, or ``objective`` or ``switch_time`` is invalid.
    """
    total = count_codes(vehicles)
    if total > max_codes:
        raise ValueError(f"{total} codes to evaluate, more than max_codes={max_codes}")

    lane_sizes = {lane: len(queue) for lane, queue in lane_queues(vehicles).items()}
    best_code = ""
    best_fitness = math.inf
    evaluated = 0
    for code in _codes(lane_sizes):
        fitness = evaluate(code, vehicles, objective, switch_time)
        evaluated += 1
        # Codes come in alphabetical order, so only a strictly better one replaces the best.
        if round(fitness, 9) < round(best_fitness, 9):
            best_code, best_fitness = code, fitness
    return BruteForceResult(best_code, best_fitness, evaluated)
