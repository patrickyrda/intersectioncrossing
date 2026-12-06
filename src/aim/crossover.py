"""Crossover operators on passing-order codes (see specs/ga.md#crossover)."""

from __future__ import annotations

import random
from collections import Counter


def order_crossover_slice(parent1: str, parent2: str, start: int, end: int) -> str:
    """Keep parent1[start:end], fill the other positions from parent2 in order.

    Raises ValueError if label counts differ or the slice bounds are invalid.
    """
    if Counter(parent1) != Counter(parent2):
        raise ValueError("parents must have the same label counts")
    if not 0 <= start <= end <= len(parent1):
        raise ValueError("require 0 <= start <= end <= len(parent1)")
    remaining = Counter(parent1)
    remaining.subtract(Counter(parent1[start:end]))
    filler: list[str] = []
    for label in parent2:
        if remaining[label] > 0:
            remaining[label] -= 1
            filler.append(label)
    it = iter(filler)
    return "".join(parent1[i] if start <= i < end else next(it) for i in range(len(parent1)))


def order_crossover(parent1: str, parent2: str, rng: random.Random) -> str:
    """Order crossover with a random slice drawn from rng."""
    if len(parent1) < 2:
        return parent1
    start, end = sorted(rng.sample(range(len(parent1) + 1), 2))
    return order_crossover_slice(parent1, parent2, start, end)
