"""Tests for src/aim/crossover.py."""

import random
from collections import Counter

import pytest

from aim.crossover import order_crossover, order_crossover_slice


def test_slice_spec_example() -> None:
    """Spec example gives ULLUL."""
    assert order_crossover_slice("LLLUU", "UULLL", 1, 3) == "ULLUL"


@pytest.mark.parametrize(
    ("p1", "p2", "start", "end"),
    [
        ("LLU", "LUU", 0, 1),
        ("LLU", "ULL", -1, 1),
        ("LLU", "ULL", 2, 1),
        ("LLU", "ULL", 0, 4),
    ],
)
def test_slice_invalid_raises(p1: str, p2: str, start: int, end: int) -> None:
    """Different counts or bad bounds raise ValueError."""
    with pytest.raises(ValueError):
        order_crossover_slice(p1, p2, start, end)


@pytest.mark.parametrize("seed", range(10))
def test_order_crossover_keeps_counts_and_is_reproducible(seed: int) -> None:
    """Child has parents' label counts; same seed gives same child."""
    p1 = "LRUDLL"
    p2 = "".join(random.Random(seed).sample(p1, len(p1)))
    child = order_crossover(p1, p2, random.Random(seed))
    assert Counter(child) == Counter(p1)
    assert child == order_crossover(p1, p2, random.Random(seed))


@pytest.mark.parametrize("code", ["", "L"])
def test_order_crossover_short_returns_parent1(code: str) -> None:
    """Codes shorter than 2 return parent1."""
    assert order_crossover(code, code, random.Random(0)) == code


def test_slice_full_and_empty() -> None:
    """Full slice keeps parent1; empty slice rebuilds parent2."""
    assert order_crossover_slice("LLU", "ULL", 0, 3) == "LLU"
    assert order_crossover_slice("LLU", "ULL", 1, 1) == "ULL"
