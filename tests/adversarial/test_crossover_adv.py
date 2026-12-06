"""Adversarial tests for src/aim/crossover.py (verifier)."""

import itertools
import random
from collections import Counter

import pytest

from aim.crossover import order_crossover, order_crossover_slice


def _ref(p1: str, p2: str, s: int, e: int) -> str:
    """Independent reference implementation of the spec."""
    need = Counter(p1[:s] + p1[e:])
    out = list(p1)
    fill = []
    for c in p2:
        if need[c] > 0:
            need[c] -= 1
            fill.append(c)
    k = 0
    for i in range(len(p1)):
        if not s <= i < e:
            out[i] = fill[k]
            k += 1
    return "".join(out)


def test_slice_matches_reference_exhaustive() -> None:
    """Risk: wrong fill rule; all permutations of a multiset, all slices."""
    base = "LLRUD"
    perms = sorted(set(itertools.permutations(base)))[:40]
    for a in perms[::7]:
        for b in perms[::5]:
            p1, p2 = "".join(a), "".join(b)
            for s in range(len(p1) + 1):
                for e in range(s, len(p1) + 1):
                    assert order_crossover_slice(p1, p2, s, e) == _ref(p1, p2, s, e)


def test_kept_slice_and_counts_preserved() -> None:
    """Risk: kept slice moved or label counts broken."""
    rng = random.Random(1)
    for _ in range(20):
        p1 = "".join(rng.choice("LRUD") for _ in range(8))
        p2 = "".join(rng.sample(p1, len(p1)))
        s = rng.randint(0, 8)
        e = rng.randint(s, 8)
        c = order_crossover_slice(p1, p2, s, e)
        assert c[s:e] == p1[s:e]
        assert Counter(c) == Counter(p1)


def test_order_crossover_uses_spec_rng_draw() -> None:
    """Risk: not using sorted(rng.sample(range(n+1), 2)) as the spec says."""
    for seed in range(20):
        p1, p2 = "LRUDLLRU", "UULLRRDL"
        s, e = sorted(random.Random(seed).sample(range(len(p1) + 1), 2))
        assert order_crossover(p1, p2, random.Random(seed)) == _ref(p1, p2, s, e)


def test_does_not_touch_global_random() -> None:
    """Risk: use of the global random module."""
    random.seed(123)
    expected = random.random()
    random.seed(123)
    order_crossover("LRUDLL", "DLLRUL", random.Random(5))
    assert random.random() == expected


def test_short_code_returns_parent1_even_if_parent2_differs() -> None:
    """Risk: short-code branch touching parent2 / consuming rng."""
    rng = random.Random(3)
    state = rng.getstate()
    assert order_crossover("L", "U", rng) == "L"
    assert order_crossover("", "", rng) == ""
    assert rng.getstate() == state


def test_two_char_code_and_single_lane() -> None:
    """Risk: off-by-one with minimal length and one-lane codes."""
    for seed in range(20):
        assert Counter(order_crossover("LU", "UL", random.Random(seed))) == Counter("LU")
        assert order_crossover("LLLL", "LLLL", random.Random(seed)) == "LLLL"


def test_same_length_different_counts_raises() -> None:
    """Risk: only length compared instead of label counts."""
    with pytest.raises(ValueError):
        order_crossover_slice("LLU", "LUU", 0, 3)
    with pytest.raises(ValueError):
        order_crossover_slice("LL", "LLL", 0, 1)


def test_bounds_validated_on_empty_and_edges() -> None:
    """Risk: bad bounds accepted on empty / boundary inputs."""
    assert order_crossover_slice("", "", 0, 0) == ""
    with pytest.raises(ValueError):
        order_crossover_slice("", "", 0, 1)
    with pytest.raises(ValueError):
        order_crossover_slice("LU", "UL", 3, 3)
    with pytest.raises(ValueError):
        order_crossover_slice("LU", "UL", -1, 0)
