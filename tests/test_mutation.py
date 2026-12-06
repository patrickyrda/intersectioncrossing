"""Tests for aim.mutation (specs/ga.md#mutations)."""

import random
from collections import Counter

import pytest

from aim.mutation import swap_mutation


class StubRandom(random.Random):
    """Random stub whose randrange returns 1 and choice returns 2."""

    def randrange(self, *args: object, **kwargs: object) -> int:
        """Return fixed position 1."""
        return 1

    def choice(self, seq: object) -> int:
        """Return fixed position 2."""
        return 2


def test_swap_mutation_stub_example() -> None:
    """Spec example: randrange=1 and choice=2 turn LLUL into LULL."""
    assert swap_mutation("LLUL", StubRandom()) == "LULL"


@pytest.mark.parametrize("code", ["LU", "LLUL", "LRUDLL", "UUULLL"])
def test_swap_mutation_preserves_counts_and_changes_two_positions(code: str) -> None:
    """Codes with >= 2 labels keep label counts and swap exactly 2 positions."""
    for seed in range(20):
        mutated = swap_mutation(code, random.Random(seed))
        assert Counter(mutated) == Counter(code)
        diffs = [k for k, (a, b) in enumerate(zip(code, mutated, strict=True)) if a != b]
        assert len(diffs) == 2
        i, j = diffs
        assert mutated[i] == code[j] and mutated[j] == code[i]


@pytest.mark.parametrize("code", ["", "L", "LLL"])
def test_swap_mutation_fewer_than_two_labels_unchanged(code: str) -> None:
    """Codes with fewer than 2 distinct labels are returned unchanged without using rng."""
    rng = random.Random(0)
    state = rng.getstate()
    assert swap_mutation(code, rng) == code
    assert rng.getstate() == state


def test_swap_mutation_reproducible_and_leaves_global_random_untouched() -> None:
    """Same code and seed give the same output without touching global random state."""
    code = "LRUDLL"
    random.seed(123)
    expected_state = random.getstate()

    first = swap_mutation(code, random.Random(7))
    second = swap_mutation(code, random.Random(7))

    assert first == second
    assert random.getstate() == expected_state


def test_swap_mutation_two_char_code_always_flips() -> None:
    """A 2-character code with distinct labels always flips to the reverse."""
    for seed in range(10):
        assert swap_mutation("LU", random.Random(seed)) == "UL"
