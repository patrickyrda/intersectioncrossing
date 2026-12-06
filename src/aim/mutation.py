"""Mutation operators on passing-order codes (specs/ga.md#mutations)."""

import random


def swap_mutation(code: str, rng: random.Random) -> str:
    """Swap two positions with different lane labels using ``rng``.

    If ``code`` has fewer than 2 distinct labels (empty or single-lane), it is
    returned unchanged without consuming ``rng``.

    Args:
        code: Lane-label code to mutate.
        rng: Random generator used for all draws.

    Returns:
        A code with the same label counts, differing in 2 positions when
        ``code`` has at least 2 distinct labels.
    """
    if len(set(code)) < 2:
        return code
    i = rng.randrange(len(code))
    other_positions = [k for k, label in enumerate(code) if label != code[i]]
    j = rng.choice(other_positions)
    chars = list(code)
    chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)
