"""Mutation operators on passing-order codes (specs/ga.md#mutations)."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from aim.compatibility import vehicles_compatible
from aim.encoding import decode
from aim.model import Vehicle

MUTATION_NAMES: tuple[str, ...] = ("swap", "insertion", "directed", "mini_group")


def _validate_max_group_size(max_group_size: int) -> None:
    """Ensure ``max_group_size`` is an ``int >= 2`` (rejecting ``bool``)."""
    if (
        isinstance(max_group_size, bool)
        or not isinstance(max_group_size, int)
        or max_group_size < 2
    ):
        raise ValueError(f"max_group_size must be an int >= 2, got {max_group_size!r}")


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


def insertion_mutation(code: str, rng: random.Random) -> str:
    """Remove one label and re-insert it at another position using ``rng``.

    If ``code`` has fewer than 2 distinct labels (empty or single-lane), it is
    returned unchanged without consuming ``rng``.

    Args:
        code: Lane-label code to mutate.
        rng: Random generator used for all draws.

    Returns:
        A code with the same label counts, strictly different from ``code``
        when ``code`` has at least 2 distinct labels.
    """
    if len(set(code)) < 2:
        return code
    i = rng.randrange(len(code))
    label = code[i]
    rest = code[:i] + code[i + 1 :]
    valid_targets = [j for j in range(len(code)) if rest[:j] + label + rest[j:] != code]
    j = rng.choice(valid_targets)
    return rest[:j] + label + rest[j:]


def directed_mutation(code: str, vehicles: list[Vehicle], rng: random.Random) -> str:
    """Move the first unblocked compatible car right after an anchor car.

    Decodes ``code`` against ``vehicles`` and collects candidate pairs ``(i, j)``
    with ``j > i + 1`` where ``order[j]`` is compatible with ``order[i]`` and no
    earlier car of ``order[j].lane`` sits in ``order[i + 1 : j]``. Picks one pair
    with ``rng`` and inserts ``code[j]`` at position ``i + 1``.

    If fewer than 3 vehicles exist or no candidate pair is found, returns ``code``
    unchanged without consuming ``rng``.

    Args:
        code: Lane-label code to mutate.
        vehicles: Vehicles corresponding to ``code``; not modified.
        rng: Random generator used for all draws.

    Returns:
        A valid code with the same label counts, strictly different from ``code``
        whenever at least one movable compatible pair exists.

    Raises:
        ValueError: If ``code`` is not valid for ``vehicles``.
    """
    order = decode(code, vehicles)
    if len(order) < 3:
        return code

    candidates: list[tuple[int, int]] = []
    for i in range(len(order) - 2):
        seen_lanes: set[str] = {order[i + 1].lane}
        for j in range(i + 2, len(order)):
            lane_j = order[j].lane
            if lane_j in seen_lanes:
                continue
            seen_lanes.add(lane_j)
            if vehicles_compatible(order[i], order[j]):
                candidates.append((i, j))
                break

    if not candidates:
        return code

    i, j = rng.choice(candidates)
    return code[: i + 1] + code[j] + code[i + 1 : j] + code[j + 1 :]


def mini_group_mutation(
    code: str,
    rng: random.Random,
    max_group_size: int = 3,
) -> str:
    """Move a contiguous mini-group of 2 to ``max_group_size`` labels intact.

    If ``len(code) < 3`` or ``code`` has fewer than 2 distinct labels, returns
    ``code`` unchanged without consuming ``rng``.

    Args:
        code: Lane-label code to mutate.
        rng: Random generator used for all draws.
        max_group_size: Maximum block length; must be an ``int >= 2`` (not ``bool``).

    Returns:
        A code with the same label counts, strictly different from ``code``
        when ``len(code) >= 3`` and ``len(set(code)) >= 2``.

    Raises:
        ValueError: If ``max_group_size`` is not an ``int >= 2`` (or is a ``bool``).
    """
    _validate_max_group_size(max_group_size)
    if len(code) < 3 or len(set(code)) < 2:
        return code

    hi = min(max_group_size, len(code) - 1)
    k = rng.randint(2, hi)
    start = rng.randrange(len(code) - k + 1)
    block = code[start : start + k]
    rest = code[:start] + code[start + k :]
    valid_dests = [d for d in range(len(rest) + 1) if rest[:d] + block + rest[d:] != code]
    dest = rng.choice(valid_dests)
    return rest[:dest] + block + rest[dest:]


@dataclass(frozen=True)
class MutationWeights:
    """Relative selection weights across the four mutation operators.

    Every field must be finite and ``>= 0.0``, and their sum must be ``> 0.0``.
    """

    swap: float = 0.25
    insertion: float = 0.25
    directed: float = 0.25
    mini_group: float = 0.25

    def __post_init__(self) -> None:
        """Validate every weight field and their total."""
        for name, value in (
            ("swap", self.swap),
            ("insertion", self.insertion),
            ("directed", self.directed),
            ("mini_group", self.mini_group),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        total = self.swap + self.insertion + self.directed + self.mini_group
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(f"weights must sum to a finite value > 0, got {total!r}")


def make_mutation(
    vehicles: list[Vehicle],
    weights: MutationWeights | None = None,
    max_group_size: int = 3,
) -> Callable[[str, random.Random], str]:
    """Build a weighted mutation picker compatible with ``MutationFn``.

    Args:
        vehicles: Vehicles used by ``directed_mutation``; copied on creation so
            later caller mutations do not affect the returned function.
        weights: Relative weights for each operator; ``None`` uses
            ``MutationWeights()``.
        max_group_size: Maximum block size passed to ``mini_group_mutation``;
            must be an ``int >= 2`` (not ``bool``).

    Returns:
        A mutation callable ``(code, rng) -> mutated_code``.

    Raises:
        ValueError: If ``max_group_size`` is invalid or ``weights`` is not a
            ``MutationWeights`` instance (or ``None``).
    """
    _validate_max_group_size(max_group_size)
    resolved_weights = MutationWeights() if weights is None else weights
    if not isinstance(resolved_weights, MutationWeights):
        raise ValueError(f"weights must be a MutationWeights instance or None, got {weights!r}")
    vehicles_copy = list(vehicles)
    weight_tuple = (
        resolved_weights.swap,
        resolved_weights.insertion,
        resolved_weights.directed,
        resolved_weights.mini_group,
    )

    def mutate(code: str, rng: random.Random) -> str:
        choice = rng.choices(MUTATION_NAMES, weights=weight_tuple, k=1)[0]
        if choice == "swap":
            return swap_mutation(code, rng)
        if choice == "insertion":
            return insertion_mutation(code, rng)
        if choice == "directed":
            return directed_mutation(code, vehicles_copy, rng)
        return mini_group_mutation(code, rng, max_group_size=max_group_size)

    return mutate
