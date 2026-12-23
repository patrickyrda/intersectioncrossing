"""Tests for aim.mutation (specs/ga.md#mutations)."""

import dataclasses
import math
import random
from collections import Counter

import pytest

from aim.compatibility import vehicles_compatible
from aim.encoding import decode
from aim.model import LANES, MOVEMENTS, Vehicle
from aim.mutation import (
    MUTATION_NAMES,
    MutationWeights,
    directed_mutation,
    insertion_mutation,
    make_mutation,
    mini_group_mutation,
    swap_mutation,
)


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


class ScriptedRandom(random.Random):
    """Random stub returning fixed draws for spec examples."""

    def __init__(
        self,
        *,
        randint_val: int = 0,
        randrange_val: int = 0,
        choice_val: int = 0,
    ) -> None:
        super().__init__(0)
        self._randint_val = randint_val
        self._randrange_val = randrange_val
        self._choice_val = choice_val

    def randint(self, a: int, b: int) -> int:
        assert a <= self._randint_val <= b
        return self._randint_val

    def randrange(self, *args: object, **kwargs: object) -> int:
        return self._randrange_val

    def choice(self, seq: object) -> int:
        assert self._choice_val in seq  # type: ignore[operator]
        return self._choice_val


def _make_vehicle(vid: str, lane: str, movement: str = "straight", arrival: float = 0.0) -> Vehicle:
    return Vehicle(id=vid, lane=lane, movement=movement, arrival_time=arrival, crossing_time=2.0)


def _make_random_instance(
    rng: random.Random, num_lanes: int, length: int
) -> tuple[str, list[Vehicle]]:
    lanes = LANES[:num_lanes]
    code_chars = [rng.choice(lanes) for _ in range(length)]
    code = "".join(code_chars)
    counts: dict[str, int] = {}
    vehicles: list[Vehicle] = []
    for idx, lane in enumerate(code_chars):
        counts[lane] = counts.get(lane, 0) + 1
        vehicles.append(
            Vehicle(
                id=f"{lane}{counts[lane]}",
                lane=lane,
                movement=rng.choice(MOVEMENTS),
                arrival_time=float(idx),
                crossing_time=2.0,
            )
        )
    return code, vehicles


def test_mutation_names_order() -> None:
    """MUTATION_NAMES lists the four operators in spec order."""
    assert MUTATION_NAMES == ("swap", "insertion", "directed", "mini_group")


def test_insertion_mutation_spec_example() -> None:
    """Spec example: LLUR with i=3 and j=1 gives LRLU."""
    rng = ScriptedRandom(randrange_val=3, choice_val=1)
    assert insertion_mutation("LLUR", rng) == "LRLU"


def test_mini_group_mutation_spec_example() -> None:
    """Spec example: UULLR with k=2, start=2, dest=0 gives LLUUR."""
    rng = ScriptedRandom(randint_val=2, randrange_val=2, choice_val=0)
    assert mini_group_mutation("UULLR", rng) == "LLUUR"


def test_directed_mutation_spec_example_1() -> None:
    """Spec example 1: L1, U1, R1 straight turn LUR into LRU."""
    vehicles = [
        _make_vehicle("L1", "L", "straight", 0.0),
        _make_vehicle("U1", "U", "straight", 1.0),
        _make_vehicle("R1", "R", "straight", 2.0),
    ]
    assert directed_mutation("LUR", vehicles, random.Random(0)) == "LRU"


def test_directed_mutation_spec_example_2_blocked() -> None:
    """Spec example 2: R1 left blocks R2 straight; LURR is unchanged without using rng."""
    vehicles = [
        _make_vehicle("L1", "L", "straight", 0.0),
        _make_vehicle("U1", "U", "straight", 1.0),
        _make_vehicle("R1", "R", "left", 2.0),
        _make_vehicle("R2", "R", "straight", 3.0),
    ]
    rng = random.Random(42)
    state = rng.getstate()
    assert directed_mutation("LURR", vehicles, rng) == "LURR"
    assert rng.getstate() == state


def test_directed_mutation_stage1_unchanged_without_consuming_rng() -> None:
    """Stage-1 input (L and U straight) has no compatible pair and does not consume rng."""
    vehicles = [
        _make_vehicle("L1", "L", "straight", 0.0),
        _make_vehicle("U1", "U", "straight", 1.0),
        _make_vehicle("L2", "L", "straight", 2.0),
        _make_vehicle("U2", "U", "straight", 3.0),
    ]
    rng = random.Random(99)
    state = rng.getstate()
    assert directed_mutation("LULU", vehicles, rng) == "LULU"
    assert rng.getstate() == state


def test_directed_mutation_invalid_code_raises() -> None:
    """Invalid code for vehicles raises ValueError even when length < 3."""
    vehicles = [_make_vehicle("L1", "L", "straight", 0.0)]
    with pytest.raises(ValueError):
        directed_mutation("U", vehicles, random.Random(0))


def test_operators_random_inputs_invariants() -> None:
    """Across random instances (2-4 lanes, lengths 0-10), all operator guarantees hold."""
    instance_rng = random.Random(12345)
    for num_lanes in (2, 3, 4):
        for length in range(11):
            for trial in range(4):
                code, vehicles = _make_random_instance(instance_rng, num_lanes, length)
                seed = num_lanes * 100 + length * 10 + trial

                # swap_mutation
                swapped = swap_mutation(code, random.Random(seed))
                assert Counter(swapped) == Counter(code)

                # insertion_mutation
                ins_rng = random.Random(seed)
                ins_state = ins_rng.getstate()
                inserted = insertion_mutation(code, ins_rng)
                assert Counter(inserted) == Counter(code)
                if len(set(code)) >= 2:
                    assert inserted != code
                else:
                    assert inserted == code
                    assert ins_rng.getstate() == ins_state

                # mini_group_mutation
                mg_rng = random.Random(seed)
                mg_state = mg_rng.getstate()
                grouped = mini_group_mutation(code, mg_rng)
                assert Counter(grouped) == Counter(code)
                if len(code) >= 3 and len(set(code)) >= 2:
                    assert grouped != code
                else:
                    assert grouped == code
                    assert mg_rng.getstate() == mg_state

                # directed_mutation
                dir_rng = random.Random(seed)
                dir_state = dir_rng.getstate()
                directed = directed_mutation(code, vehicles, dir_rng)
                assert Counter(directed) == Counter(code)
                decoded = decode(directed, vehicles)
                assert len(decoded) == len(vehicles)
                if len(code) < 3:
                    assert directed == code
                    assert dir_rng.getstate() == dir_state
                elif directed != code:
                    first_diff = next(
                        k for k, (a, b) in enumerate(zip(code, directed, strict=True)) if a != b
                    )
                    assert first_diff >= 1
                    assert vehicles_compatible(decoded[first_diff - 1], decoded[first_diff])


@pytest.mark.parametrize("code", ["", "L", "LLL"])
def test_insertion_mutation_no_move_does_not_consume_rng(code: str) -> None:
    """insertion_mutation leaves empty or single-lane codes unchanged without using rng."""
    rng = random.Random(0)
    state = rng.getstate()
    assert insertion_mutation(code, rng) == code
    assert rng.getstate() == state


@pytest.mark.parametrize("code", ["", "L", "LU", "UL", "LLL", "LLLL"])
def test_mini_group_mutation_no_move_does_not_consume_rng(code: str) -> None:
    """mini_group_mutation leaves too-short or single-lane codes unchanged without using rng."""
    rng = random.Random(0)
    state = rng.getstate()
    assert mini_group_mutation(code, rng) == code
    assert rng.getstate() == state


def test_directed_mutation_no_move_short_and_single_lane() -> None:
    """directed_mutation returns unchanged without using rng for < 3 cars or single lane."""
    cases = [
        ("", []),
        ("L", [_make_vehicle("L1", "L", "straight", 0.0)]),
        (
            "LR",
            [
                _make_vehicle("L1", "L", "straight", 0.0),
                _make_vehicle("R1", "R", "straight", 1.0),
            ],
        ),
        (
            "LLL",
            [
                _make_vehicle("L1", "L", "straight", 0.0),
                _make_vehicle("L2", "L", "straight", 1.0),
                _make_vehicle("L3", "L", "straight", 2.0),
            ],
        ),
    ]
    for code, vehicles in cases:
        rng = random.Random(7)
        state = rng.getstate()
        assert directed_mutation(code, vehicles, rng) == code
        assert rng.getstate() == state


def test_mutation_weights_defaults_and_immutability() -> None:
    """MutationWeights defaults to 0.25 per field, is frozen, and converts via asdict."""
    weights = MutationWeights()
    assert weights.swap == 0.25
    assert weights.insertion == 0.25
    assert weights.directed == 0.25
    assert weights.mini_group == 0.25
    assert dataclasses.asdict(weights) == {
        "swap": 0.25,
        "insertion": 0.25,
        "directed": 0.25,
        "mini_group": 0.25,
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        weights.swap = 0.5  # type: ignore[misc]


@pytest.mark.parametrize("field_name", ["swap", "insertion", "directed", "mini_group"])
@pytest.mark.parametrize("bad_value", [-0.1, math.nan, math.inf, -math.inf, True])
def test_mutation_weights_invalid_field_raises(field_name: str, bad_value: object) -> None:
    """Negative, nan, inf or bool field raises ValueError naming that field."""
    kwargs = {"swap": 0.25, "insertion": 0.25, "directed": 0.25, "mini_group": 0.25}
    kwargs[field_name] = bad_value  # type: ignore[assignment]
    with pytest.raises(ValueError, match=field_name):
        MutationWeights(**kwargs)  # type: ignore[arg-type]


def test_mutation_weights_all_zeros_raises() -> None:
    """All-zero weights raise ValueError naming weights."""
    with pytest.raises(ValueError, match="weights"):
        MutationWeights(swap=0, insertion=0, directed=0, mini_group=0)


@pytest.mark.parametrize("bad_size", [1, 0, -2, True, False, 2.5])
def test_invalid_max_group_size_raises(bad_size: object) -> None:
    """Invalid max_group_size raises ValueError naming max_group_size in both functions."""
    with pytest.raises(ValueError, match="max_group_size"):
        mini_group_mutation("UULLR", random.Random(0), max_group_size=bad_size)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_group_size"):
        mini_group_mutation("", random.Random(0), max_group_size=bad_size)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_group_size"):
        make_mutation([], max_group_size=bad_size)  # type: ignore[arg-type]


def test_make_mutation_directed_only_matches_directed_mutation_and_copies_vehicles() -> None:
    """make_mutation with directed=1 matches directed_mutation after the picker draw."""
    vehicles = [
        _make_vehicle("L1", "L", "straight", 0.0),
        _make_vehicle("U1", "U", "straight", 1.0),
        _make_vehicle("R1", "R", "straight", 2.0),
        _make_vehicle("D1", "D", "straight", 3.0),
        _make_vehicle("L2", "L", "right", 4.0),
    ]
    code = "LURDL"
    weights = MutationWeights(swap=0, insertion=0, directed=1, mini_group=0)
    picker = make_mutation(vehicles, weights)

    snapshot_vehicles = list(vehicles)
    expected: list[str] = []
    for seed in range(20):
        res_picker = picker(code, random.Random(seed))
        rng2 = random.Random(seed)
        rng2.choices(MUTATION_NAMES, weights=(0, 0, 1, 0), k=1)
        res_direct = directed_mutation(code, snapshot_vehicles, rng2)
        assert res_picker == res_direct
        assert picker(code, random.Random(seed)) == res_picker
        expected.append(res_picker)

    # Mutating caller's vehicles list after make_mutation must not affect results.
    vehicles.clear()
    for seed in range(20):
        assert picker(code, random.Random(seed)) == expected[seed]


def test_make_mutation_default_and_other_single_operator_weights() -> None:
    """make_mutation supports default weights and each individual operator weight."""
    vehicles = [
        _make_vehicle("L1", "L", "straight", 0.0),
        _make_vehicle("U1", "U", "straight", 1.0),
        _make_vehicle("R1", "R", "straight", 2.0),
        _make_vehicle("D1", "D", "straight", 3.0),
    ]
    code = "LURD"

    default_picker = make_mutation(vehicles)
    for seed in range(20):
        assert Counter(default_picker(code, random.Random(seed))) == Counter(code)

    swap_picker = make_mutation(
        vehicles, MutationWeights(swap=1, insertion=0, directed=0, mini_group=0)
    )
    ins_picker = make_mutation(
        vehicles, MutationWeights(swap=0, insertion=1, directed=0, mini_group=0)
    )
    mg_picker = make_mutation(
        vehicles,
        MutationWeights(swap=0, insertion=0, directed=0, mini_group=1),
        max_group_size=2,
    )
    for seed in range(10):
        r1 = random.Random(seed)
        r1.choices(MUTATION_NAMES, weights=(1, 0, 0, 0), k=1)
        assert swap_picker(code, random.Random(seed)) == swap_mutation(code, r1)

        r2 = random.Random(seed)
        r2.choices(MUTATION_NAMES, weights=(0, 1, 0, 0), k=1)
        assert ins_picker(code, random.Random(seed)) == insertion_mutation(code, r2)

        r3 = random.Random(seed)
        r3.choices(MUTATION_NAMES, weights=(0, 0, 0, 1), k=1)
        assert mg_picker(code, random.Random(seed)) == mini_group_mutation(
            code, r3, max_group_size=2
        )
