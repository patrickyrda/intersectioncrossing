"""Adversarial tests for aim.model (specs/model.md#lanes, #vehicle, #lane-order).

Written by the verifier for issue #1. Every expectation below comes from the spec.
"""

import dataclasses
import random
import sys
import typing

import pytest

from aim.model import LANES, MOVEMENTS, Vehicle, lane_queues

FIELDS = ("id", "lane", "movement", "arrival_time", "crossing_time")


def vehicle(
    id: str = "L1",
    lane: str = "L",
    movement: str = "straight",
    arrival_time: float = 0.0,
    crossing_time: float = 2.0,
) -> Vehicle:
    """Build a valid vehicle, overriding only the given fields."""
    return Vehicle(
        id=id,
        lane=lane,
        movement=movement,
        arrival_time=arrival_time,
        crossing_time=crossing_time,
    )


def random_batch(rng: random.Random, max_cars: int = 30) -> list[Vehicle]:
    """Draw 0..max_cars vehicles with unique ids, many arrival-time ties, any input order."""
    n = rng.randint(0, max_cars)
    numbers = rng.sample(range(1, 1000), n)  # unique, so ids are unique across lanes
    grid = [0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 7.25]
    batch = []
    for number in numbers:
        lane = rng.choice(LANES)
        arrival = rng.choice(grid) if rng.random() < 0.6 else rng.uniform(0.0, 10.0)
        batch.append(
            vehicle(
                id=f"{lane}{number}",
                lane=lane,
                arrival_time=arrival,
                crossing_time=rng.uniform(0.5, 4.0),
            )
        )
    return batch


def expected_queues(batch: list[Vehicle]) -> dict[str, list[Vehicle]]:
    """Reference implementation written straight from specs/model.md#lane-order."""
    result: dict[str, list[Vehicle]] = {}
    for lane in {v.lane for v in batch}:
        members = [v for v in batch if v.lane == lane]
        result[lane] = sorted(members, key=lambda v: (v.arrival_time, v.id))
    return result


# --- Vehicle structure ---------------------------------------------------------


def test_vehicle_is_dataclass_with_spec_fields_and_types() -> None:
    assert dataclasses.is_dataclass(Vehicle)
    assert {f.name for f in dataclasses.fields(Vehicle)} == set(FIELDS)
    assert typing.get_type_hints(Vehicle) == {
        "id": str,
        "lane": str,
        "movement": str,
        "arrival_time": float,
        "crossing_time": float,
    }


@pytest.mark.parametrize("field", FIELDS)
def test_vehicle_every_field_is_frozen_on_assignment(field: str) -> None:
    v = vehicle()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(v, field, "x")


@pytest.mark.parametrize("field", FIELDS)
def test_vehicle_every_field_is_frozen_on_delete(field: str) -> None:
    v = vehicle()
    with pytest.raises(dataclasses.FrozenInstanceError):
        delattr(v, field)


@pytest.mark.parametrize("lane", LANES)
def test_vehicle_accepted_in_every_stage_1_lane(lane: str) -> None:
    assert vehicle(id=f"{lane}1", lane=lane).lane == lane


def test_vehicle_id_unrelated_to_lane_is_accepted() -> None:
    # The only rule on id is "not empty"; it does not have to start with the lane label.
    v = vehicle(id="car-7", lane="U")
    assert v.id == "car-7"
    assert v.lane == "U"


# --- Vehicle validation edge cases ------------------------------------------------


@pytest.mark.parametrize("lane", ["X", " L", "L ", "u"])
def test_vehicle_unknown_lane_raises_naming_lane(lane: str) -> None:
    with pytest.raises(ValueError, match="lane"):
        vehicle(lane=lane)


@pytest.mark.parametrize("movement", ["straight ", "STRAIGHT", "u-turn"])
def test_vehicle_unknown_movement_raises_naming_movement(movement: str) -> None:
    with pytest.raises(ValueError, match="movement"):
        vehicle(movement=movement)


def test_vehicle_negative_zero_arrival_time_is_accepted() -> None:
    # -0.0 is finite and -0.0 >= 0 holds.
    assert vehicle(arrival_time=-0.0).arrival_time == 0.0


def test_vehicle_smallest_negative_arrival_time_raises() -> None:
    with pytest.raises(ValueError, match="arrival_time"):
        vehicle(arrival_time=-5e-324)


def test_vehicle_negative_infinity_arrival_time_raises() -> None:
    with pytest.raises(ValueError, match="arrival_time"):
        vehicle(arrival_time=float("-inf"))


def test_vehicle_largest_finite_times_are_accepted() -> None:
    v = vehicle(arrival_time=sys.float_info.max, crossing_time=sys.float_info.max)
    assert v.arrival_time == sys.float_info.max
    assert v.crossing_time == sys.float_info.max


def test_vehicle_smallest_positive_crossing_time_is_accepted() -> None:
    assert vehicle(crossing_time=5e-324).crossing_time == 5e-324


def test_vehicle_negative_zero_crossing_time_raises() -> None:
    with pytest.raises(ValueError, match="crossing_time"):
        vehicle(crossing_time=-0.0)


def test_vehicle_nan_crossing_time_message_names_crossing_time_not_arrival() -> None:
    # Valid arrival_time, invalid crossing_time: the error must be about crossing_time.
    with pytest.raises(ValueError, match="crossing_time"):
        vehicle(arrival_time=3.0, crossing_time=float("nan"))


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("id", ""),
        ("lane", "X"),
        ("movement", "uturn"),
        ("arrival_time", -1.0),
        ("arrival_time", float("nan")),
        ("crossing_time", 0.0),
        ("crossing_time", float("inf")),
    ],
)
def test_vehicle_replace_with_invalid_value_raises_naming_field(field: str, bad: object) -> None:
    # dataclasses.replace creates a new vehicle, so validation must run again.
    original = vehicle()
    pattern = r"\bid\b" if field == "id" else field
    with pytest.raises(ValueError, match=pattern):
        dataclasses.replace(original, **{field: bad})
    assert original == vehicle()


def test_vehicle_replace_with_valid_value_leaves_original_unchanged() -> None:
    original = vehicle(arrival_time=1.0)
    moved = dataclasses.replace(original, arrival_time=4.0)
    assert moved.arrival_time == 4.0
    assert original.arrival_time == 1.0


# --- lane_queues edge cases --------------------------------------------------------


def test_lane_queues_one_car_in_lane_u() -> None:
    u = vehicle(id="U1", lane="U", arrival_time=3.0)
    assert lane_queues([u]) == {"U": [u]}


def test_lane_queues_all_cars_in_lane_u_only_key_is_u() -> None:
    cars = [vehicle(id=f"U{k}", lane="U", arrival_time=float(5 - k)) for k in range(1, 5)]
    queues = lane_queues(cars)
    assert list(queues) == ["U"]
    assert queues["U"] == list(reversed(cars))


def test_lane_queues_groups_by_lane_field_not_id_prefix() -> None:
    # A car named "L5" that is in lane U belongs to the U queue.
    odd = vehicle(id="L5", lane="U", arrival_time=0.0)
    normal = vehicle(id="L1", lane="L", arrival_time=1.0)
    assert lane_queues([odd, normal]) == {"L": [normal], "U": [odd]}


def test_lane_queues_many_ties_use_string_order_of_ids() -> None:
    ids = ["L3", "L20", "L1", "L2", "L10"]
    cars = [vehicle(id=i, arrival_time=1.0) for i in ids]
    queues = lane_queues(cars)
    assert [v.id for v in queues["L"]] == ["L1", "L10", "L2", "L20", "L3"]


def test_lane_queues_tie_break_is_case_sensitive_string_order() -> None:
    lower = vehicle(id="a", arrival_time=2.0)
    upper = vehicle(id="B", arrival_time=2.0)
    # "B" < "a" in string order.
    assert lane_queues([lower, upper]) == {"L": [upper, lower]}


def test_lane_queues_arrival_time_wins_over_id() -> None:
    # Earlier arrival goes first even when its id is larger in string order.
    late = vehicle(id="L1", arrival_time=2.0)
    early = vehicle(id="L9", arrival_time=1.0)
    assert lane_queues([late, early]) == {"L": [early, late]}


def test_lane_queues_negative_zero_and_zero_arrival_are_a_tie() -> None:
    a = vehicle(id="L1", arrival_time=0.0)
    b = vehicle(id="L2", arrival_time=-0.0)
    assert [v.id for v in lane_queues([b, a])["L"]] == ["L1", "L2"]
    assert [v.id for v in lane_queues([a, b])["L"]] == ["L1", "L2"]


def test_lane_queues_same_object_twice_raises() -> None:
    v = vehicle(id="L1")
    with pytest.raises(ValueError):
        lane_queues([v, v])


def test_lane_queues_identical_vehicles_with_same_id_raise() -> None:
    with pytest.raises(ValueError):
        lane_queues([vehicle(id="U1", lane="U"), vehicle(id="U1", lane="U")])


def test_lane_queues_duplicate_far_apart_in_input_raises() -> None:
    cars = [vehicle(id=f"L{k}", arrival_time=float(k)) for k in range(10)]
    cars.append(vehicle(id="L0", lane="U", arrival_time=50.0))
    with pytest.raises(ValueError):
        lane_queues(cars)


def test_lane_queues_values_are_lists() -> None:
    queues = lane_queues([vehicle(id="L1"), vehicle(id="U1", lane="U")])
    assert all(isinstance(q, list) for q in queues.values())


# --- lane_queues invariants on random batches -----------------------------------


@pytest.mark.parametrize("seed", range(50))
def test_lane_queues_matches_spec_reference(seed: int) -> None:
    batch = random_batch(random.Random(seed))
    queues = lane_queues(batch)
    assert queues == expected_queues(batch)


@pytest.mark.parametrize("seed", range(50))
def test_lane_queues_every_car_exactly_once_no_empty_queue(seed: int) -> None:
    batch = random_batch(random.Random(seed))
    queues = lane_queues(batch)

    assert set(queues) == {v.lane for v in batch}
    assert set(queues) <= set(LANES)
    queued = [v for q in queues.values() for v in q]
    assert len(queued) == len(batch)
    assert {id(v) for v in queued} == {id(v) for v in batch}
    for lane, q in queues.items():
        assert q, "no empty queue"
        assert all(v.lane == lane for v in q)


@pytest.mark.parametrize("seed", range(50))
def test_lane_queues_no_overtaking_strict_order(seed: int) -> None:
    batch = random_batch(random.Random(seed))
    for q in lane_queues(batch).values():
        for ahead, behind in zip(q, q[1:], strict=False):
            assert ahead.arrival_time <= behind.arrival_time
            if ahead.arrival_time == behind.arrival_time:
                assert ahead.id < behind.id


@pytest.mark.parametrize("first", MOVEMENTS)
@pytest.mark.parametrize("second", MOVEMENTS)
def test_lane_queues_movement_never_changes_lane_order(first: str, second: str) -> None:
    """Risk (T27): with several movements, a car overtakes because of its movement.

    In every lane, the order must stay (arrival_time, id) for a later arrival and for a
    tie, whatever the movements (specs/model.md#lane-order), with keys in LANES order.
    """
    expected = {
        lane: [
            vehicle(id=f"{lane}1", lane=lane, movement=first, arrival_time=1.0),
            vehicle(id=f"{lane}2", lane=lane, movement=second, arrival_time=1.0),
            vehicle(id=f"{lane}0", lane=lane, movement=first, arrival_time=2.0),
        ]
        for lane in LANES
    }
    batch = [v for queue in expected.values() for v in queue]
    queues = lane_queues(batch[::-1])
    assert queues == expected
    assert list(queues) == list(LANES)


@pytest.mark.parametrize("seed", range(50))
def test_lane_queues_independent_of_input_order(seed: int) -> None:
    rng = random.Random(seed)
    batch = random_batch(rng)
    shuffled = list(batch)
    rng.shuffle(shuffled)
    first = lane_queues(batch)
    second = lane_queues(shuffled)
    assert first.keys() == second.keys()
    for lane in first:
        assert [id(v) for v in first[lane]] == [id(v) for v in second[lane]]


@pytest.mark.parametrize("seed", range(50))
def test_lane_queues_input_unchanged(seed: int) -> None:
    batch = random_batch(random.Random(seed))
    snapshot = list(batch)
    lane_queues(batch)
    assert len(batch) == len(snapshot)
    assert all(a is b for a, b in zip(batch, snapshot, strict=True))


@pytest.mark.parametrize("seed", range(30))
def test_lane_queues_random_duplicate_raises_and_keeps_input(seed: int) -> None:
    rng = random.Random(seed)
    batch = random_batch(rng)
    while not batch:
        batch = random_batch(rng)
    original = rng.choice(batch)
    clone = vehicle(
        id=original.id,
        lane=rng.choice(LANES),
        arrival_time=rng.uniform(0.0, 10.0),
        crossing_time=1.0,
    )
    batch.insert(rng.randint(0, len(batch)), clone)
    snapshot = list(batch)
    with pytest.raises(ValueError):
        lane_queues(batch)
    assert all(a is b for a, b in zip(batch, snapshot, strict=True))
