"""Tests for aim.model: lane and movement labels, Vehicle and lane_queues (specs/model.md)."""

import dataclasses
import random
from collections import Counter

import pytest

from aim.model import LANES, MOVEMENTS, STAGE1_LANES, Vehicle, lane_queues


def make_vehicle(
    id: str = "L1",
    lane: str = "L",
    movement: str = "straight",
    arrival_time: float = 0.0,
    crossing_time: float = 2.0,
) -> Vehicle:
    """Build a vehicle with valid defaults, overriding only the given fields."""
    return Vehicle(
        id=id,
        lane=lane,
        movement=movement,
        arrival_time=arrival_time,
        crossing_time=crossing_time,
    )


# --- LANES and MOVEMENTS -----------------------------------------------------


def test_lanes_and_movements_are_stage_2_labels() -> None:
    """T27 AC1: Stage-2 LANES and MOVEMENTS; STAGE1_LANES is a subset; labels are unique."""
    assert STAGE1_LANES == ("L", "U")
    assert set(STAGE1_LANES) <= set(LANES)
    assert LANES == ("L", "R", "U", "D")
    assert MOVEMENTS == ("straight", "left", "right")
    assert len(set(LANES)) == len(LANES)
    assert all(len(lane) == 1 and lane.isascii() and lane.isupper() for lane in LANES)


# --- Vehicle -----------------------------------------------------------------


def test_vehicle_spec_example_holds_given_values() -> None:
    v = Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0)
    assert v.id == "L1"
    assert v.lane == "L"
    assert v.movement == "straight"
    assert v.arrival_time == 0.0
    assert v.crossing_time == 2.0


def test_vehicle_in_lane_u_is_accepted() -> None:
    v = make_vehicle(id="U3", lane="U", arrival_time=4.5, crossing_time=1.5)
    assert v.lane == "U"
    assert v.arrival_time == 4.5
    assert v.crossing_time == 1.5


@pytest.mark.parametrize("movement", MOVEMENTS)
@pytest.mark.parametrize("lane", LANES)
def test_vehicle_every_lane_and_movement_pair_is_accepted(lane: str, movement: str) -> None:
    """T27 AC2: every (lane, movement) pair in LANES x MOVEMENTS makes a valid Vehicle."""
    v = make_vehicle(id=f"{lane}1", lane=lane, movement=movement)
    assert (v.lane, v.movement) == (lane, movement)


def test_vehicle_is_frozen() -> None:
    v = Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        v.arrival_time = 5.0  # type: ignore[misc]
    assert v.arrival_time == 0.0


def test_empty_id_raises_naming_id() -> None:
    with pytest.raises(ValueError, match=r"\bid\b"):
        make_vehicle(id="")


@pytest.mark.parametrize("lane", ["", "l", "LU", "X"])
def test_unknown_lane_raises_naming_lane(lane: str) -> None:
    """T27 AC2: a label invalid at both stages raises ValueError naming lane."""
    with pytest.raises(ValueError, match="lane"):
        make_vehicle(lane=lane)


@pytest.mark.parametrize("movement", ["", "Straight", "uturn"])
def test_unknown_movement_raises_naming_movement(movement: str) -> None:
    """T27 AC2: a movement invalid at both stages raises ValueError naming movement."""
    with pytest.raises(ValueError, match="movement"):
        make_vehicle(movement=movement)


def test_negative_arrival_time_raises_naming_arrival_time() -> None:
    with pytest.raises(ValueError, match="arrival_time"):
        make_vehicle(arrival_time=-0.1)


def test_zero_arrival_time_is_accepted() -> None:
    assert make_vehicle(arrival_time=0.0).arrival_time == 0.0


@pytest.mark.parametrize("crossing_time", [0.0, -1.0])
def test_non_positive_crossing_time_raises_naming_crossing_time(crossing_time: float) -> None:
    with pytest.raises(ValueError, match="crossing_time"):
        make_vehicle(crossing_time=crossing_time)


@pytest.mark.parametrize("arrival_time", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_arrival_time_raises_naming_arrival_time(arrival_time: float) -> None:
    with pytest.raises(ValueError, match="arrival_time"):
        make_vehicle(arrival_time=arrival_time)


@pytest.mark.parametrize("crossing_time", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_crossing_time_raises_naming_crossing_time(crossing_time: float) -> None:
    with pytest.raises(ValueError, match="crossing_time"):
        make_vehicle(crossing_time=crossing_time)


def test_tiny_positive_crossing_time_is_accepted() -> None:
    assert make_vehicle(crossing_time=1e-9).crossing_time == 1e-9


# --- lane_queues -------------------------------------------------------------


def test_lane_queues_spec_example() -> None:
    u1 = make_vehicle(id="U1", lane="U", arrival_time=1.0)
    l2 = make_vehicle(id="L2", lane="L", arrival_time=3.0)
    l1 = make_vehicle(id="L1", lane="L", arrival_time=0.5)
    assert lane_queues([u1, l2, l1]) == {"L": [l1, l2], "U": [u1]}


def test_lane_queues_stage_2_worked_example() -> None:
    """T27 AC3: the spec's worked example, with keys in LANES order."""
    u1 = make_vehicle(id="U1", lane="U", movement="right", arrival_time=1.0)
    l2 = make_vehicle(id="L2", lane="L", movement="left", arrival_time=3.0)
    l1 = make_vehicle(id="L1", lane="L", movement="straight", arrival_time=0.5)
    r1 = make_vehicle(id="R1", lane="R", movement="straight", arrival_time=0.5)
    d1 = make_vehicle(id="D1", lane="D", movement="left", arrival_time=2.0)
    queues = lane_queues([u1, l2, l1, r1, d1])
    assert queues == {"L": [l1, l2], "R": [r1], "U": [u1], "D": [d1]}
    assert list(queues) == ["L", "R", "U", "D"]


def test_lane_queues_single_lane_has_no_empty_key() -> None:
    l1 = make_vehicle(id="L1", arrival_time=0.0)
    l2 = make_vehicle(id="L2", arrival_time=2.0)
    queues = lane_queues([l2, l1])
    assert queues == {"L": [l1, l2]}
    assert "U" not in queues


def test_lane_queues_empty_input_returns_empty_dict() -> None:
    assert lane_queues([]) == {}


def test_lane_queues_ties_broken_by_id_string_order() -> None:
    l2 = make_vehicle(id="L2", arrival_time=1.0)
    l10 = make_vehicle(id="L10", arrival_time=1.0)
    assert lane_queues([l2, l10]) == {"L": [l10, l2]}


def test_lane_queues_duplicate_ids_raise() -> None:
    first = make_vehicle(id="L1", arrival_time=0.0)
    second = make_vehicle(id="L1", arrival_time=1.0)
    with pytest.raises(ValueError):
        lane_queues([first, second])


def test_lane_queues_duplicate_ids_across_lanes_raise() -> None:
    first = make_vehicle(id="L1", lane="L")
    second = make_vehicle(id="L1", lane="U")
    with pytest.raises(ValueError):
        lane_queues([first, second])


def test_lane_queues_does_not_modify_input() -> None:
    vehicles = [
        make_vehicle(id="U1", lane="U", arrival_time=1.0),
        make_vehicle(id="L2", lane="L", arrival_time=3.0),
        make_vehicle(id="L1", lane="L", arrival_time=0.5),
    ]
    snapshot = list(vehicles)
    lane_queues(vehicles)
    assert len(vehicles) == len(snapshot)
    assert all(a is b for a, b in zip(vehicles, snapshot, strict=True))


def test_lane_queues_returns_fresh_lists() -> None:
    vehicles = [make_vehicle(id="L1")]
    queues = lane_queues(vehicles)
    queues["L"].append(make_vehicle(id="L2"))
    assert vehicles == [make_vehicle(id="L1")]


def random_vehicles(n: int, rng: random.Random) -> list[Vehicle]:
    """Draw ``n`` vehicles in all ``LANES`` with unique ids, using ``rng``."""
    counters = dict.fromkeys(LANES, 0)
    vehicles = []
    for _ in range(n):
        lane = rng.choice(LANES)
        counters[lane] += 1
        vehicles.append(
            make_vehicle(
                id=f"{lane}{counters[lane]}",
                lane=lane,
                arrival_time=round(rng.uniform(0.0, 10.0), 1),
                crossing_time=rng.uniform(1.0, 3.0),
            )
        )
    return vehicles


def test_lane_queues_no_overtaking_random_batch() -> None:
    vehicles = random_vehicles(20, random.Random(42))
    queues = lane_queues(vehicles)

    queued = [v for queue in queues.values() for v in queue]
    assert Counter(v.id for v in queued) == Counter(v.id for v in vehicles)
    assert len(queued) == len(vehicles)
    assert all(any(q is v for q in queued) for v in vehicles)

    for lane, queue in queues.items():
        assert lane in LANES
        assert queue, "no empty queue"
        assert all(v.lane == lane for v in queue)
        keys = [(v.arrival_time, v.id) for v in queue]
        assert keys == sorted(keys)
