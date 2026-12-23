"""Tests for aim.generator (specs/dataset.md#instance-generator)."""

import random

import pytest

from aim import generator, model
from aim.generator import generate_batch
from aim.model import STAGE1_LANES, Vehicle


def test_generator_reads_stage1_lanes_from_model() -> None:
    """The generator uses the model's STAGE1_LANES and LANES."""
    assert generator.LANES is model.LANES
    assert generator.STAGE1_LANES is model.STAGE1_LANES


def test_generate_batch_spec_example() -> None:
    """Spec example: generate_batch(5, seed=1) matches the exact cars and times."""
    expected = [
        Vehicle("L1", "L", "straight", 0.36, 2.0),
        Vehicle("U1", "U", "straight", 1.10, 2.0),
        Vehicle("U2", "U", "straight", 4.67, 2.0),
        Vehicle("L2", "L", "straight", 7.31, 2.0),
        Vehicle("L3", "L", "straight", 7.56, 2.0),
    ]
    assert generate_batch(5, seed=1) == expected


@pytest.mark.parametrize(
    ("n_cars", "seed"),
    [(1, 0), (5, 2), (12, 7), (30, 42), *((200, seed) for seed in range(10))],
)
def test_generate_batch_structural_properties(n_cars: int, seed: int) -> None:
    """Batch has n_cars unique cars, lanes in STAGE1_LANES, and increasing times per lane."""
    batch = generate_batch(n_cars, seed=seed)
    assert len(batch) == n_cars
    assert len({v.id for v in batch}) == n_cars
    assert all(v.lane in STAGE1_LANES for v in batch)
    assert all(v.movement == "straight" for v in batch)
    assert all(v.arrival_time >= 0 for v in batch)
    assert [v.arrival_time for v in batch] == sorted(v.arrival_time for v in batch)

    for lane in STAGE1_LANES:
        lane_cars = [v for v in batch if v.lane == lane]
        assert [v.id for v in lane_cars] == [f"{lane}{i}" for i in range(1, len(lane_cars) + 1)]
        for prev, cur in zip(lane_cars, lane_cars[1:], strict=False):
            assert prev.arrival_time < cur.arrival_time


def test_generate_batch_reproducible_and_empty() -> None:
    """Same arguments give identical batches; n_cars=0 returns an empty list."""
    assert generate_batch(0, seed=0) == []
    assert generate_batch(10, seed=9, arrival_rate=0.3, crossing_time=1.5) == generate_batch(
        10, seed=9, arrival_rate=0.3, crossing_time=1.5
    )


def test_generate_batch_average_gap_matches_arrival_rate() -> None:
    """Over 5000 cars, the mean per-lane inter-arrival gap is close to 1 / arrival_rate."""
    rate = 0.2
    batch = generate_batch(5000, seed=0, arrival_rate=rate)
    for lane in STAGE1_LANES:
        times = [v.arrival_time for v in batch if v.lane == lane]
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        assert sum(gaps) / len(gaps) == pytest.approx(1.0 / rate, rel=0.1)


@pytest.mark.parametrize(
    ("n_cars", "arrival_rate", "crossing_time", "param"),
    [
        (-1, 0.2, 2.0, "n_cars"),
        (5, 0.0, 2.0, "arrival_rate"),
        (5, -0.2, 2.0, "arrival_rate"),
        (5, float("nan"), 2.0, "arrival_rate"),
        (5, float("inf"), 2.0, "arrival_rate"),
        (5, 0.2, 0.0, "crossing_time"),
        (5, 0.2, -1.0, "crossing_time"),
        (5, 0.2, float("nan"), "crossing_time"),
        (5, 0.2, float("inf"), "crossing_time"),
        (0, -1.0, 2.0, "arrival_rate"),
        (0, 0.2, 0.0, "crossing_time"),
    ],
)
def test_generate_batch_invalid_args_raise(
    n_cars: int,
    arrival_rate: float,
    crossing_time: float,
    param: str,
) -> None:
    """Invalid parameters raise ValueError naming the faulty parameter."""
    with pytest.raises(ValueError, match=param):
        generate_batch(n_cars, seed=0, arrival_rate=arrival_rate, crossing_time=crossing_time)


def test_generate_batch_high_rate_rounding_collisions() -> None:
    """High arrival_rate still keeps strict per-lane increase and arrival order."""
    batch = generate_batch(100, seed=3, arrival_rate=500.0, crossing_time=1.5)
    assert len(batch) == 100
    assert all(v.crossing_time == 1.5 for v in batch)
    assert [v.arrival_time for v in batch] == sorted(v.arrival_time for v in batch)
    for lane in STAGE1_LANES:
        times = [v.arrival_time for v in batch if v.lane == lane]
        assert all(a < b for a, b in zip(times, times[1:], strict=False))


def test_generate_batch_does_not_touch_global_random() -> None:
    """Generating a batch does not modify the global random state."""
    random.seed(123)
    expected_state = random.getstate()
    generate_batch(20, seed=5)
    assert random.getstate() == expected_state


def test_generate_batch_two_way_example_and_weights() -> None:
    """Criterion 1: exact two-way spec example; with straight=0 and right=0, all cars turn left."""
    expected = [
        Vehicle("L1", "L", "straight", 0.18, 2.0),
        Vehicle("D1", "D", "left", 1.04, 2.0),
        Vehicle("R1", "R", "straight", 1.63, 2.0),
        Vehicle("D2", "D", "left", 1.67, 2.0),
        Vehicle("L2", "L", "right", 3.46, 2.0),
    ]
    assert generate_batch(5, seed=1, two_way=True) == expected
    only_left = generate_batch(50, seed=1, two_way=True, straight=0, right=0)
    assert {v.movement for v in only_left} == {"left"}


@pytest.mark.parametrize(
    ("kwargs", "names"),
    [
        ({"two_way": 1}, ["two_way"]),
        *(({name: bad}, [name]) for name in model.MOVEMENTS for bad in (-1.0, float("nan"))),
        ({"straight": 0, "left": 0, "right": 0}, list(model.MOVEMENTS)),
    ],
)
def test_generate_batch_invalid_two_way_args_raise(
    kwargs: dict[str, float], names: list[str]
) -> None:
    """Criterion 2: a bad two_way or weight raises ValueError naming it (all three if all are 0)."""
    with pytest.raises(ValueError) as error:
        generate_batch(5, seed=0, **kwargs)
    assert [name for name in ("two_way", *model.MOVEMENTS) if name in str(error.value)] == names
