"""Adversarial tests for aim.seq2seq_data (specs/seq2seq.md, section 1)."""

import dataclasses
import random

import numpy as np

from aim.encoding import decode
from aim.fcfs import fcfs
from aim.model import LANES, MOVEMENTS, Vehicle
from aim.seq2seq_data import encode_vehicles


def test_equal_ready_times_give_the_same_rows_in_training_and_live() -> None:
    """Risk: tied cars encoded in input order, so the live rows differ from the training ones.

    Cars that wait at the line all have the same ready time (about half of the real
    snapshots). A dataset row lists its cars in FCFS order with times from the snapshot;
    the live controller gives them in any order with absolute times. The author's tests
    have no equal arrival times.
    """
    for seed in range(20):
        rng = random.Random(seed)
        cars = [
            Vehicle(f"{lane}{i}", lane, rng.choice(MOVEMENTS), rng.choice((0.0, 0.5, 4.0)), 2.2)
            for i, lane in enumerate(rng.choices(LANES, k=10))
        ]
        stored = decode(fcfs(cars), cars)
        live = [dataclasses.replace(v, arrival_time=v.arrival_time + 200.0) for v in cars]
        rng.shuffle(live)

        ordered, features = encode_vehicles(stored, 1.8)
        live_ordered, live_features = encode_vehicles(live, 1.8)

        assert ordered == stored
        assert [v.id for v in live_ordered] == [v.id for v in stored]
        np.testing.assert_array_equal(live_features, features)
        # Row i describes car i of the returned order.
        assert [LANES[i] for i in features[:, :4].argmax(axis=1)] == [v.lane for v in stored]
        assert [MOVEMENTS[i] for i in features[:, 4:7].argmax(axis=1)] == [
            v.movement for v in stored
        ]
