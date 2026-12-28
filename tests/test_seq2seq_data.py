"""Tests for aim.seq2seq_data (specs/seq2seq.md, sections 1, 2, 8 and 9)."""

import dataclasses
import importlib
import importlib.abc
import math
import sys
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from aim.model import Vehicle
from aim.seq2seq_data import (
    CONTINUOUS_START,
    INPUT_DIM,
    FeatureScaler,
    apply_scaler,
    decode_ids,
    encode_code,
    encode_vehicles,
    extract_examples,
    fit_scaler,
    remaining_count_features,
    split_dataset,
)

READY = [
    Vehicle("U1", "U", "straight", 22.0, 2.0),
    Vehicle("R2", "R", "straight", 22.5, 2.0),
    Vehicle("R1", "R", "straight", 20.2, 2.0),
    Vehicle("L2", "L", "straight", 21.0, 2.0),
]
"""The 4 cars of the spec's worked example (section 8), not in FCFS order."""

# Lane one-hot (L, R, U, D), movement one-hot (straight, left, right), then
# rel_arrival, gap_prev, crossing_time, switch_time, lane_rank.
WORKED_EXAMPLE = np.array(
    [
        [0, 1, 0, 0, 1, 0, 0, 0.0, 0.0, 2.0, 1.0, 0.0],  # R1
        [1, 0, 0, 0, 1, 0, 0, 0.8, 0.8, 2.0, 1.0, 0.0],  # L2
        [0, 0, 1, 0, 1, 0, 0, 1.8, 1.0, 2.0, 1.0, 0.0],  # U1
        [0, 1, 0, 0, 1, 0, 0, 2.3, 0.5, 2.0, 1.0, 1.0],  # R2
    ],
    dtype=np.float32,
)
"""The (4, 12) matrix of the spec's worked example."""

DATASET = pd.DataFrame(
    {
        "row": range(30),
        "seed": [i // 3 for i in range(30)],
        "run_id": [f"run{i // 2}" for i in range(30)],
    }
)
"""30 rows: 10 seeds of 3 rows and 15 runs of 2 rows."""

EXAMPLES = pd.DataFrame(
    {
        "vehicles": [[dataclasses.asdict(v) for v in READY]],
        "switch_time": [1],
        "best_code": ["LRRU"],
        "bad_code": ["LRUU"],
        "no_code": [None],
    }
)
"""One dataset row with a valid target, an invalid one and a missing one."""


def shifted(offset: float) -> list[Vehicle]:
    """Return the worked example's cars with ``offset`` added to every arrival time."""
    return [dataclasses.replace(v, arrival_time=v.arrival_time + offset) for v in READY]


def test_encode_vehicles_worked_example() -> None:
    """AC1: exact (4, 12) matrix, same one for any time shift, empty list, no mutation."""
    vehicles = list(READY)
    ordered, features = encode_vehicles(vehicles, switch_time=1.0)

    assert [v.id for v in ordered] == ["R1", "L2", "U1", "R2"]
    assert features.dtype == np.float32
    np.testing.assert_array_equal(features, WORKED_EXAMPLE)
    assert vehicles == READY

    for offset in (-20.0, 0.1, 200.0):
        _, moved = encode_vehicles(shifted(offset), switch_time=1.0)
        np.testing.assert_allclose(moved, WORKED_EXAMPLE, atol=1e-6)

    ordered, features = encode_vehicles([])
    assert ordered == []
    assert features.shape == (0, INPUT_DIM)
    assert features.dtype == np.float32


def test_encode_vehicles_lane_and_movement_one_hot() -> None:
    """Edge case: every lane and every movement sets its own one-hot column."""
    vehicles = [
        Vehicle("L1", "L", "straight", 0.0, 2.0),
        Vehicle("R1", "R", "left", 1.0, 2.0),
        Vehicle("U1", "U", "right", 2.0, 2.0),
        Vehicle("D1", "D", "left", 3.0, 2.0),
    ]
    _, features = encode_vehicles(vehicles)
    np.testing.assert_array_equal(features[:, :4], np.eye(4))
    np.testing.assert_array_equal(features[:, 4:7], [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 0]])


def test_scaler_fit_and_apply() -> None:
    """AC2: hand-computed mean and population std, constant columns give 0, one-hot kept."""
    features = WORKED_EXAMPLE.copy()
    scaler = fit_scaler([features[:3], features[3:]])

    # Columns: [0, 0.8, 1.8, 2.3], [0, 0.8, 1, 0.5], constant 2, constant 1, [0, 0, 0, 1].
    assert scaler.mean == pytest.approx((1.225, 0.575, 2.0, 1.0, 0.25))
    assert scaler.std == pytest.approx(
        (math.sqrt(0.791875), math.sqrt(0.141875), 1.0, 1.0, math.sqrt(0.1875))
    )

    scaled = apply_scaler(features, scaler)
    assert scaled.dtype == np.float32
    np.testing.assert_array_equal(scaled[:, :CONTINUOUS_START], features[:, :CONTINUOUS_START])
    np.testing.assert_array_equal(scaled[:, 9:11], 0.0)
    np.testing.assert_allclose(scaled[:, 7:].mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(scaled[:, [7, 8, 11]].std(axis=0), 1.0, atol=1e-6)
    np.testing.assert_array_equal(features, WORKED_EXAMPLE)


def test_codes_and_remaining_counts() -> None:
    """AC3: codes round-trip and "LRRU" gives the remaining counts of the worked example."""
    ids = encode_code("LRRU")
    assert ids.dtype == np.int64
    assert ids.tolist() == [0, 1, 1, 2]
    for code in ("", "LRRU", "DULRD"):
        assert decode_ids(encode_code(code)) == code

    remaining = remaining_count_features(READY, ids)
    assert remaining.dtype == np.float32
    np.testing.assert_array_equal(
        remaining,
        [[0.25, 0.5, 0.25, 0.0], [0.0, 0.5, 0.25, 0.0], [0.0, 0.25, 0.25, 0.0], [0, 0, 0.25, 0]],
    )
    assert remaining_count_features([], []).shape == (0, 4)


@pytest.mark.parametrize("group_col", ["seed", "run_id", None])
def test_split_dataset_groups(group_col: str | None) -> None:
    """AC4: no group in two parts, all rows kept, same split for a seed and any row order."""
    parts = split_dataset(DATASET, val_ratio=0.2, test_ratio=0.2, group_col=group_col, seed=3)

    assert [len(part) for part in parts] == [18, 6, 6]
    assert sorted(pd.concat(parts)["row"]) == list(range(30))
    train, val, test = (set(part[group_col or "row"]) for part in parts)
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert all(list(part.index) == list(range(len(part))) for part in parts)

    reordered = DATASET.sample(frac=1, random_state=0)
    again = split_dataset(reordered, val_ratio=0.2, test_ratio=0.2, group_col=group_col, seed=3)
    assert [set(part["row"]) for part in again] == [set(part["row"]) for part in parts]

    other = split_dataset(DATASET, val_ratio=0.2, test_ratio=0.2, group_col=group_col, seed=4)
    assert set(other[0]["row"]) != set(parts[0]["row"])


def test_extract_examples() -> None:
    """AC4: each row gives back its vehicles, switch time and target code."""
    assert extract_examples(EXAMPLES) == [(READY, 1.0, "LRRU")]


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda: encode_vehicles(READY, -0.1), "switch_time"),
        (lambda: encode_vehicles([], math.nan), "switch_time"),
        (lambda: encode_vehicles(READY, math.inf), "switch_time"),
        (lambda: FeatureScaler((0.0,) * 4, (1.0,) * 5), "mean"),
        (lambda: FeatureScaler((math.nan,) * 5, (1.0,) * 5), "mean"),
        (lambda: FeatureScaler((0.0,) * 5, (1.0,) * 6), "std"),
        (lambda: FeatureScaler((0.0,) * 5, (1.0, 1.0, 0.0, 1.0, 1.0)), "std"),
        (lambda: FeatureScaler((0.0,) * 5, (math.inf,) * 5), "std"),
        (lambda: fit_scaler([]), "feature_arrays"),
        (lambda: fit_scaler([np.zeros((0, INPUT_DIM))]), "feature_arrays"),
        (lambda: encode_code("LXR"), "code"),
        (lambda: decode_ids([0, 4]), "ids"),
        (lambda: decode_ids([-1]), "ids"),
        (lambda: split_dataset(DATASET, val_ratio=1.0), "val_ratio"),
        (lambda: split_dataset(DATASET, test_ratio=math.nan), "test_ratio"),
        (lambda: split_dataset(DATASET, val_ratio=0.5, test_ratio=0.5), "val_ratio"),
        (lambda: split_dataset(DATASET, seed=True), "seed"),
        (lambda: split_dataset(DATASET, group_col="unknown"), "group_col"),
        (lambda: split_dataset(DATASET.head(6)), "df"),  # 2 seeds: none left for training
        (lambda: extract_examples(EXAMPLES, target_col="unknown"), "target_col"),
        (lambda: extract_examples(EXAMPLES, target_col="bad_code"), "target_col"),
        (lambda: extract_examples(EXAMPLES, target_col="no_code"), "target_col"),
    ],
)
def test_invalid_input_names_the_parameter(call: Callable[[], object], name: str) -> None:
    """AC1-AC4: every invalid input raises a ValueError naming the faulty parameter."""
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        call()


class ImportBlocker(importlib.abc.MetaPathFinder):
    """Records, then refuses, every attempt to import ``torch``, ``sklearn`` or ``traci``."""

    blocked = ("torch", "sklearn", "traci")

    def __init__(self) -> None:
        """Start with no recorded import attempt."""
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        """Record and refuse the blocked packages; defer everything else."""
        if fullname.partition(".")[0] in self.blocked:
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by the test")


def test_import_never_needs_torch_sklearn_or_traci(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC4: a fresh import of aim.seq2seq_data never tries to import a blocked package."""
    blocker = ImportBlocker()
    # Also forget the other aim modules, so that indirect imports are seen too.
    for name in list(sys.modules):
        if name.partition(".")[0] in ("aim", *blocker.blocked):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])

    fresh = importlib.import_module("aim.seq2seq_data")

    assert fresh.encode_vehicles is not encode_vehicles
    assert blocker.attempts == []
