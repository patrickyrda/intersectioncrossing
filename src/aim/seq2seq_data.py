"""Seq2Seq data layer: vocabulary, features, scaling and grouped split (specs/seq2seq.md).

Only NumPy and pandas: never imports ``torch``, ``scikit-learn`` or ``traci``.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import SWITCH_TIME
from aim.model import MOVEMENTS, Vehicle

LANE_TO_ID: dict[str, int] = {"L": 0, "R": 1, "U": 2, "D": 3}
"""Token id of each lane label."""

ID_TO_LANE: tuple[str, ...] = ("L", "R", "U", "D")
"""Lane label of each token id (inverse of ``LANE_TO_ID``)."""

BOS_ID: int = 4
"""Token given to the decoder at step 0, before any lane was chosen."""

PAD_ID: int = 5
"""Token that fills the short codes of a mini-batch; ignored by the loss."""

VOCAB_SIZE: int = 6
"""Number of tokens: the 4 lanes, ``BOS_ID`` and ``PAD_ID``."""

NUM_LANE_CLASSES: int = 4
"""Number of tokens the model can output: the 4 lanes only."""

CONTINUOUS_START: int = 7
"""First continuous column; the columns before it are the lane and movement one-hots."""

CONTINUOUS_DIM: int = 5
"""Continuous columns: rel_arrival, gap_prev, crossing_time, switch_time, lane_rank."""

INPUT_DIM: int = 12
"""Number of features per vehicle."""

_MIN_STD: float = 1e-8
"""Below this standard deviation, a column is constant and is not divided."""


def encode_vehicles(
    vehicles: list[Vehicle], switch_time: float = SWITCH_TIME
) -> tuple[list[Vehicle], np.ndarray]:
    """Turn vehicles into the model's input: one row of ``INPUT_DIM`` features per car.

    Arrival times are counted from the first arrival, so the features do not
    depend on the clock: a snapshot at t = 200 s looks like one at t = 0.

    Args:
        vehicles: Vehicles of the snapshot; not modified.
        switch_time: Switching time (s) between conflicting cars; finite and ``>= 0``.

    Returns:
        The vehicles in FCFS order and their ``(N, INPUT_DIM)`` ``float32``
        features, row ``i`` for vehicle ``i``.

    Raises:
        ValueError: If ``switch_time`` is invalid or two vehicles share an id.
    """
    if not math.isfinite(switch_time) or switch_time < 0:
        raise ValueError(f"switch_time must be finite and >= 0, got {switch_time!r}")
    ordered = decode(fcfs(vehicles), vehicles)
    features = np.zeros((len(ordered), INPUT_DIM), dtype=np.float32)
    lane_rank = dict.fromkeys(ID_TO_LANE, 0)
    for i, vehicle in enumerate(ordered):
        previous = ordered[max(i - 1, 0)]  # the first car is its own previous car: gap 0
        features[i, LANE_TO_ID[vehicle.lane]] = 1.0
        features[i, NUM_LANE_CLASSES + MOVEMENTS.index(vehicle.movement)] = 1.0
        features[i, CONTINUOUS_START:] = (
            vehicle.arrival_time - ordered[0].arrival_time,
            vehicle.arrival_time - previous.arrival_time,
            vehicle.crossing_time,
            switch_time,
            lane_rank[vehicle.lane],
        )
        lane_rank[vehicle.lane] += 1
    return ordered, features


@dataclass(frozen=True)
class FeatureScaler:
    """Mean and standard deviation of each continuous column.

    Attributes:
        mean: ``CONTINUOUS_DIM`` finite values.
        std: ``CONTINUOUS_DIM`` finite values ``> 0``.
    """

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        """Validate both fields; raise ``ValueError`` naming the faulty field."""
        if len(self.mean) != CONTINUOUS_DIM or not all(math.isfinite(x) for x in self.mean):
            raise ValueError(f"mean must be {CONTINUOUS_DIM} finite values, got {self.mean!r}")
        if len(self.std) != CONTINUOUS_DIM or not all(math.isfinite(x) and x > 0 for x in self.std):
            raise ValueError(f"std must be {CONTINUOUS_DIM} finite values > 0, got {self.std!r}")


def fit_scaler(feature_arrays: Sequence[np.ndarray]) -> FeatureScaler:
    """Compute the mean and population std of the continuous columns over all rows.

    A constant column gets ``std = 1.0``, so that scaling turns it into zeros
    instead of dividing by zero.

    Args:
        feature_arrays: Features of the training examples only, from
            ``encode_vehicles``; not modified.

    Returns:
        The scaler to give to ``apply_scaler``.

    Raises:
        ValueError: If ``feature_arrays`` contains no row.
    """
    if sum(len(features) for features in feature_arrays) == 0:
        raise ValueError("feature_arrays must contain at least one vehicle row")
    rows = np.concatenate(feature_arrays)[:, CONTINUOUS_START:].astype(np.float64)
    std = rows.std(axis=0)
    std[std < _MIN_STD] = 1.0
    return FeatureScaler(mean=tuple(rows.mean(axis=0).tolist()), std=tuple(std.tolist()))


def apply_scaler(features: np.ndarray, scaler: FeatureScaler) -> np.ndarray:
    """Return a ``float32`` copy of ``features`` with standardized continuous columns.

    Args:
        features: Features from ``encode_vehicles``; not modified.
        scaler: Scaler fitted on the training split.

    Returns:
        The copy; its one-hot columns are the same as in ``features``.
    """
    scaled = features.astype(np.float32)
    continuous = features[:, CONTINUOUS_START:]
    scaled[:, CONTINUOUS_START:] = (continuous - np.array(scaler.mean)) / np.array(scaler.std)
    return scaled


def encode_code(code: str) -> np.ndarray:
    """Turn a lane-label code into ``int64`` token ids, e.g. ``"LRRU"`` into ``[0, 1, 1, 2]``.

    Raises:
        ValueError: If ``code`` contains a character that is not a lane label.
    """
    if any(label not in LANE_TO_ID for label in code):
        raise ValueError(f"code must only contain labels of {ID_TO_LANE}, got {code!r}")
    return np.array([LANE_TO_ID[label] for label in code], dtype=np.int64)


def decode_ids(ids: Sequence[int]) -> str:
    """Turn token ids back into a lane-label code (inverse of ``encode_code``).

    Raises:
        ValueError: If one of the ``ids`` is not a lane id (``0..3``).
    """
    if any(not 0 <= lane_id < NUM_LANE_CLASSES for lane_id in ids):
        raise ValueError(f"ids must be between 0 and {NUM_LANE_CLASSES - 1}, got {list(ids)!r}")
    return "".join(ID_TO_LANE[lane_id] for lane_id in ids)


def remaining_count_features(vehicles: list[Vehicle], target_ids: Sequence[int]) -> np.ndarray:
    """Return the share of cars still waiting in each lane before each step of a code.

    Args:
        vehicles: The ``N`` vehicles to order; not modified.
        target_ids: Token ids of a valid code for ``vehicles``.

    Returns:
        A ``(N, NUM_LANE_CLASSES)`` ``float32`` array: row ``t`` is the number of
        cars left in each lane before step ``t``, divided by ``N``.
    """
    n_cars = len(vehicles)
    remaining = [sum(v.lane == lane for v in vehicles) for lane in ID_TO_LANE]
    features = np.zeros((n_cars, NUM_LANE_CLASSES), dtype=np.float32)
    for step, lane_id in enumerate(target_ids):
        features[step] = [count / n_cars for count in remaining]
        remaining[lane_id] -= 1
    return features


def split_dataset(
    df: pd.DataFrame,
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    group_col: str | None = "seed",
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataset into train, validation and test parts, keeping groups whole.

    Snapshots of one scenario look alike: a group never appears in two parts, so
    the model is never tested on a scenario it was trained on.

    Args:
        df: The dataset; not modified.
        val_ratio: Share of the groups used for validation, in ``[0, 1)``.
        test_ratio: Share of the groups used for the test, in ``[0, 1)``.
        group_col: Column that identifies the group of a row; ``None`` makes one
            group per row index.
        seed: Seed of the shuffle.

    Returns:
        ``(train, val, test)``, each with a new index. A ratio ``> 0`` gives at
        least one group.

    Raises:
        ValueError: If a parameter is invalid, or if ``df`` has too few groups to
            keep one for training.
    """
    for name, ratio in (("val_ratio", val_ratio), ("test_ratio", test_ratio)):
        if not 0.0 <= ratio < 1.0:  # also refuses nan
            raise ValueError(f"{name} must be in [0, 1), got {ratio!r}")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(f"val_ratio + test_ratio must be < 1, got {val_ratio} + {test_ratio}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")
    if group_col is not None and group_col not in df.columns:
        raise ValueError(f"group_col must be None or a column of the dataset, got {group_col!r}")

    row_groups = df.index.to_series() if group_col is None else df[group_col]
    groups = sorted(row_groups.unique())  # sorted: the split does not depend on the row order
    random.Random(seed).shuffle(groups)
    n_test = max(1, round(len(groups) * test_ratio)) if test_ratio > 0 else 0
    n_val = max(1, round(len(groups) * val_ratio)) if val_ratio > 0 else 0
    if len(groups) - n_val - n_test < 1:
        raise ValueError(f"df has too few groups ({len(groups)}) for {n_val} val + {n_test} test")

    test_groups = groups[:n_test]
    val_groups = groups[n_test : n_test + n_val]
    train_groups = groups[n_test + n_val :]
    train, val, test = (
        df[row_groups.isin(part)].reset_index(drop=True)
        for part in (train_groups, val_groups, test_groups)
    )
    return train, val, test


def extract_examples(
    df: pd.DataFrame, *, target_col: str = "best_code"
) -> list[tuple[list[Vehicle], float, str]]:
    """Return ``(vehicles, switch_time, target code)`` for each row of a dataset.

    Args:
        df: Dataset with the columns ``vehicles``, ``switch_time`` and
            ``target_col``; not modified.
        target_col: Column of the code the model must learn.

    Raises:
        ValueError: If ``target_col`` is not a column, or if one of its codes is
            missing or not valid for the vehicles of its row.
    """
    if target_col not in df.columns:
        raise ValueError(f"target_col must be a column of the dataset, got {target_col!r}")
    examples: list[tuple[list[Vehicle], float, str]] = []
    for raw_vehicles, switch_time, target in zip(
        df["vehicles"], df["switch_time"], df[target_col], strict=True
    ):
        vehicles = [Vehicle(**raw) for raw in raw_vehicles]
        code = str(target)
        try:
            decode(code, vehicles)
        except ValueError as error:
            raise ValueError(f"target_col {target_col!r} has an invalid code: {error}") from error
        examples.append((vehicles, float(switch_time), code))
    return examples
