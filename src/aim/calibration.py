"""Calibration helpers: compute, save and load ``crossing_time`` and ``switch_time``.

See ``specs/calibration.md``. This module contains pure functions only: it never
imports ``traci``, never runs SUMO and never reads ``results/calibration.json`` on
import.
"""

import json
import math
import numbers
import statistics
from pathlib import Path
from typing import Any

from aim.compatibility import vehicles_conflict
from aim.controller import VehicleLogRow

__all__ = [
    "CALIBRATION_PATH",
    "CALIBRATION_TWO_WAY_PATH",
    "MIN_SAMPLES",
    "MIN_WAITING_TIME",
    "compute_calibration",
    "load_calibration",
    "save_calibration",
]

CALIBRATION_PATH: Path = Path("results/calibration.json")
"""Location of the calibrated-parameters file of the one-way roads (the default)."""

CALIBRATION_TWO_WAY_PATH: Path = Path("results/calibration_two_way.json")
"""Location of the calibrated-parameters file of the two-way roads."""

MIN_WAITING_TIME: float = 0.3
"""Minimum follower waiting time (s) for a (front car, follower) pair to be sampled."""

MIN_SAMPLES: int = 30
"""Default minimum number of samples required for both same-lane and switch gaps."""


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real number (a ``bool`` is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _is_int(value: object) -> bool:
    """Return whether ``value`` is an integer (a ``bool`` is not)."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def compute_calibration(
    logs: list[list[VehicleLogRow]],
    min_waiting_time: float = MIN_WAITING_TIME,
    min_samples: int = MIN_SAMPLES,
) -> dict[str, Any]:
    """Compute calibrated ``crossing_time`` and ``switch_time`` from vehicle logs.

    Each inner list in ``logs`` represents one simulation run; vehicles from different
    runs are never paired. Within each run, rows with ``entry_time is None`` are ignored
    and the remaining rows are sorted by ``(entry_time, id)``. Each car ``b`` is paired
    with its front car ``a``: the last car that entered before it and conflicts with it
    (``vehicles_conflict``). The pair contributes ``b.entry_time - a.entry_time`` only when
    the follower waited strictly longer than ``min_waiting_time`` (``b.entry_time -
    b.arrival_time > min_waiting_time``).

    Args:
        logs: One list of ``VehicleLogRow`` objects per run; never modified.
        min_waiting_time: Strict lower bound (s) on follower waiting time; finite and
            ``>= 0``.
        min_samples: Minimum number of samples required for each gap kind; ``int >= 1``.

    Returns:
        A dict with keys ``"crossing_time"``, ``"switch_time"``,
        ``"n_crossing_samples"`` and ``"n_switch_samples"``.

    Raises:
        ValueError: If ``min_waiting_time`` or ``min_samples`` is invalid, or if
            ``logs`` yields fewer than ``min_samples`` gaps of either kind.
    """
    if (
        not _is_real(min_waiting_time)
        or not math.isfinite(min_waiting_time)
        or min_waiting_time < 0.0
    ):
        raise ValueError(f"min_waiting_time must be finite and >= 0, got {min_waiting_time!r}")
    if not _is_int(min_samples) or min_samples < 1:
        raise ValueError(f"min_samples must be an int >= 1, got {min_samples!r}")

    same_lane_gaps: list[float] = []
    switch_gaps: list[float] = []

    for run in logs:
        entered = sorted(
            ((row.entry_time, row.id, row) for row in run if row.entry_time is not None),
            key=lambda item: (item[0], item[1]),
        )
        for i, (curr_entry, _, curr_row) in enumerate(entered):
            conflicting = [item for item in entered[:i] if vehicles_conflict(item[2], curr_row)]
            if conflicting and curr_entry - curr_row.arrival_time > min_waiting_time:
                prev_entry, _, prev_row = conflicting[-1]  # the front car
                gap = float(curr_entry - prev_entry)
                if prev_row.lane == curr_row.lane:
                    same_lane_gaps.append(gap)
                else:
                    switch_gaps.append(gap)

    n_crossing = len(same_lane_gaps)
    n_switch = len(switch_gaps)
    if n_crossing < min_samples or n_switch < min_samples:
        raise ValueError(
            f"logs produced too few samples (min_samples={min_samples}): "
            f"n_crossing_samples={n_crossing}, n_switch_samples={n_switch}"
        )

    crossing_time = float(statistics.median(same_lane_gaps))
    switch_time = float(max(0.0, statistics.median(switch_gaps) - crossing_time))

    return {
        "crossing_time": crossing_time,
        "switch_time": switch_time,
        "n_crossing_samples": n_crossing,
        "n_switch_samples": n_switch,
    }


def save_calibration(
    values: dict[str, Any],
    path: str | Path = CALIBRATION_PATH,
) -> Path:
    """Save calibrated values as indented JSON and return the output ``Path``.

    Parent directories are created if they do not exist.

    Args:
        values: Mapping to serialize as JSON.
        path: Destination file path; defaults to ``CALIBRATION_PATH``.

    Returns:
        The destination ``Path``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_calibration(path: str | Path = CALIBRATION_PATH) -> dict[str, Any]:
    """Load and validate calibrated values from a JSON file.

    Args:
        path: Source JSON file path; defaults to ``CALIBRATION_PATH``.

    Returns:
        The parsed JSON dictionary, preserving all keys (such as ``"setup"``).

    Raises:
        FileNotFoundError: If ``path`` does not exist (message points to
            ``python scripts/calibrate.py``).
        ValueError: If the file does not contain a JSON object, or if
            ``crossing_time`` (finite and ``> 0``) or ``switch_time`` (finite and
            ``>= 0``) is missing or invalid.
    """
    in_path = Path(path)
    try:
        raw = in_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Calibration file not found: {in_path}. "
            "Run 'python scripts/calibrate.py' to generate it."
        ) from exc

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(
            f"Calibration file {in_path} must contain a JSON object, got {type(data).__name__}"
        )

    if "crossing_time" not in data:
        raise ValueError("Missing required key 'crossing_time' in calibration file")
    crossing_time = data["crossing_time"]
    if not _is_real(crossing_time) or not math.isfinite(crossing_time) or crossing_time <= 0.0:
        raise ValueError(f"crossing_time must be finite and > 0, got {crossing_time!r}")

    if "switch_time" not in data:
        raise ValueError("Missing required key 'switch_time' in calibration file")
    switch_time = data["switch_time"]
    if not _is_real(switch_time) or not math.isfinite(switch_time) or switch_time < 0.0:
        raise ValueError(f"switch_time must be finite and >= 0, got {switch_time!r}")

    return data
