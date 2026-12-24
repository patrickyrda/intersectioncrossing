"""Tests for aim.calibration: constants, compute_calibration, save and load.

Covers specs/calibration.md without SUMO or traci installed.
"""

import builtins
import copy
import importlib
import importlib.abc
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import aim
import aim.calibration as calibration
from aim.calibration import (
    CALIBRATION_PATH,
    MIN_SAMPLES,
    MIN_WAITING_TIME,
    compute_calibration,
    load_calibration,
    save_calibration,
)
from aim.controller import VehicleLogRow


def _row(
    vid: str,
    lane: str,
    arrival_time: float,
    entry_time: float | None,
    *,
    run_id: str = "r0",
) -> VehicleLogRow:
    """Build a minimal ``VehicleLogRow`` for calibration tests."""
    exit_time = None if entry_time is None else entry_time + 1.0
    return VehicleLogRow(
        run_id=run_id,
        id=vid,
        lane=lane,
        movement="straight",
        arrival_time=arrival_time,
        crossing_time=2.0,
        planned_entry_time=entry_time,
        entry_time=entry_time,
        exit_time=exit_time,
    )


def _worked_example_rows() -> list[VehicleLogRow]:
    """Return the five rows from the worked example in specs/calibration.md."""
    return [
        _row("L1", "L", 10.0, 10.0),
        _row("L2", "L", 10.5, 11.6),
        _row("U1", "U", 11.0, 14.0),
        _row("U2", "U", 12.4, 15.9),
        _row("L3", "L", 30.0, 30.0),
    ]


class TraciImportRecorder(importlib.abc.MetaPathFinder):
    """Meta-path finder that records, then refuses, every attempt to import ``traci``."""

    def __init__(self) -> None:
        """Start with no recorded import attempt."""
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        """Record and refuse ``traci`` imports; defer everything else."""
        if fullname.partition(".")[0] == "traci":
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by the test")


# --- Constants ---------------------------------------------------------------


def test_public_constants_match_spec() -> None:
    """AC1: public constants match specs/calibration.md."""
    assert CALIBRATION_PATH == Path("results/calibration.json")
    assert MIN_WAITING_TIME == 0.3
    assert MIN_SAMPLES == 30


# --- Worked example ----------------------------------------------------------


def test_compute_calibration_worked_example() -> None:
    """AC2: worked example produces the exact values from specs/calibration.md."""
    result = compute_calibration([_worked_example_rows()], min_waiting_time=0.3, min_samples=1)

    assert result["crossing_time"] == pytest.approx(1.75, abs=1e-9)
    assert result["switch_time"] == pytest.approx(0.65, abs=1e-9)
    assert result["n_crossing_samples"] == 2
    assert result["n_switch_samples"] == 1
    assert set(result) == {
        "crossing_time",
        "switch_time",
        "n_crossing_samples",
        "n_switch_samples",
    }


def test_compute_calibration_two_way_worked_example() -> None:
    """T38 AC1: each car is paired with its front car, not with a compatible previous entry."""
    run = [
        _row("L1", "L", 10.0, 10.0),
        replace(_row("R1", "R", 11.0, 11.0), movement="right"),  # compatible with L1 and U1
        _row("U1", "U", 10.5, 14.0),  # front car L1: switch gap = 4.0
        replace(_row("U2", "U", 12.0, 16.2), movement="left"),  # same_lane gap = 2.2
    ]

    result = compute_calibration([run], min_waiting_time=0.3, min_samples=1)

    assert result["crossing_time"] == pytest.approx(2.2, abs=1e-9)
    assert result["switch_time"] == pytest.approx(1.8, abs=1e-9)
    assert result["n_crossing_samples"] == 1
    assert result["n_switch_samples"] == 1


# --- Behavior and properties -------------------------------------------------


def test_compute_calibration_never_pairs_across_runs() -> None:
    """AC3: runs are processed independently; cars from different runs are never paired."""
    run1 = [
        _row("L1", "L", 0.0, 0.0, run_id="r1"),
        _row("L2", "L", 0.5, 2.0, run_id="r1"),  # same_lane gap = 2.0
    ]
    run2 = [
        _row("U1", "U", 10.0, 12.0, run_id="r2"),  # waited 2.0, first in run2 -> not paired
        _row("L3", "L", 13.0, 15.0, run_id="r2"),  # switch gap = 3.0
    ]

    result = compute_calibration([run1, run2], min_waiting_time=0.3, min_samples=1)

    assert result["crossing_time"] == pytest.approx(2.0, abs=1e-9)
    assert result["switch_time"] == pytest.approx(1.0, abs=1e-9)
    assert result["n_crossing_samples"] == 1
    assert result["n_switch_samples"] == 1


def test_compute_calibration_ignores_none_entry_and_sorts_by_entry_time_and_id() -> None:
    """AC3: rows with entry_time=None are skipped; runs are sorted by (entry_time, id)."""
    # Out of order, with unentered cars and a tie at entry_time=10.0 broken by id ("L1" < "U1").
    # Sorted entered order: L1(10.0), U1(10.0), U2(11.5), L2(15.0)
    # Pairs:
    #   (L1, U1): wait = 10.0 - 9.0 = 1.0 > 0.3 -> switch gap = 0.0
    #   (U1, U2): wait = 11.5 - 10.5 = 1.0 > 0.3 -> same_lane gap = 1.5
    #   (U2, L2): wait = 15.0 - 14.0 = 1.0 > 0.3 -> switch gap = 3.5
    # crossing_time = 1.5, median(switch_gaps) = 1.75 -> switch_time = 0.25.
    run = [
        _row("L2", "L", 14.0, 15.0),
        _row("X1", "L", 1.0, None),
        _row("U1", "U", 9.0, 10.0),
        _row("U2", "U", 10.5, 11.5),
        _row("X2", "U", 2.0, None),
        _row("L1", "L", 10.0, 10.0),
    ]

    result = compute_calibration([run], min_waiting_time=0.3, min_samples=1)

    assert result["crossing_time"] == pytest.approx(1.5, abs=1e-9)
    assert result["switch_time"] == pytest.approx(0.25, abs=1e-9)
    assert result["n_crossing_samples"] == 1
    assert result["n_switch_samples"] == 2


def test_compute_calibration_strict_min_waiting_time_threshold() -> None:
    """AC3: waiting_time == min_waiting_time is excluded (strictly greater required)."""
    run = [
        _row("L1", "L", 0.0, 0.0),
        # Exactly at threshold (waiting_time = 0.5 == 0.5) -> excluded.
        _row("L2", "L", 1.5, 2.0),
        # Strictly above threshold (waiting_time = 1.0 > 0.5) -> same_lane gap = 1.5.
        _row("L3", "L", 2.5, 3.5),
        # Strictly above threshold (waiting_time = 1.0 > 0.5) -> switch gap = 2.5.
        _row("U1", "U", 5.0, 6.0),
    ]

    result = compute_calibration([run], min_waiting_time=0.5, min_samples=1)

    assert result["n_crossing_samples"] == 1
    assert result["n_switch_samples"] == 1
    assert result["crossing_time"] == pytest.approx(1.5, abs=1e-9)
    assert result["switch_time"] == pytest.approx(1.0, abs=1e-9)


def test_compute_calibration_clamps_negative_switch_time_to_zero() -> None:
    """AC3: switch_time is clamped to 0.0 when median(switch_gaps) < crossing_time."""
    run = [
        _row("L1", "L", 0.0, 0.0),
        _row("L2", "L", 0.0, 3.0),  # same_lane gap = 3.0
        _row("U1", "U", 0.0, 4.5),  # switch gap = 1.5 (< 3.0)
    ]

    result = compute_calibration([run], min_waiting_time=0.3, min_samples=1)

    assert result["crossing_time"] == pytest.approx(3.0, abs=1e-9)
    assert result["switch_time"] == 0.0


def test_compute_calibration_properties_sample_bound_shift_invariance_and_immutability() -> None:
    """AC3: total samples <= n - 1 per run, shift invariance, and logs never modified."""
    base_run = list(reversed(_worked_example_rows())) + [_row("X1", "L", 5.0, None)]
    logs = [base_run]
    snapshot = copy.deepcopy(logs)

    base = compute_calibration(logs, min_waiting_time=0.0, min_samples=1)

    # Logs and inner lists are untouched.
    assert logs == snapshot
    # 5 entered cars -> at most 4 samples total.
    n_entered = sum(1 for row in base_run if row.entry_time is not None)
    assert base["n_crossing_samples"] + base["n_switch_samples"] <= n_entered - 1
    assert base["crossing_time"] > 0.0
    assert base["switch_time"] >= 0.0

    # Adding the same constant to every arrival_time and entry_time of a run leaves result equal.
    shift = 123.5
    shifted_run = [
        _row(
            row.id,
            row.lane,
            row.arrival_time + shift,
            None if row.entry_time is None else row.entry_time + shift,
        )
        for row in base_run
    ]
    shifted = compute_calibration([shifted_run], min_waiting_time=0.0, min_samples=1)

    assert shifted["crossing_time"] == pytest.approx(base["crossing_time"], abs=1e-9)
    assert shifted["switch_time"] == pytest.approx(base["switch_time"], abs=1e-9)
    assert shifted["n_crossing_samples"] == base["n_crossing_samples"]
    assert shifted["n_switch_samples"] == base["n_switch_samples"]


# --- Validation errors in compute_calibration --------------------------------


def test_compute_calibration_raises_when_too_few_samples() -> None:
    """AC4: fewer than min_samples of either kind raises ValueError naming logs and both counts."""
    # 2 same-lane samples, 1 switch sample; ask for min_samples=2.
    with pytest.raises(ValueError, match="logs") as exc_info:
        compute_calibration([_worked_example_rows()], min_waiting_time=0.3, min_samples=2)
    message = str(exc_info.value)
    assert "2" in message and "1" in message

    # 0 same-lane samples, 1 switch sample; ask for min_samples=1.
    only_switch = [
        _row("L1", "L", 0.0, 0.0),
        _row("U1", "U", 0.0, 2.0),
    ]
    with pytest.raises(ValueError, match="logs") as exc_info:
        compute_calibration([only_switch], min_waiting_time=0.3, min_samples=1)
    message = str(exc_info.value)
    assert "0" in message and "1" in message

    # Empty logs with default min_samples=30.
    with pytest.raises(ValueError, match="logs") as exc_info:
        compute_calibration([])
    assert "0" in str(exc_info.value)


@pytest.mark.parametrize(
    "bad_wait",
    [-0.1, -1, float("nan"), float("inf"), float("-inf"), True, "0.3"],
)
def test_compute_calibration_rejects_invalid_min_waiting_time(bad_wait: Any) -> None:
    """AC4: invalid min_waiting_time raises ValueError naming min_waiting_time."""
    with pytest.raises(ValueError, match="min_waiting_time"):
        compute_calibration([_worked_example_rows()], min_waiting_time=bad_wait, min_samples=1)


@pytest.mark.parametrize("bad_min_samples", [0, -1, 1.5, True, "1"])
def test_compute_calibration_rejects_invalid_min_samples(bad_min_samples: Any) -> None:
    """AC4: invalid min_samples raises ValueError naming min_samples."""
    with pytest.raises(ValueError, match="min_samples"):
        compute_calibration(
            [_worked_example_rows()],
            min_waiting_time=0.3,
            min_samples=bad_min_samples,
        )


# --- save_calibration and load_calibration -----------------------------------


def test_save_and_load_calibration_round_trip_and_formatting(tmp_path: Path) -> None:
    """AC5: save creates parents, writes indent=2 JSON, returns Path; load preserves all keys."""
    payload: dict[str, Any] = {
        "crossing_time": 1.75,
        "switch_time": 0.65,
        "n_crossing_samples": 42,
        "n_switch_samples": 38,
        "setup": {
            "method": "fcfs",
            "arrival_rates": [0.1, 0.2],
            "seeds": [0, 1, 2, 3, 4],
            "n_cars": 60,
        },
    }
    target = tmp_path / "nested" / "dir" / "calibration.json"

    returned = save_calibration(payload, str(target))

    assert isinstance(returned, Path)
    assert returned == target
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == json.dumps(payload, indent=2) + "\n"
    assert load_calibration(returned) == payload


def test_load_calibration_accepts_zero_switch_time(tmp_path: Path) -> None:
    """AC6: switch_time == 0.0 is valid."""
    payload = {"crossing_time": 2.0, "switch_time": 0.0}
    path = save_calibration(payload, tmp_path / "cal.json")

    assert load_calibration(path) == payload


def test_load_calibration_missing_file_raises_helpful_error(tmp_path: Path) -> None:
    """AC6: missing file raises FileNotFoundError mentioning python scripts/calibrate.py."""
    missing = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError, match=r"python scripts/calibrate\.py"):
        load_calibration(missing)


@pytest.mark.parametrize(
    "payload",
    [
        {"switch_time": 0.5},
        {"crossing_time": 0.0, "switch_time": 0.5},
        {"crossing_time": -1.0, "switch_time": 0.5},
        {"crossing_time": float("nan"), "switch_time": 0.5},
        {"crossing_time": float("inf"), "switch_time": 0.5},
        {"crossing_time": float("-inf"), "switch_time": 0.5},
        {"crossing_time": True, "switch_time": 0.5},
        {"crossing_time": "1.5", "switch_time": 0.5},
        {"crossing_time": None, "switch_time": 0.5},
    ],
)
def test_load_calibration_rejects_invalid_crossing_time(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """AC6: missing or invalid crossing_time raises ValueError naming crossing_time."""
    path = tmp_path / "bad_crossing.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="crossing_time"):
        load_calibration(path)


@pytest.mark.parametrize(
    "payload",
    [
        {"crossing_time": 1.5},
        {"crossing_time": 1.5, "switch_time": -0.01},
        {"crossing_time": 1.5, "switch_time": float("nan")},
        {"crossing_time": 1.5, "switch_time": float("inf")},
        {"crossing_time": 1.5, "switch_time": float("-inf")},
        {"crossing_time": 1.5, "switch_time": False},
        {"crossing_time": 1.5, "switch_time": "0.5"},
        {"crossing_time": 1.5, "switch_time": None},
    ],
)
def test_load_calibration_rejects_invalid_switch_time(
    tmp_path: Path, payload: dict[str, Any]
) -> None:
    """AC6: missing or invalid switch_time raises ValueError naming switch_time."""
    path = tmp_path / "bad_switch.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="switch_time"):
        load_calibration(path)


def test_load_calibration_rejects_non_object_json(tmp_path: Path) -> None:
    """AC6: non-object JSON payload raises ValueError."""
    path = tmp_path / "list.json"
    path.write_text("[1, 2, 3]\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_calibration(path)


# --- Import isolation --------------------------------------------------------


def test_importing_calibration_does_not_import_traci_or_read_calibration_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC7: fresh import of aim.calibration neither imports traci nor reads calibration.json."""
    recorder = TraciImportRecorder()
    for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])

    opened_calibration_files: list[str] = []
    real_open = builtins.open

    def spy_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file).endswith("calibration.json"):
            opened_calibration_files.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.delitem(sys.modules, "aim.calibration")
    monkeypatch.delitem(sys.modules, "aim.controller", raising=False)
    monkeypatch.delitem(sys.modules, "aim.sumo_env", raising=False)
    monkeypatch.delattr(aim, "calibration", raising=False)
    monkeypatch.delattr(aim, "controller", raising=False)
    monkeypatch.delattr(aim, "sumo_env", raising=False)

    fresh = importlib.import_module("aim.calibration")

    assert fresh is not calibration
    assert recorder.attempts == []
    assert opened_calibration_files == []
