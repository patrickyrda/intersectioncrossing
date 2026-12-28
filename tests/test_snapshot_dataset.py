"""Tests for aim.snapshot_dataset: normalization, loading, labelling and dataset building.

Covers specs/snapshot_dataset.md (#2 through #5, #7 through #9). Runs completely without
SUMO or traci.
"""

import dataclasses
import importlib
import importlib.abc
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import aim
import aim.snapshot_dataset as snapshot_dataset
from aim.brute_force import _codes, count_codes
from aim.controller import HYBRID_MAX_CODES, RunResult, SnapshotRecord, save_run_logs
from aim.dataset import load_dataset, save_dataset
from aim.encoding import decode
from aim.fitness import evaluate
from aim.ga import GAConfig
from aim.model import Vehicle, lane_queues
from aim.snapshot_dataset import (
    DEFAULT_BRUTE_FORCE_MAX_CODES,
    DEFAULT_MIN_CARS,
    DEFAULT_MIN_CODES,
    LABEL_MODES,
    SNAPSHOT_COLUMNS,
    build_snapshot_dataset,
    label_snapshot,
    load_raw_snapshots,
    normalize_snapshot_vehicles,
)


def make_vehicle(
    vid: str,
    arrival: float,
    *,
    lane: str | None = None,
    movement: str = "straight",
    crossing: float = 2.0,
) -> Vehicle:
    """Build a ``Vehicle`` with lane defaulting to the first character of ``vid``."""
    return Vehicle(
        id=vid,
        lane=vid[0] if lane is None else lane,
        movement=movement,
        arrival_time=arrival,
        crossing_time=crossing,
    )


def make_worked_example_snapshot() -> tuple[SnapshotRecord, dict[str, Any]]:
    """Build the Stage-2 worked example from specs/snapshot_dataset.md#8."""
    uncommitted = (
        make_vehicle("R1", 20.2),
        make_vehicle("L2", 20.8),
        make_vehicle("U1", 20.5),
        make_vehicle("R2", 22.5),
    )
    # Pass out of FCFS order to also exercise sorting inside normalize_snapshot_vehicles.
    ready = (
        make_vehicle("U1", 22.0),
        make_vehicle("R2", 22.5),
        make_vehicle("R1", 20.2),
        make_vehicle("L2", 21.0),
    )
    snap = SnapshotRecord(
        run_id="two_way-hybrid-r0.2-n60-ct2-st1-s3",
        decision_index=5,
        time=20.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=uncommitted,
        ready=ready,
        solver="fcfs",
        code="RLUR",  # intentionally suboptimal live code; labeller must relabel offline
        decision_time_s=0.0004,
    )
    run_meta: dict[str, Any] = {
        "run_id": snap.run_id,
        "method": "hybrid",
        "seed": 3,
        "arrival_rate": 0.2,
        "two_way": True,
        "n_vehicles": 60,
        "duration_s": 120.0,
        "collisions": 0,
        "teleports": 0,
        "objective": "clearing_time",
        "switch_time": 1.0,
        "crossing_time": 2.0,
        "ga_config": None,
    }
    return snap, run_meta


def write_fake_run(
    out_dir: Path,
    run_id: str,
    snapshots: list[SnapshotRecord],
    *,
    method: str = "hybrid",
    seed: int = 3,
    arrival_rate: float | None = 0.2,
    two_way: bool | None = True,
    objective: str = "clearing_time",
    switch_time: float = 1.0,
) -> Path:
    """Persist a minimal ``RunResult`` with ``snapshots`` via ``save_run_logs``."""
    result = RunResult(
        run_id=run_id,
        method=method,
        seed=seed,
        arrival_rate=arrival_rate,
        n_vehicles=0,
        duration_s=30.0,
        steps_run=300,
        collisions=0,
        teleports=0,
        objective=objective,
        switch_time=switch_time,
        crossing_time=2.0,
        ga_config=None,
        vehicle_log=[],
        queue_log=[],
        decision_log=[],
        two_way=two_way,
        snapshot_log=snapshots,
    )
    paths = save_run_logs(result, out_dir)
    return paths["run"].parent


class TraciImportRecorder(importlib.abc.MetaPathFinder):
    """Meta-path finder that records and blocks any attempt to import ``traci``."""

    def __init__(self) -> None:
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.partition(".")[0] == "traci":
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by test")


# --- Constants and no-traci import -------------------------------------------


def test_constants_and_columns_match_spec() -> None:
    """Public constants and the 28-column SNAPSHOT_COLUMNS tuple match the spec."""
    assert LABEL_MODES == ("hybrid", "both")
    assert DEFAULT_BRUTE_FORCE_MAX_CODES == HYBRID_MAX_CODES == 10_000
    assert DEFAULT_MIN_CARS == 2
    assert DEFAULT_MIN_CODES == 2
    assert len(SNAPSHOT_COLUMNS) == 28
    assert SNAPSHOT_COLUMNS == (
        "id",
        "source",
        "run_id",
        "source_method",
        "seed",
        "decision_index",
        "snapshot_time",
        "n_cars",
        "n_codes",
        "two_way",
        "arrival_rate",
        "crossing_time",
        "switch_time",
        "objective",
        "vehicles",
        "fcfs_code",
        "fcfs_fitness",
        "best_code",
        "best_fitness",
        "gain_pct",
        "label_source",
        "optimal_code",
        "optimal_fitness",
        "ga_is_optimal",
        "live_solver",
        "live_code",
        "label_runtime_s",
        "ga_config",
    )


def test_importing_snapshot_dataset_never_imports_traci(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC4: importing aim.snapshot_dataset never attempts to import traci."""
    recorder = TraciImportRecorder()
    for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    monkeypatch.delitem(sys.modules, "aim.snapshot_dataset")
    monkeypatch.delattr(aim, "snapshot_dataset", raising=False)

    fresh = importlib.import_module("aim.snapshot_dataset")

    assert fresh is not snapshot_dataset
    assert recorder.attempts == []


# --- normalize_snapshot_vehicles ---------------------------------------------


def test_normalize_snapshot_vehicles_shifts_clamps_orders_and_preserves_ranking() -> None:
    """AC1: no mutation, -1e-12 clamped to 0.0, FCFS order, exact fitness shift for all codes."""
    assert normalize_snapshot_vehicles([], snapshot_time=12.5) == []

    snapshot_time = 20.0
    ready = [
        make_vehicle("U1", 22.0, movement="straight"),
        make_vehicle("L2", 21.0, movement="left"),
        make_vehicle("R1", 20.0 - 1e-12, movement="right"),
        make_vehicle("R2", 22.5, movement="straight"),
    ]
    original = list(ready)

    shifted = normalize_snapshot_vehicles(ready, snapshot_time=snapshot_time)

    # Input not mutated; output contains copies in FCFS order with R1 clamped to 0.0.
    assert ready == original
    assert [v.id for v in shifted] == ["R1", "L2", "U1", "R2"]
    assert shifted[0].arrival_time == 0.0
    assert [v.arrival_time for v in shifted] == pytest.approx([0.0, 1.0, 2.0, 2.5])
    for orig, copy in zip(ready, shifted, strict=True):
        assert copy is not orig

    # Exact shift invariance across every valid code for both objectives.
    clean_ready = [
        make_vehicle("U1", 22.0, movement="straight"),
        make_vehicle("L2", 21.0, movement="left"),
        make_vehicle("R1", 20.2, movement="right"),
        make_vehicle("R2", 22.5, movement="straight"),
    ]
    clean_shifted = normalize_snapshot_vehicles(clean_ready, snapshot_time=snapshot_time)
    lane_sizes = {lane: len(q) for lane, q in lane_queues(clean_ready).items()}
    all_codes = list(_codes(lane_sizes))
    assert len(all_codes) == count_codes(clean_ready) == 12

    for switch_time in (0.0, 1.0, 1.75):
        for code in all_codes:
            ct_orig = evaluate(code, clean_ready, "clearing_time", switch_time)
            ct_rel = evaluate(code, clean_shifted, "clearing_time", switch_time)
            assert ct_rel == pytest.approx(ct_orig - snapshot_time, abs=1e-12)

            wt_orig = evaluate(code, clean_ready, "average_waiting_time", switch_time)
            wt_rel = evaluate(code, clean_shifted, "average_waiting_time", switch_time)
            assert wt_rel == pytest.approx(wt_orig, abs=1e-12)


@pytest.mark.parametrize("bad_time", [-0.1, -1e-6, math.nan, math.inf, -math.inf, True, "20"])
def test_normalize_snapshot_vehicles_rejects_invalid_snapshot_time(bad_time: object) -> None:
    """AC1: invalid snapshot_time raises ValueError naming snapshot_time."""
    with pytest.raises(ValueError, match="snapshot_time"):
        normalize_snapshot_vehicles([make_vehicle("L1", 20.0)], bad_time)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_arrival", [19.999, 20.0 - 2e-9, 0.0])
def test_normalize_snapshot_vehicles_rejects_ready_before_snapshot_time(
    bad_arrival: float,
) -> None:
    """AC1: ready vehicle with arrival_time < snapshot_time - 1e-9 raises naming ready."""
    with pytest.raises(ValueError, match="ready"):
        normalize_snapshot_vehicles([make_vehicle("L1", bad_arrival)], snapshot_time=20.0)


# --- load_raw_snapshots ------------------------------------------------------


def test_load_raw_snapshots_round_trips_save_run_logs_and_skips_blank_lines(
    tmp_path: Path,
) -> None:
    """AC2: exact round-trip of SnapshotRecords saved by save_run_logs, ignoring blank lines."""
    snap0, _ = make_worked_example_snapshot()
    snap1 = SnapshotRecord(
        run_id=snap0.run_id,
        decision_index=6,
        time=20.0 + 1.0 / 3.0,
        switch_time=1.25,
        objective="average_waiting_time",
        uncommitted=(make_vehicle("D1", 20.5 + 1.0 / 7.0, movement="left", crossing=1.75),),
        ready=(make_vehicle("D1", 21.0 + 1.0 / 7.0, movement="left", crossing=1.75),),
        solver="ga",
        code="D",
        decision_time_s=0.0123456789,
    )
    run_dir = write_fake_run(tmp_path, snap0.run_id, [snap0, snap1], two_way=True)

    # Inject blank lines to verify they are skipped cleanly.
    jsonl_path = run_dir / "snapshots.jsonl"
    jsonl_path.write_text(
        "\n" + jsonl_path.read_text(encoding="utf-8") + "\n   \n", encoding="utf-8"
    )

    run_meta, loaded = load_raw_snapshots(run_dir)
    assert run_meta["run_id"] == snap0.run_id
    assert run_meta["method"] == "hybrid"
    assert run_meta["seed"] == 3
    assert run_meta["two_way"] is True
    assert loaded == [snap0, snap1]


def test_load_raw_snapshots_missing_files_raise_file_not_found(tmp_path: Path) -> None:
    """AC2: missing run.json or snapshots.jsonl raises FileNotFoundError."""
    snap, _ = make_worked_example_snapshot()
    run_dir = write_fake_run(tmp_path, snap.run_id, [snap])

    # Missing snapshots.jsonl
    (run_dir / "snapshots.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        load_raw_snapshots(run_dir)

    # Missing run.json
    run_dir2 = write_fake_run(tmp_path / "other", snap.run_id, [snap])
    (run_dir2 / "run.json").unlink()
    with pytest.raises(FileNotFoundError):
        load_raw_snapshots(run_dir2)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.update(decision_index=-1),
        lambda d: d.update(decision_index=True),
        lambda d: d.update(decision_index=1.5),
        lambda d: d["ready"][0].update(lane="X"),
        lambda d: d["ready"][0].update(movement="uturn"),
        lambda d: d["ready"][0].update(arrival_time=-1.0),
        lambda d: d["ready"][0].update(crossing_time=0.0),
        lambda d: d["uncommitted"][0].pop("movement"),
        lambda d: d["ready"][0].update(arrival_time=True),
        lambda d: d.pop("code"),
    ],
)
def test_load_raw_snapshots_invalid_records_raise_value_error(tmp_path: Path, mutator: Any) -> None:
    """AC2: invalid decision_index, missing keys, or invalid vehicles raise ValueError."""
    snap, _ = make_worked_example_snapshot()
    run_dir = write_fake_run(tmp_path, snap.run_id, [snap])
    jsonl_path = run_dir / "snapshots.jsonl"
    raw = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
    mutator(raw)
    jsonl_path.write_text(json.dumps(raw) + "\n", encoding="utf-8")

    with pytest.raises(ValueError):
        load_raw_snapshots(run_dir)


# --- label_snapshot ----------------------------------------------------------


def test_label_snapshot_stage2_worked_example() -> None:
    """AC3: reproduces specs/snapshot_dataset.md#8 exactly."""
    snap, run_meta = make_worked_example_snapshot()
    meta_copy = dict(run_meta)

    row = label_snapshot(snap, run_meta, brute_force_max_codes=10_000, label_mode="hybrid")

    assert run_meta == meta_copy
    assert list(row.keys()) == list(SNAPSHOT_COLUMNS)
    assert row["id"] == "two_way-hybrid-r0.2-n60-ct2-st1-s3-d5"
    assert row["source"] == "sumo_snapshot"
    assert row["run_id"] == snap.run_id
    assert row["source_method"] == "hybrid"
    assert row["seed"] == 3
    assert row["decision_index"] == 5
    assert row["snapshot_time"] == 20.0
    assert row["n_cars"] == 4
    assert row["n_codes"] == 12
    assert row["two_way"] is True
    assert row["arrival_rate"] == 0.2
    assert row["crossing_time"] == 2.0
    assert row["switch_time"] == 1.0
    assert row["objective"] == "clearing_time"
    assert [v["id"] for v in row["vehicles"]] == ["R1", "L2", "U1", "R2"]
    assert [v["arrival_time"] for v in row["vehicles"]] == pytest.approx([0.2, 1.0, 2.0, 2.5])
    assert row["fcfs_code"] == "RLUR"
    assert row["fcfs_fitness"] == pytest.approx(9.0)
    assert row["best_code"] == "LRRU"
    assert row["optimal_code"] == "LRRU"
    assert row["best_fitness"] == pytest.approx(7.5)
    assert row["optimal_fitness"] == pytest.approx(7.5)
    assert row["gain_pct"] == pytest.approx(100.0 * 1.5 / 9.0)
    assert row["label_source"] == "brute_force"
    assert row["ga_is_optimal"] is None
    assert row["live_solver"] == "fcfs"
    assert row["live_code"] == "RLUR"
    assert row["label_runtime_s"] >= 0.0
    assert row["ga_config"] is None


def test_label_snapshot_modes_cutoff_determinism_and_overrides() -> None:
    """AC3: hybrid vs both modes, brute_force_max_codes cutoff, determinism, overrides, empty."""
    snap, run_meta = make_worked_example_snapshot()
    fast_ga = GAConfig(pop_size=12, generations=10, patience=None, seed=999)

    # hybrid above cutoff (12 > 11) -> GA runs with derived seed 3 * 100_000 + 5.
    row_ga_1 = label_snapshot(
        snap, run_meta, ga_config=fast_ga, brute_force_max_codes=11, label_mode="hybrid"
    )
    row_ga_2 = label_snapshot(
        snap, run_meta, ga_config=fast_ga, brute_force_max_codes=11, label_mode="hybrid"
    )
    assert row_ga_1["label_source"] == "ga"
    assert row_ga_1["optimal_code"] is None
    assert row_ga_1["optimal_fitness"] is None
    assert row_ga_1["ga_is_optimal"] is None
    assert row_ga_1["ga_config"] is not None
    assert row_ga_1["ga_config"]["seed"] == 300_005
    assert row_ga_1["best_code"] == row_ga_2["best_code"]
    assert row_ga_1["best_fitness"] == row_ga_2["best_fitness"]
    vehicles = [Vehicle(**v) for v in row_ga_1["vehicles"]]
    assert len(decode(row_ga_1["best_code"], vehicles)) == len(vehicles)
    assert row_ga_1["best_fitness"] <= row_ga_1["fcfs_fitness"] + 1e-9
    assert row_ga_1["gain_pct"] >= 0.0

    # both mode at cutoff (12 <= 12): GA + brute force both run; target is exact optimum.
    row_both_bf = label_snapshot(
        snap,
        run_meta,
        ga_config=fast_ga,
        brute_force_max_codes=12,
        label_mode="both",
        ga_seed=77,
    )
    assert row_both_bf["label_source"] == "brute_force"
    assert row_both_bf["best_code"] == "LRRU"
    assert row_both_bf["optimal_code"] == "LRRU"
    assert row_both_bf["best_fitness"] == pytest.approx(7.5)
    assert row_both_bf["optimal_fitness"] == pytest.approx(7.5)
    assert isinstance(row_both_bf["ga_is_optimal"], bool)
    assert row_both_bf["ga_config"] is not None
    assert row_both_bf["ga_config"]["seed"] == 77

    # both mode above cutoff (12 > 11): only GA runs; ga_is_optimal is None.
    row_both_ga = label_snapshot(
        snap, run_meta, ga_config=fast_ga, brute_force_max_codes=11, label_mode="both"
    )
    assert row_both_ga["label_source"] == "ga"
    assert row_both_ga["optimal_code"] is None
    assert row_both_ga["optimal_fitness"] is None
    assert row_both_ga["ga_is_optimal"] is None
    assert row_both_ga["ga_config"] is not None

    # Objective and switch_time overrides propagate everywhere.
    row_override = label_snapshot(
        snap,
        run_meta,
        objective="average_waiting_time",
        switch_time=2.5,
        ga_config=fast_ga,
        brute_force_max_codes=11,
        label_mode="hybrid",
    )
    assert row_override["objective"] == "average_waiting_time"
    assert row_override["switch_time"] == 2.5
    assert row_override["ga_config"] is not None
    assert row_override["ga_config"]["objective"] == "average_waiting_time"
    assert row_override["ga_config"]["switch_time"] == 2.5

    # Empty snapshot -> crossing_time is None, gain_pct is 0.0.
    empty_snap = dataclasses.replace(snap, uncommitted=(), ready=(), code="")
    row_empty = label_snapshot(empty_snap, run_meta)
    assert row_empty["n_cars"] == 0
    assert row_empty["n_codes"] == 1
    assert row_empty["crossing_time"] is None
    assert row_empty["gain_pct"] == 0.0


@pytest.mark.parametrize(
    ("run_id", "ready", "meta_two_way", "expected"),
    [
        ("hybrid-s0", (make_vehicle("L1", 5.0), make_vehicle("U1", 6.0)), True, True),
        ("two_way-hybrid-s0", (make_vehicle("R1", 5.0),), False, False),
        ("two_way-hybrid-s0", (make_vehicle("L1", 5.0),), None, True),
        ("hybrid-s0", (make_vehicle("R1", 5.0),), None, True),
        ("hybrid-s0", (make_vehicle("D1", 5.0),), None, True),
        ("hybrid-s0", (make_vehicle("L1", 5.0, movement="left"),), None, True),
        ("hybrid-s0", (make_vehicle("U1", 5.0, movement="right"),), None, True),
        ("hybrid-s0", (make_vehicle("L1", 5.0), make_vehicle("U1", 6.0)), None, False),
    ],
)
def test_label_snapshot_two_way_inference(
    run_id: str,
    ready: tuple[Vehicle, ...],
    meta_two_way: bool | None,
    expected: bool,
) -> None:
    """AC3: two_way prefers run_meta['two_way'] when not None, else infers from run_id/vehicles."""
    snap = SnapshotRecord(
        run_id=run_id,
        decision_index=0,
        time=5.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=ready,
        ready=ready,
        solver="fcfs",
        code="".join(v.lane for v in ready),
        decision_time_s=0.0001,
    )
    run_meta: dict[str, Any] = {"method": "fcfs", "seed": 0, "arrival_rate": 0.2}
    if meta_two_way is not None:
        run_meta["two_way"] = meta_two_way

    row = label_snapshot(snap, run_meta)
    assert row["two_way"] is expected


@pytest.mark.parametrize(
    ("kwargs", "param"),
    [
        ({"label_mode": "ga_only"}, "label_mode"),
        ({"label_mode": None}, "label_mode"),
        ({"brute_force_max_codes": 0}, "brute_force_max_codes"),
        ({"brute_force_max_codes": -1}, "brute_force_max_codes"),
        ({"brute_force_max_codes": True}, "brute_force_max_codes"),
        ({"brute_force_max_codes": 2.5}, "brute_force_max_codes"),
        ({"objective": "throughput"}, "objective"),
        ({"switch_time": -0.5}, "switch_time"),
        ({"switch_time": math.nan}, "switch_time"),
        ({"switch_time": True}, "switch_time"),
        ({"ga_seed": True}, "ga_seed"),
        ({"ga_seed": 1.5}, "ga_seed"),
        ({"ga_seed": "3"}, "ga_seed"),
        ({"ga_config": {"pop_size": 10}}, "ga_config"),
    ],
)
def test_label_snapshot_invalid_arguments_raise_naming_param(
    kwargs: dict[str, object], param: str
) -> None:
    """AC3: invalid label_snapshot arguments raise ValueError naming the parameter."""
    snap, run_meta = make_worked_example_snapshot()
    with pytest.raises(ValueError, match=param):
        label_snapshot(snap, run_meta, **kwargs)  # type: ignore[arg-type]


# --- build_snapshot_dataset & save/load round-trip ---------------------------


def test_build_snapshot_dataset_empty_and_invalid_params() -> None:
    """AC4: empty run_dirs yields empty DataFrame with SNAPSHOT_COLUMNS; bad params raise."""
    empty_df = build_snapshot_dataset([])
    assert len(empty_df) == 0
    assert list(empty_df.columns) == list(SNAPSHOT_COLUMNS)

    bad_cases: list[tuple[dict[str, object], str]] = [
        ({"min_cars": -1}, "min_cars"),
        ({"min_cars": True}, "min_cars"),
        ({"min_cars": 3, "max_cars": 2}, "max_cars"),
        ({"max_cars": False}, "max_cars"),
        ({"min_codes": 0}, "min_codes"),
        ({"min_codes": True}, "min_codes"),
        ({"deduplicate": 1}, "deduplicate"),
        ({"deduplicate": "yes"}, "deduplicate"),
        ({"objective": "unknown"}, "objective"),
        ({"switch_time": -1.0}, "switch_time"),
        ({"brute_force_max_codes": 0}, "brute_force_max_codes"),
        ({"label_mode": "invalid"}, "label_mode"),
        ({"ga_config": "bad"}, "ga_config"),
    ]
    for kwargs, param in bad_cases:
        with pytest.raises(ValueError, match=param):
            build_snapshot_dataset([], **kwargs)  # type: ignore[arg-type]


def test_build_snapshot_dataset_filters_deduplicates_and_round_trips(tmp_path: Path) -> None:
    """AC4: min_cars/max_cars/min_codes filtering, scoped dedup, and save/load round-trip."""
    # Run A: 1-car snapshot (filtered by min_cars), 2-car same-lane snapshot (n_codes=1, filtered
    # by min_codes), 2-car distinct snapshot, 4-car worked example (12 codes), and a 5-car snapshot
    # (filtered by max_cars=4).
    one_car = SnapshotRecord(
        run_id="two_way-hybrid-s1",
        decision_index=0,
        time=5.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(make_vehicle("L1", 5.2),),
        ready=(make_vehicle("L1", 5.2),),
        solver="brute_force",
        code="L",
        decision_time_s=0.0001,
    )
    single_lane_two = SnapshotRecord(
        run_id="two_way-hybrid-s1",
        decision_index=1,
        time=6.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(make_vehicle("L1", 6.2), make_vehicle("L2", 6.8)),
        ready=(make_vehicle("L1", 6.2), make_vehicle("L2", 6.8)),
        solver="brute_force",
        code="LL",
        decision_time_s=0.0001,
    )
    pair_a = SnapshotRecord(
        run_id="two_way-hybrid-s1",
        decision_index=2,
        time=10.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(make_vehicle("L1", 10.2), make_vehicle("U1", 10.5)),
        ready=(make_vehicle("L1", 10.2), make_vehicle("U1", 10.5)),
        solver="brute_force",
        code="LU",
        decision_time_s=0.0002,
    )
    worked, _ = make_worked_example_snapshot()
    worked_in_a = dataclasses.replace(worked, run_id="two_way-hybrid-s1", decision_index=3)
    five_cars = SnapshotRecord(
        run_id="two_way-hybrid-s1",
        decision_index=4,
        time=30.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(
            make_vehicle("L1", 30.1),
            make_vehicle("R1", 30.2),
            make_vehicle("U1", 30.3),
            make_vehicle("D1", 30.4),
            make_vehicle("L2", 30.5),
        ),
        ready=(
            make_vehicle("L1", 30.1),
            make_vehicle("R1", 30.2),
            make_vehicle("U1", 30.3),
            make_vehicle("D1", 30.4),
            make_vehicle("L2", 30.5),
        ),
        solver="brute_force",
        code="LRUDL",
        decision_time_s=0.0005,
    )

    # Run B: identical relative vehicle sequence to pair_a with DIFFERENT vehicle IDs -> deduped;
    # plus same sequence with different switch_time and with different objective -> both kept!
    pair_dup_diff_ids = SnapshotRecord(
        run_id="two_way-fcfs-s2",
        decision_index=0,
        time=50.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(make_vehicle("L99", 50.2), make_vehicle("U88", 50.5)),
        ready=(make_vehicle("L99", 50.2), make_vehicle("U88", 50.5)),
        solver="fcfs",
        code="LU",
        decision_time_s=0.0001,
    )
    pair_diff_st = dataclasses.replace(pair_dup_diff_ids, decision_index=1, switch_time=1.5)
    pair_diff_obj = dataclasses.replace(
        pair_dup_diff_ids, decision_index=2, objective="average_waiting_time"
    )

    dir_a = write_fake_run(
        tmp_path,
        "two_way-hybrid-s1",
        [one_car, single_lane_two, pair_a, worked_in_a, five_cars],
        method="hybrid",
        seed=1,
        two_way=True,
    )
    dir_b = write_fake_run(
        tmp_path,
        "two_way-fcfs-s2",
        [pair_dup_diff_ids, pair_diff_st, pair_diff_obj],
        method="fcfs",
        seed=2,
        arrival_rate=None,
        two_way=True,
    )

    fast_ga = GAConfig(pop_size=10, generations=8, patience=None)
    # brute_force_max_codes=5 -> 2-car snapshots (2 codes) use brute_force, 4-car (12 codes) uses GA
    df = build_snapshot_dataset(
        [dir_a, dir_b],
        min_cars=2,
        max_cars=4,
        min_codes=2,
        deduplicate=True,
        ga_config=fast_ga,
        brute_force_max_codes=5,
        label_mode="hybrid",
    )

    assert list(df.columns) == list(SNAPSHOT_COLUMNS)
    # Kept: pair_a, worked_in_a, pair_diff_st, pair_diff_obj (pair_dup_diff_ids dropped).
    assert list(df["id"]) == [
        "two_way-hybrid-s1-d2",
        "two_way-hybrid-s1-d3",
        "two_way-fcfs-s2-d1",
        "two_way-fcfs-s2-d2",
    ]
    assert all(2 <= n <= 4 for n in df["n_cars"])
    assert all(c >= 2 for c in df["n_codes"])
    assert set(df["label_source"]) == {"brute_force", "ga"}

    # With deduplicate=False, pair_dup_diff_ids is also kept.
    df_no_dedup = build_snapshot_dataset(
        [dir_a, dir_b],
        min_cars=2,
        max_cars=4,
        min_codes=2,
        deduplicate=False,
        ga_config=fast_ga,
        brute_force_max_codes=5,
    )
    assert len(df_no_dedup) == 5
    assert "two_way-fcfs-s2-d0" in set(df_no_dedup["id"])

    # Round-trip through aim.dataset.save_dataset / load_dataset.
    out_path = tmp_path / "data" / "snapshots_two_way.jsonl"
    save_dataset(df, out_path)
    loaded = load_dataset(out_path)

    assert list(loaded.columns) == list(SNAPSHOT_COLUMNS)
    assert len(loaded) == len(df)
    for idx in range(len(df)):
        orig = df.iloc[idx]
        rec = loaded.iloc[idx]
        for col in (
            "id",
            "source",
            "run_id",
            "source_method",
            "seed",
            "decision_index",
            "n_cars",
            "n_codes",
            "two_way",
            "objective",
            "fcfs_code",
            "best_code",
            "label_source",
            "live_solver",
            "live_code",
        ):
            assert rec[col] == orig[col], (idx, col)
        for col in (
            "snapshot_time",
            "crossing_time",
            "switch_time",
            "fcfs_fitness",
            "best_fitness",
            "gain_pct",
            "label_runtime_s",
        ):
            assert rec[col] == pytest.approx(orig[col], abs=1e-9), (idx, col)
        orig_vehs = [Vehicle(**v) for v in orig["vehicles"]]
        rec_vehs = [Vehicle(**v) for v in rec["vehicles"]]
        assert len(rec_vehs) == len(orig_vehs)
        for rv, ov in zip(rec_vehs, orig_vehs, strict=True):
            assert (rv.id, rv.lane, rv.movement) == (ov.id, ov.lane, ov.movement)
            assert rv.arrival_time == pytest.approx(ov.arrival_time, abs=1e-9)
            assert rv.crossing_time == pytest.approx(ov.crossing_time, abs=1e-9)

        # Optional columns: missing values satisfy pd.isna, present values match.
        for opt_col in ("arrival_rate", "optimal_code", "optimal_fitness", "ga_is_optimal"):
            if pd.isna(orig[opt_col]):
                assert pd.isna(rec[opt_col]), (idx, opt_col)
            elif isinstance(orig[opt_col], float):
                assert rec[opt_col] == pytest.approx(orig[opt_col], abs=1e-9), (idx, opt_col)
            else:
                assert rec[opt_col] == orig[opt_col], (idx, opt_col)
        if orig["ga_config"] is None or (
            isinstance(orig["ga_config"], float) and math.isnan(orig["ga_config"])
        ):
            assert pd.isna(rec["ga_config"])
        else:
            assert rec["ga_config"] == orig["ga_config"]
