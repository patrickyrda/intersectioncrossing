"""Tests for aim.controller: config, records, ready times, solver, control loop and logs.

Covers specs/controller.md. Unit tests run without SUMO or traci using a fake SumoEnv;
end-to-end integration tests are marked ``@pytest.mark.sumo``.
"""

import csv
import dataclasses
import importlib
import importlib.abc
import importlib.util
import itertools
import json
import math
import os
import random
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

import aim
import aim.controller as controller
from aim.brute_force import BruteForceResult, brute_force, count_codes
from aim.compatibility import vehicles_conflict
from aim.controller import (
    HYBRID_MAX_CODES,
    MAX_STEPS,
    METHODS,
    RELEASE_LEAD_TIME,
    SOLVERS,
    SWITCH_CLEARANCE,
    TIE_STEP,
    ControllerConfig,
    DecisionRecord,
    RunResult,
    SnapshotRecord,
    VehicleLogRow,
    ready_vehicles,
    run_controller,
    save_run_logs,
    solve_snapshot,
)
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.fitness import SWITCH_TIME, Passage, schedule
from aim.ga import GAConfig, GAResult, run_ga
from aim.generator import generate_batch
from aim.model import STAGE1_LANES, Vehicle, lane_queues
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, SumoError, VehicleRecord, find_sumo
from aim.sumo_network import (
    NetworkConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car in the lane named by the first character of its id."""
    return Vehicle(
        id=id,
        lane=id[0],
        movement="straight",
        arrival_time=arrival,
        crossing_time=crossing,
    )


def predict_fcfs(ready: list[Vehicle], switch_time: float) -> str:
    """Fake Seq2Seq predictor: answer the FCFS code of the ready cars, which is always valid."""
    return fcfs(ready)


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


# --- Constants and frozen dataclasses ----------------------------------------


def test_constants_and_frozen_dataclasses_match_spec() -> None:
    """AC1: public constants and frozen dataclass fields/defaults match the spec."""
    assert METHODS == ("fcfs", "ga", "hybrid", "seq2seq")
    assert SOLVERS == ("fcfs", "ga", "brute_force", "seq2seq")
    assert HYBRID_MAX_CODES == 10_000
    assert TIE_STEP == 0.01
    assert RELEASE_LEAD_TIME == 3.0
    assert SWITCH_CLEARANCE == 0.0
    assert MAX_STEPS == 100_000

    no_default = dataclasses.MISSING
    expected_fields = {
        ControllerConfig: [
            ("method", "fcfs"),
            ("objective", "clearing_time"),
            ("switch_time", SWITCH_TIME),
            ("seed", 0),
            ("ga_config", None),
            ("hybrid_max_codes", HYBRID_MAX_CODES),
            ("release_lead_time", RELEASE_LEAD_TIME),
            ("switch_clearance_s", SWITCH_CLEARANCE),
            ("max_steps", MAX_STEPS),
            ("run_id", None),
            ("arrival_rate", None),
            ("record_snapshots", False),
            ("two_way", None),
            ("hold_when_full", False),
            ("seq2seq_predictor", None),
            ("seq2seq_model_id", None),
        ],
        DecisionRecord: [
            (name, no_default)
            for name in ("run_id", "time", "n_cars", "solver", "code", "decision_time_s")
        ],
        SnapshotRecord: [
            (name, no_default)
            for name in (
                "run_id",
                "decision_index",
                "time",
                "switch_time",
                "objective",
                "uncommitted",
                "ready",
                "solver",
                "code",
                "decision_time_s",
            )
        ],
        VehicleLogRow: [
            (name, no_default)
            for name in (
                "run_id",
                "id",
                "lane",
                "movement",
                "arrival_time",
                "crossing_time",
                "planned_entry_time",
                "entry_time",
                "exit_time",
            )
        ],
        RunResult: [
            *[
                (name, no_default)
                for name in (
                    "run_id",
                    "method",
                    "seed",
                    "arrival_rate",
                    "n_vehicles",
                    "duration_s",
                    "steps_run",
                    "collisions",
                    "teleports",
                    "objective",
                    "switch_time",
                    "crossing_time",
                    "ga_config",
                    "vehicle_log",
                    "queue_log",
                    "decision_log",
                )
            ],
            ("two_way", None),
            ("snapshot_log", no_default),
            ("connecting_length", None),
            ("hold_when_full", False),
            ("seq2seq_model_id", None),
        ],
    }
    for cls, expected in expected_fields.items():
        assert [(f.name, f.default) for f in dataclasses.fields(cls)] == expected
    snapshot_log_field = next(f for f in dataclasses.fields(RunResult) if f.name == "snapshot_log")
    assert snapshot_log_field.default_factory is list
    assert "SnapshotRecord" in controller.__all__
    assert "Seq2SeqPredictorFn" in controller.__all__

    cfg = ControllerConfig()
    assert cfg.method == "fcfs"
    assert cfg.hybrid_max_codes == HYBRID_MAX_CODES
    assert cfg.record_snapshots is False
    assert cfg.two_way is None

    decision = DecisionRecord("fcfs-s0", 1.0, 3, "fcfs", "LUL", 0.001)
    snapshot = SnapshotRecord(
        run_id="fcfs-s0",
        decision_index=0,
        time=1.0,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(car("L1", 10.0),),
        ready=(car("L1", 10.0),),
        solver="fcfs",
        code="L",
        decision_time_s=0.001,
    )
    row = VehicleLogRow("fcfs-s0", "L1", "L", "straight", 10.0, 2.0, 10.0, 10.1, 12.1)
    result = RunResult(
        run_id="fcfs-s0",
        method="fcfs",
        seed=0,
        arrival_rate=0.25,
        n_vehicles=1,
        duration_s=15.0,
        steps_run=150,
        collisions=0,
        teleports=0,
        objective="clearing_time",
        switch_time=1.0,
        crossing_time=2.0,
        ga_config=None,
        vehicle_log=[row],
        queue_log=[(1.0, "L", 1)],
        decision_log=[decision],
    )
    assert result.two_way is None
    assert result.snapshot_log == []
    for instance, attr in (
        (cfg, "method"),
        (decision, "solver"),
        (snapshot, "code"),
        (row, "entry_time"),
        (result, "collisions"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, attr, "mutated")


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"method": "brute_force"}, "method"),
        ({"method": ""}, "method"),
        ({"method": None}, "method"),
        ({"objective": "throughput"}, "objective"),
        ({"objective": None}, "objective"),
        ({"switch_time": -0.1}, "switch_time"),
        ({"switch_time": math.nan}, "switch_time"),
        ({"switch_time": math.inf}, "switch_time"),
        ({"switch_time": -math.inf}, "switch_time"),
        ({"switch_time": True}, "switch_time"),
        ({"seed": 1.5}, "seed"),
        ({"seed": "0"}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": None}, "seed"),
        ({"ga_config": {"pop_size": 10}}, "ga_config"),
        ({"ga_config": "default"}, "ga_config"),
        ({"hybrid_max_codes": 0}, "hybrid_max_codes"),
        ({"hybrid_max_codes": -5}, "hybrid_max_codes"),
        ({"hybrid_max_codes": 1.5}, "hybrid_max_codes"),
        ({"hybrid_max_codes": True}, "hybrid_max_codes"),
        ({"release_lead_time": -0.5}, "release_lead_time"),
        ({"release_lead_time": math.nan}, "release_lead_time"),
        ({"release_lead_time": math.inf}, "release_lead_time"),
        ({"release_lead_time": False}, "release_lead_time"),
        ({"switch_clearance_s": -0.1}, "switch_clearance_s"),
        ({"switch_clearance_s": math.nan}, "switch_clearance_s"),
        ({"switch_clearance_s": math.inf}, "switch_clearance_s"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_steps": -10}, "max_steps"),
        ({"max_steps": 10.0}, "max_steps"),
        ({"max_steps": True}, "max_steps"),
        ({"run_id": ""}, "run_id"),
        ({"run_id": "   "}, "run_id"),
        ({"run_id": "a/b"}, "run_id"),
        ({"run_id": "a\\b"}, "run_id"),
        ({"run_id": 123}, "run_id"),
        ({"arrival_rate": 0.0}, "arrival_rate"),
        ({"arrival_rate": -0.2}, "arrival_rate"),
        ({"arrival_rate": math.nan}, "arrival_rate"),
        ({"arrival_rate": math.inf}, "arrival_rate"),
        ({"arrival_rate": True}, "arrival_rate"),
        ({"method": "seq2seq"}, "seq2seq_predictor"),
        ({"seq2seq_predictor": "v1"}, "seq2seq_predictor"),
        ({"seq2seq_model_id": ""}, "seq2seq_model_id"),
        ({"seq2seq_model_id": "models/v1"}, "seq2seq_model_id"),
        ({"seq2seq_model_id": "models\\v1"}, "seq2seq_model_id"),
        ({"seq2seq_model_id": 1}, "seq2seq_model_id"),
    ],
)
def test_controller_config_rejects_invalid_values(overrides: dict[str, object], field: str) -> None:
    """AC2: invalid ControllerConfig fields raise ValueError naming the faulty field."""
    with pytest.raises(ValueError, match=field):
        ControllerConfig(**overrides)  # type: ignore[arg-type]


def test_controller_config_accepts_boundary_values() -> None:
    """Boundary values (zeros, min ints, custom GAConfig and metadata) are accepted."""
    ga_cfg = GAConfig(pop_size=10, generations=5, seed=7)
    cfg = ControllerConfig(
        method="hybrid",
        objective="average_waiting_time",
        switch_time=0.0,
        seed=-1,
        ga_config=ga_cfg,
        hybrid_max_codes=1,
        release_lead_time=0.0,
        switch_clearance_s=0.0,
        max_steps=1,
        run_id="hybrid-test_1",
        arrival_rate=0.05,
    )
    assert cfg.method == "hybrid"
    assert cfg.ga_config is ga_cfg
    assert cfg.run_id == "hybrid-test_1"


# --- ready_vehicles ----------------------------------------------------------


def test_ready_vehicles_mid_run_worked_example() -> None:
    """AC3, T35 AC1: mid-run worked examples (stages 1 and 2) in input order."""
    u1 = car("U1", 20.5)
    l2 = car("L2", 21.0)
    vehicles = [u1, l2]
    passages = [Passage(car("L1", 19.0), 19.0, 21.0)]

    ready = ready_vehicles(vehicles, now=20.0, passages=passages, switch_time=1.0)

    assert [v.id for v in ready] == ["U1", "L2"]
    assert ready[0].arrival_time == pytest.approx(22.0)
    assert ready[1].arrival_time == pytest.approx(21.0)
    assert [v.crossing_time for v in ready] == [2.0, 2.0]

    # Stage 2: R1 is compatible with L1, so it is not delayed; L2 turns left behind L1.
    vehicles = [u1, car("R1", 20.2), dataclasses.replace(l2, movement="left")]
    ready = ready_vehicles(vehicles, now=20.0, passages=passages, switch_time=1.0)
    assert [v.arrival_time for v in ready] == pytest.approx([22.0, 20.2, 21.0])


def test_ready_vehicles_preserves_strictly_increasing_future_arrivals() -> None:
    """AC3: with passages=[] and arrivals >= now strictly increasing per lane, keep originals."""
    # Include a gap smaller than TIE_STEP (20.005 - 20.0 = 0.005 < 0.01): still strictly > prev.
    vehicles = [car("U1", 20.0), car("L1", 20.0), car("L2", 20.005), car("U2", 21.5)]

    ready = ready_vehicles(vehicles, now=20.0, passages=[], switch_time=1.0)

    assert ready == vehicles


def test_ready_vehicles_tie_rule_preserves_lane_order_l9_before_l10() -> None:
    """AC3: L9 and L10 both arrived before now get now and now + TIE_STEP, keeping L9 first."""
    # Pass L10 first in the input list to verify input order is preserved while L9 stays ahead.
    l10 = car("L10", 16.0)
    l9 = car("L9", 15.0)
    vehicles = [l10, l9]

    ready = ready_vehicles(vehicles, now=20.0, passages=[], switch_time=1.0)

    assert [v.id for v in ready] == ["L10", "L9"]
    ready_by_id = {v.id: v.arrival_time for v in ready}
    assert ready_by_id["L9"] == pytest.approx(20.0)
    assert ready_by_id["L10"] == pytest.approx(20.0 + TIE_STEP)
    assert [v.id for v in lane_queues(ready)["L"]] == ["L9", "L10"]


def test_ready_vehicles_invariants_on_random_inputs_and_empty() -> None:
    """AC3 & AC4: lower bounds, strict per-lane ordering, copies in input order, no mutation."""
    assert ready_vehicles([], now=0.0, passages=[], switch_time=1.0) == []

    rng = random.Random(17)
    for _ in range(50):
        n_l = rng.randint(0, 6)
        n_u = rng.randint(0, 6)
        vehicles: list[Vehicle] = []
        for idx in range(1, n_l + 1):
            vehicles.append(car(f"L{idx}", round(rng.uniform(0.0, 30.0), 2)))
        for idx in range(1, n_u + 1):
            vehicles.append(car(f"U{idx}", round(rng.uniform(0.0, 30.0), 2)))
        rng.shuffle(vehicles)
        snapshot = list(vehicles)

        now = round(rng.uniform(0.0, 25.0), 2)
        switch_time = round(rng.uniform(0.0, 3.0), 2)
        if rng.random() < 0.5:
            last_lane, free_at = None, None
            passages = []
        else:
            last_lane = rng.choice(STAGE1_LANES)
            free_at = round(rng.uniform(0.0, 25.0), 2)
            passages = [Passage(car(f"{last_lane}0", 0.0), free_at - 2.0, free_at)]

        ready = ready_vehicles(vehicles, now, passages, switch_time)

        assert vehicles == snapshot
        assert [v.id for v in ready] == [v.id for v in vehicles]
        for orig, copy in zip(vehicles, ready, strict=True):
            assert copy is not orig
            assert copy.arrival_time >= now
            assert copy.arrival_time >= orig.arrival_time
            if free_at is not None:
                gap = 0.0 if orig.lane == last_lane else switch_time
                assert copy.arrival_time >= free_at + gap - 1e-12

        orig_queues = lane_queues(vehicles)
        ready_queues = lane_queues(ready)
        for lane, orig_q in orig_queues.items():
            ready_q = ready_queues[lane]
            assert [v.id for v in ready_q] == [v.id for v in orig_q]
            assert all(
                behind.arrival_time > ahead.arrival_time
                for ahead, behind in itertools.pairwise(ready_q)
            )


@pytest.mark.parametrize(
    ("kwargs", "param"),
    [
        ({"now": -0.1}, "now"),
        ({"now": math.nan}, "now"),
        ({"now": math.inf}, "now"),
        ({"now": True}, "now"),
        ({"passages": [Passage(car("U1", 8.0), 8.0, math.nan)]}, "passages"),
        ({"switch_time": -1.0}, "switch_time"),
        ({"switch_time": math.nan}, "switch_time"),
        ({"switch_time": math.inf}, "switch_time"),
        ({"switch_time": False}, "switch_time"),
    ],
)
def test_ready_vehicles_invalid_parameters_raise_naming_param(
    kwargs: dict[str, object], param: str
) -> None:
    """AC4: invalid parameters to ready_vehicles raise ValueError naming the parameter."""
    base: dict[str, object] = {
        "now": 10.0,
        "passages": [],
        "switch_time": 1.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=param):
        ready_vehicles([car("L1", 5.0)], **base)  # type: ignore[arg-type]


def test_ready_copies_give_the_schedule_that_follows_the_passages() -> None:
    """T35 AC2: planning 8 ready copies after 4 passages equals scheduling the 12 real cars."""
    for seed in range(50):
        batch = generate_batch(12, seed, two_way=True)
        first_come = decode(fcfs(batch), batch)
        held = first_come[4:]
        code = "".join(random.Random(seed).sample([v.lane for v in held], k=8))

        ready = ready_vehicles(held, now=0.0, passages=schedule(first_come[:4]), switch_time=1.0)

        planned = schedule(decode(code, ready), switch_time=1.0)
        real = schedule(first_come[:4] + decode(code, held), switch_time=1.0)[4:]
        assert [p.vehicle.id for p in planned] == [p.vehicle.id for p in real]
        assert [p.entry_time for p in planned] == pytest.approx([p.entry_time for p in real])


# --- solve_snapshot ----------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "expected_solver"),
    [("fcfs", "fcfs"), ("ga", "ga"), ("hybrid", "brute_force"), ("seq2seq", "seq2seq")],
)
def test_solve_snapshot_empty_vehicles(method: str, expected_solver: str) -> None:
    """AC5: empty snapshot returns ('', solver, [], 0.0), with 'brute_force' for 'hybrid'."""
    cfg = ControllerConfig(method=method, seq2seq_predictor=predict_fcfs)
    code, solver, order, dt = solve_snapshot([], cfg)
    assert code == ""
    assert solver == expected_solver
    assert solver in SOLVERS
    assert order == []
    assert dt == 0.0


def test_solve_snapshot_validation_errors() -> None:
    """AC5: negative/invalid decision_index and mismatched ready raise ValueError naming them."""
    cfg = ControllerConfig(method="fcfs")
    vehicles = [car("L1", 10.0), car("U1", 10.5)]

    for bad_idx in (-1, -100, 1.5, True):
        with pytest.raises(ValueError, match="decision_index"):
            solve_snapshot(vehicles, cfg, decision_index=bad_idx)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="decision_index"):
        solve_snapshot([], cfg, decision_index=-1)

    mismatched_readies = [
        [car("L1", 10.0)],  # missing U1
        [car("L1", 10.0), car("U2", 10.5)],  # wrong id
        [
            car("L1", 10.0),
            Vehicle(id="U1", lane="L", movement="straight", arrival_time=10.5, crossing_time=2.0),
        ],  # wrong lane for U1
        [car("L1", 10.0), car("L1", 11.0)],  # duplicate id
    ]
    for bad_ready in mismatched_readies:
        with pytest.raises(ValueError, match="ready"):
            solve_snapshot(vehicles, cfg, ready=bad_ready)

    with pytest.raises(ValueError, match="ready"):
        solve_snapshot([], cfg, ready=[car("L1", 10.0)])


def test_solve_snapshot_worked_example_and_determinism() -> None:
    """AC5 & AC7: worked example returns LUL (fcfs), LLU (ga/hybrid) and is deterministic."""
    vehicles = [car("L1", 10.0), car("U1", 10.5), car("L2", 11.0)]
    snapshot = list(vehicles)

    expected = [
        ("fcfs", "LUL", "fcfs"),
        ("ga", "LLU", "ga"),
        ("hybrid", "LLU", "brute_force"),
    ]
    for method, expected_code, expected_solver in expected:
        cfg = ControllerConfig(method=method, switch_time=1.0, seed=42)
        first = solve_snapshot(vehicles, cfg, decision_index=3)
        second = solve_snapshot(vehicles, cfg, decision_index=3)

        assert first[:3] == second[:3]
        code, solver, order, dt = first
        assert code == expected_code
        assert solver == expected_solver
        assert solver in SOLVERS
        assert dt >= 0.0
        assert order == decode(expected_code, vehicles)

    assert vehicles == snapshot


def test_solve_snapshot_mid_run_worked_example() -> None:
    """AC6 & AC7: mid-run worked example gives LU for ga/hybrid (on ready) and UL for fcfs."""
    vehicles = [car("U1", 20.5), car("L2", 21.0)]
    passages = [Passage(car("L1", 19.0), 19.0, 21.0)]
    ready = ready_vehicles(vehicles, now=20.0, passages=passages, switch_time=1.0)
    vehicles_snap = list(vehicles)
    ready_snap = list(ready)

    for method, expected_code, expected_solver in (
        ("fcfs", "UL", "fcfs"),
        ("ga", "LU", "ga"),
        ("hybrid", "LU", "brute_force"),
    ):
        cfg = ControllerConfig(method=method, switch_time=1.0, seed=0)
        code, solver, order, dt = solve_snapshot(vehicles, cfg, decision_index=1, ready=ready)
        assert code == expected_code
        assert solver == expected_solver
        assert order == decode(expected_code, ready)
        assert dt >= 0.0

    assert vehicles == vehicles_snap
    assert ready == ready_snap


def test_solve_snapshot_ga_overrides_config_fields_and_uses_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC6: GA runs on ready with objective, switch_time and seed + decision_index overridden."""
    vehicles = [car("U1", 20.5), car("L2", 21.0)]
    passages = [Passage(car("L1", 19.0), 19.0, 21.0)]
    ready = ready_vehicles(vehicles, now=20.0, passages=passages, switch_time=1.5)
    base_ga = GAConfig(
        pop_size=12,
        generations=7,
        objective="clearing_time",
        switch_time=9.0,
        seed=999,
    )
    cfg = ControllerConfig(
        method="ga",
        objective="average_waiting_time",
        switch_time=1.5,
        seed=10,
        ga_config=base_ga,
    )

    seen: dict[str, object] = {}

    def spy_run_ga(vehs: list[Vehicle], config: GAConfig | None = None) -> GAResult:
        seen["vehicles"] = vehs
        seen["config"] = config
        return run_ga(vehs, config)

    monkeypatch.setattr(controller, "run_ga", spy_run_ga)

    code, solver, order, dt = solve_snapshot(vehicles, cfg, decision_index=4, ready=ready)

    assert solver == "ga"
    assert dt >= 0.0
    assert order == decode(code, ready)
    assert seen["vehicles"] == ready
    eff = seen["config"]
    assert isinstance(eff, GAConfig)
    assert eff.pop_size == 12
    assert eff.generations == 7
    assert eff.objective == "average_waiting_time"
    assert eff.switch_time == 1.5
    assert eff.seed == 14


def test_solve_snapshot_hybrid_switches_between_brute_force_and_ga(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC6: hybrid uses brute_force with max_codes when <= limit, GA otherwise (never raises)."""
    vehicles = [car("L1", 10.0), car("U1", 10.5), car("L2", 11.0)]
    assert count_codes(vehicles) == 3

    # Below / at threshold -> brute_force receives ready and max_codes=config.hybrid_max_codes.
    bf_calls: list[dict[str, object]] = []

    def spy_bf(
        vehs: list[Vehicle],
        objective: str = "clearing_time",
        switch_time: float = SWITCH_TIME,
        max_codes: int = 1_000_000,
    ) -> BruteForceResult:
        bf_calls.append(
            {
                "vehicles": vehs,
                "objective": objective,
                "switch_time": switch_time,
                "max_codes": max_codes,
            }
        )
        return brute_force(vehs, objective=objective, switch_time=switch_time, max_codes=max_codes)

    monkeypatch.setattr(controller, "brute_force", spy_bf)
    passages = [Passage(car("L0", 8.0), 8.0, 10.0)]
    ready = ready_vehicles(vehicles, now=10.0, passages=passages, switch_time=1.0)
    cfg_bf = ControllerConfig(
        method="hybrid", objective="average_waiting_time", switch_time=1.0, hybrid_max_codes=3
    )
    code, solver, order, _ = solve_snapshot(vehicles, cfg_bf, ready=ready)
    assert solver == "brute_force"
    assert order == decode(code, ready)
    assert len(bf_calls) == 1
    assert bf_calls[0] == {
        "vehicles": ready,
        "objective": "average_waiting_time",
        "switch_time": 1.0,
        "max_codes": 3,
    }

    # Above threshold (3 > 2) -> GA fallback.
    cfg_small_limit = ControllerConfig(method="hybrid", hybrid_max_codes=2, seed=0)
    code_ga, solver_ga, order_ga, dt_ga = solve_snapshot(vehicles, cfg_small_limit)
    assert solver_ga == "ga"
    assert code_ga == "LLU"
    assert order_ga == decode(code_ga, vehicles)
    assert dt_ga >= 0.0

    # Large snapshot (20 cars: 10 L + 10 U -> 184,756 codes > 10,000) never raises.
    large = [car(f"L{i}", float(i)) for i in range(1, 11)] + [
        car(f"U{i}", float(i) + 0.5) for i in range(1, 11)
    ]
    assert count_codes(large) > HYBRID_MAX_CODES
    cfg_large = ControllerConfig(
        method="hybrid",
        ga_config=GAConfig(pop_size=10, generations=5, patience=None),
        seed=0,
    )
    code_large, solver_large, order_large, dt_large = solve_snapshot(large, cfg_large)
    assert solver_large == "ga"
    assert order_large == decode(code_large, large)
    assert dt_large >= 0.0


@pytest.mark.parametrize(
    ("predicted", "expected_code", "expected_solver", "expected_logs"),
    [("LU", "LU", "seq2seq", []), ("LL", "UL", "fcfs", ["WARNING"])],
)
def test_solve_snapshot_seq2seq_valid_code_and_fcfs_fallback(
    predicted: str,
    expected_code: str,
    expected_solver: str,
    expected_logs: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T47 AC2: a valid prediction is kept; an invalid one logs a warning and gives FCFS."""
    vehicles = [car("U1", 20.5), car("L2", 21.0)]
    passages = [Passage(car("L1", 19.0), 19.0, 21.0)]
    ready = ready_vehicles(vehicles, now=20.0, passages=passages, switch_time=1.5)
    assert (fcfs(vehicles), fcfs(ready)) == ("UL", "LU")  # the fallback must use vehicles
    calls: list[tuple[list[Vehicle], float]] = []

    def predictor(cars: list[Vehicle], switch_time: float) -> str:
        """Record the arguments and answer the code of the test case."""
        calls.append((cars, switch_time))
        return predicted

    cfg = ControllerConfig(method="seq2seq", switch_time=1.5, seq2seq_predictor=predictor)
    code, solver, order, dt = solve_snapshot(vehicles, cfg, ready=ready)

    assert (code, solver) == (expected_code, expected_solver)
    assert order == decode(expected_code, ready)
    assert dt > 0.0
    assert calls == [(ready, 1.5)]
    assert [r.levelname for r in caplog.records] == expected_logs


# --- Import without traci ----------------------------------------------------


def test_importing_controller_does_not_import_traci(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC8: a fresh import of aim.controller (and aim.sumo_env) never tries to import traci."""
    recorder = TraciImportRecorder()
    for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    monkeypatch.delitem(sys.modules, "aim.controller")
    monkeypatch.delitem(sys.modules, "aim.sumo_env", raising=False)
    monkeypatch.delattr(aim, "controller", raising=False)
    monkeypatch.delattr(aim, "sumo_env", raising=False)

    fresh = importlib.import_module("aim.controller")

    assert fresh is not controller
    assert recorder.attempts == []


# --- Fake SumoEnv for control-loop unit tests --------------------------------


@dataclasses.dataclass
class FakeCar:
    """One scripted vehicle in ``FakeSumoEnv``."""

    vehicle: Vehicle
    detect_time: float
    passing_time: float = 2.0
    holdable: bool = True
    entry_time: float | None = None
    exit_time: float | None = None
    held: bool = False
    released_at: float | None = None
    detected: bool = False


class FakeSumoEnv:
    """Minimal deterministic test double matching ``SumoEnv``'s public interface."""

    def __init__(
        self,
        cars: list[FakeCar],
        *,
        step_length: float = 0.1,
        start_time: float = 0.0,
        is_running: bool = True,
        collisions: int = 0,
        teleports: int = 0,
        extra_junction_cars: dict[str, tuple[str, float]] | None = None,
    ) -> None:
        self._cars = {c.vehicle.id: c for c in cars}
        self._step_length = step_length
        self._time = start_time
        self._running = is_running
        self._total_collisions = collisions
        self._total_teleports = teleports
        # Maps veh_id -> (lane, clear_time) for external vehicles occupying J.
        self._extra_junction = dict(extra_junction_cars or {})
        self._queue_log: list[tuple[float, str, int]] = []
        self.start_calls = 0
        self.close_calls = 0
        self.hold_calls: list[tuple[float, str, bool]] = []
        self.release_calls: list[tuple[float, str, list[str]]] = []

    def _require_running(self) -> None:
        if not self._running:
            raise SumoError("FakeSumoEnv is not running")

    def start(self) -> None:
        self.start_calls += 1
        self._running = True

    def close(self) -> None:
        self.close_calls += 1
        self._running = False

    @property
    def total_collisions(self) -> int:
        return self._total_collisions

    @property
    def total_teleports(self) -> int:
        return self._total_teleports

    def is_done(self) -> bool:
        self._require_running()
        cars_done = all(c.exit_time is not None for c in self._cars.values())
        extra_done = all(
            self._time + 1e-9 >= clear_t for _, clear_t in self._extra_junction.values()
        )
        return cars_done and extra_done

    def step(self) -> StepInfo:
        self._require_running()
        self._time = round(self._time + self._step_length, 6)
        t = self._time

        for car_state in self._cars.values():
            if not car_state.detected and t + 1e-9 >= car_state.detect_time:
                car_state.detected = True

            if car_state.detected and car_state.entry_time is None and not car_state.held:
                earliest = car_state.vehicle.arrival_time
                if car_state.released_at is not None:
                    earliest = max(earliest, car_state.released_at)
                if t + 1e-9 >= earliest:
                    car_state.entry_time = t

            if (
                car_state.entry_time is not None
                and car_state.exit_time is None
                and t + 1e-9 >= car_state.entry_time + car_state.passing_time
            ):
                car_state.exit_time = t

        queue_lengths = {
            lane: sum(
                1
                for c in self._cars.values()
                if c.detected and c.entry_time is None and c.held and c.vehicle.lane == lane
            )
            for lane in STAGE1_LANES
        }
        for lane in STAGE1_LANES:
            self._queue_log.append((t, lane, queue_lengths[lane]))

        remaining = sum(1 for c in self._cars.values() if c.exit_time is None)
        return StepInfo(
            time=t,
            queue_lengths=queue_lengths,
            collisions=0,
            teleports=0,
            min_expected=remaining,
        )

    def waiting_vehicles(self) -> list[Vehicle]:
        self._require_running()
        waiting = [c.vehicle for c in self._cars.values() if c.detected and c.entry_time is None]
        return sorted(waiting, key=lambda v: (v.arrival_time, v.id))

    def junction_vehicles(self) -> list[str]:
        self._require_running()
        active = [
            c.vehicle.id
            for c in self._cars.values()
            if c.entry_time is not None and c.exit_time is None
        ]
        for vid, (_, clear_t) in self._extra_junction.items():
            if self._time + 1e-9 < clear_t:
                active.append(vid)
        return sorted(active)

    def hold_vehicle(self, veh_id: str) -> bool:
        self._require_running()
        car_state = self._cars.get(veh_id)
        if car_state is None or not car_state.holdable or car_state.entry_time is not None:
            self.hold_calls.append((self._time, veh_id, False))
            return False
        car_state.held = True
        self.hold_calls.append((self._time, veh_id, True))
        return True

    def release_vehicle(self, veh_id: str) -> None:
        self._require_running()
        self.release_calls.append((self._time, veh_id, self.junction_vehicles()))
        car_state = self._cars.get(veh_id)
        if car_state is not None:
            car_state.held = False
            car_state.released_at = self._time

    def vehicle_records(self) -> list[VehicleRecord]:
        records = [
            VehicleRecord(
                id=c.vehicle.id,
                lane=c.vehicle.lane,
                movement=c.vehicle.movement,
                arrival_time=c.vehicle.arrival_time,
                crossing_time=c.vehicle.crossing_time,
                entry_time=c.entry_time,
                exit_time=c.exit_time,
            )
            for c in self._cars.values()
            if c.detected
        ]
        for vid, (lane, clear_t) in self._extra_junction.items():
            records.append(
                VehicleRecord(
                    id=vid,
                    lane=lane,
                    movement="straight",
                    arrival_time=0.0,
                    crossing_time=2.0,
                    entry_time=0.0,
                    exit_time=clear_t if self._time + 1e-9 >= clear_t else None,
                )
            )
        return sorted(records, key=lambda r: (r.arrival_time, r.id))

    def queue_records(self) -> list[tuple[float, str, int]]:
        return list(self._queue_log)


# --- run_controller (fake SumoEnv) -------------------------------------------


@pytest.mark.parametrize(
    ("method", "expected_solver"),
    [("ga", "ga"), ("hybrid", "brute_force")],
)
def test_run_controller_worked_example_ga_and_hybrid(method: str, expected_solver: str) -> None:
    """T18 AC1: worked example triggers 3 replans, platoons L1+L2, holds U1, records plan times."""
    cars = [
        FakeCar(car("L1", 10.0), detect_time=0.4, passing_time=2.0),
        FakeCar(car("U1", 10.5), detect_time=0.7, passing_time=2.0),
        FakeCar(car("L2", 11.0), detect_time=1.0, passing_time=2.4),  # exits at 13.4
    ]
    env = FakeSumoEnv(cars)
    cfg = ControllerConfig(
        method=method,
        switch_time=1.0,
        release_lead_time=3.0,
        switch_clearance_s=0.0,
        seed=0,
    )

    result = run_controller(env, cfg)  # type: ignore[arg-type]

    assert [d.n_cars for d in result.decision_log] == [1, 2, 3]
    assert [d.code for d in result.decision_log] == ["L", "LU", "LLU"]
    assert all(d.solver == expected_solver for d in result.decision_log)

    # Release order: L1 at 7.0, L2 platooned at 8.0, U1 held until L2 clears J at 13.4.
    assert [(t, vid) for t, vid, _ in env.release_calls] == [
        (7.0, "L1"),
        (8.0, "L2"),
        (13.4, "U1"),
    ]

    # vehicle_log sorted by (arrival_time, id) with exact planned_entry_time from the last plan.
    assert [row.id for row in result.vehicle_log] == ["L1", "U1", "L2"]
    planned = {row.id: row.planned_entry_time for row in result.vehicle_log}
    assert planned == {
        "L1": pytest.approx(10.0),
        "L2": pytest.approx(12.0),
        "U1": pytest.approx(15.0),
    }
    assert result.n_vehicles == 3
    assert result.collisions == 0
    assert result.teleports == 0


def test_run_controller_stage_2_worked_example_releases_compatible_car_first() -> None:
    """T36 AC1: R1, compatible with L1 and U1, is released before U1, which waits for L1."""
    right_turn = dataclasses.replace(car("R1", 11.0), movement="right")
    cars = [
        FakeCar(car("L1", 10.0), detect_time=0.4, passing_time=1.4),  # clears J at 11.4
        FakeCar(car("U1", 10.5), detect_time=0.7, passing_time=1.4),
        FakeCar(right_turn, detect_time=1.0, passing_time=1.4),  # still in J at 11.4
    ]
    env = FakeSumoEnv(cars)

    result = run_controller(env, ControllerConfig(method="fcfs"))  # type: ignore[arg-type]

    assert result.decision_log[-1].code == "LUR"
    assert [(t, vid) for t, vid, _ in env.release_calls] == [
        (7.0, "L1"),
        (8.0, "R1"),
        (11.4, "U1"),
    ]


@pytest.mark.parametrize(
    ("method", "expected_code", "expected_planned"),
    [
        ("ga", "LU", {"L2": 21.0, "U1": 24.0}),
        ("hybrid", "LU", {"L2": 21.0, "U1": 24.0}),
        ("fcfs", "UL", {"U1": 22.0, "L2": 25.0}),
    ],
)
def test_run_controller_mid_run_replan_from_committed_car_in_junction(
    method: str, expected_code: str, expected_planned: dict[str, float]
) -> None:
    """T18 AC2: mid-run replan uses the committed car in J (passages = [L1: 19.0 -> 21.0])."""
    # L1 detected at 15.0, released at 16.0, enters J at 19.0, still in J at 20.0 (exits at 21.5).
    cars = [
        FakeCar(car("L1", 19.0), detect_time=15.0, passing_time=2.5),
        FakeCar(car("U1", 20.5), detect_time=20.0, passing_time=2.0),
        FakeCar(car("L2", 21.0), detect_time=20.0, passing_time=2.0),
    ]
    env = FakeSumoEnv(cars, start_time=14.9)
    cfg = ControllerConfig(method=method, switch_time=1.0, release_lead_time=3.0, seed=0)

    result = run_controller(env, cfg)  # type: ignore[arg-type]

    # First replan at 15.0 (before any car crossed: passages = []), second at 20.0.
    assert len(result.decision_log) == 2
    assert result.decision_log[0].time == pytest.approx(15.0)
    assert result.decision_log[0].code == "L"
    assert result.decision_log[1].time == pytest.approx(20.0)
    assert result.decision_log[1].code == expected_code

    released_order = [vid for _, vid, _ in env.release_calls]
    if method in ("ga", "hybrid"):
        assert released_order == ["L1", "L2", "U1"]
    else:
        assert released_order == ["L1", "U1", "L2"]

    by_id = {row.id: row for row in result.vehicle_log}
    assert by_id["L1"].planned_entry_time == pytest.approx(19.0)
    for vid, expected_t in expected_planned.items():
        assert by_id[vid].planned_entry_time == pytest.approx(expected_t)
    # Original arrival_time is preserved in vehicle_log (never overwritten by ready time).
    assert by_id["U1"].arrival_time == pytest.approx(20.5)
    assert by_id["L2"].arrival_time == pytest.approx(21.0)


def test_run_controller_mid_run_uses_last_crossed_and_ready_lead_time() -> None:
    """T18 AC2: with no committed car, passages come from crossed; lead-time uses ready time."""
    # L1 enters at 19.0, exits at 19.8 -> committed_order empty at 20.0, crossed=[L1: 19.0 -> 21.0].
    # L2 arrives at 20.2 but ready time is 21.0; with lead=0.5 it waits until 20.5 (not 20.0).
    cars = [
        FakeCar(car("L1", 19.0), detect_time=15.0, passing_time=0.8),
        FakeCar(car("U1", 20.5), detect_time=20.0, passing_time=1.0),
        FakeCar(car("L2", 20.2), detect_time=20.0, passing_time=1.0),
    ]
    env = FakeSumoEnv(cars, start_time=14.9)
    cfg = ControllerConfig(method="hybrid", switch_time=1.0, release_lead_time=0.5, seed=0)

    result = run_controller(env, cfg)  # type: ignore[arg-type]

    assert result.decision_log[1].code == "LU"
    release_times = {vid: t for t, vid, _ in env.release_calls}
    assert release_times["L2"] == pytest.approx(20.5)
    by_id = {row.id: row for row in result.vehicle_log}
    assert by_id["L2"].arrival_time == pytest.approx(20.2)
    assert by_id["L2"].planned_entry_time == pytest.approx(21.0)


def test_run_controller_safety_interlock_and_switch_clearance() -> None:
    """T18 AC3: interlock blocks opposite lane while busy and enforces switch_clearance_s."""
    cars = [
        FakeCar(car("L1", 2.0), detect_time=0.5, passing_time=2.0),  # clears at 4.0
        FakeCar(car("U1", 2.5), detect_time=0.5, passing_time=2.0),  # wait >= 4.0 + 1.5 = 5.5
        FakeCar(car("L2", 6.0), detect_time=5.0, passing_time=1.5),  # wait >= U1 exit + 1.5
    ]
    env = FakeSumoEnv(cars)
    cfg = ControllerConfig(
        method="fcfs",
        switch_time=1.0,
        release_lead_time=3.0,
        switch_clearance_s=1.5,
    )

    result = run_controller(env, cfg)  # type: ignore[arg-type]

    # Never two releases from different lanes at the same step.
    by_time: dict[float, set[str]] = {}
    for t, vid, in_j in env.release_calls:
        lane = vid[0]
        by_time.setdefault(t, set()).add(lane)
        assert all(j_vid[0] == lane for j_vid in in_j)
    assert all(len(lanes) == 1 for lanes in by_time.values())

    records = {r.id: r for r in result.vehicle_log}
    release_t = {vid: t for t, vid, _ in env.release_calls}
    assert records["L1"].exit_time is not None
    assert records["U1"].exit_time is not None
    assert release_t["U1"] >= records["L1"].exit_time + 1.5 - 1e-9
    assert release_t["L2"] >= records["U1"].exit_time + 1.5 - 1e-9

    # An external vehicle occupying J from lane U blocks releasing lane L until J is empty.
    env_blocked = FakeSumoEnv(
        [FakeCar(car("L1", 1.0), detect_time=0.2, passing_time=1.0)],
        extra_junction_cars={"U_ext": ("U", 3.0)},
    )
    run_controller(env_blocked, ControllerConfig(method="fcfs", release_lead_time=3.0))  # type: ignore[arg-type]
    assert env_blocked.release_calls[0][0] == pytest.approx(3.0)
    assert env_blocked.release_calls[0][2] == []


def test_run_controller_committed_never_reheld_and_quiet_steps_do_not_replan() -> None:
    """T18 AC4: committed/unholdable cars are never re-held; quiet steps trigger no replan."""
    cars = [
        FakeCar(car("L1", 1.0), detect_time=0.2, passing_time=2.0, holdable=False),
        FakeCar(car("L2", 4.0), detect_time=0.5, passing_time=2.0),
        FakeCar(car("U1", 8.0), detect_time=5.0, passing_time=2.0),
    ]
    env = FakeSumoEnv(cars)
    cfg = ControllerConfig(method="fcfs", release_lead_time=3.0)

    result = run_controller(env, cfg)  # type: ignore[arg-type]

    # Each car is passed to hold_vehicle exactly once on first detection, never again.
    held_ids = [vid for _, vid, _ in env.hold_calls]
    assert held_ids == ["L1", "L2", "U1"]
    assert env.hold_calls[0][2] is False  # L1 unholdable -> immediately committed

    # Replans happen only at t=0.5 (L2) and t=5.0 (U1); L1 was committed, quiet steps skip replan.
    assert [d.time for d in result.decision_log] == [pytest.approx(0.5), pytest.approx(5.0)]
    assert result.steps_run > 20


def test_run_controller_defaults_lifecycle_errors_max_steps_empty_and_ga_config() -> None:
    """T18 AC5: config=None, run_id, no start/close, SumoError, max_steps, 0-step and ga_config."""
    # Stopped env raises SumoError without calling start/close.
    stopped_env = FakeSumoEnv([], is_running=False)
    with pytest.raises(SumoError):
        run_controller(stopped_env)  # type: ignore[arg-type]
    assert stopped_env.start_calls == 0 and stopped_env.close_calls == 0

    # 0-step / 0-vehicle run with config=None.
    empty_env = FakeSumoEnv([])
    empty_res = run_controller(empty_env)  # type: ignore[arg-type]
    assert empty_env.start_calls == 0 and empty_env.close_calls == 0
    assert empty_res.run_id == "fcfs-s0"
    assert empty_res.method == "fcfs"
    assert empty_res.duration_s == 0.0
    assert empty_res.steps_run == 0
    assert empty_res.n_vehicles == 0
    assert empty_res.crossing_time is None
    assert empty_res.ga_config is None
    assert empty_res.vehicle_log == []
    assert empty_res.decision_log == []

    # max_steps stops early.
    long_env = FakeSumoEnv([FakeCar(car("L1", 50.0), detect_time=0.2)])
    capped = run_controller(long_env, ControllerConfig(max_steps=5, run_id="capped"))  # type: ignore[arg-type]
    assert capped.run_id == "capped"
    assert capped.steps_run == 5
    assert capped.duration_s == pytest.approx(0.5)

    # ga_config is asdict of effective base GAConfig for ga/hybrid, None for fcfs.
    base_ga = GAConfig(pop_size=14, generations=9, seed=999, switch_time=7.0)
    expected_eff = asdict(
        dataclasses.replace(base_ga, objective="average_waiting_time", switch_time=1.5, seed=4)
    )
    for method in ("ga", "hybrid"):
        res = run_controller(
            FakeSumoEnv([]),  # type: ignore[arg-type]
            ControllerConfig(
                method=method,
                objective="average_waiting_time",
                switch_time=1.5,
                seed=4,
                ga_config=base_ga,
            ),
        )
        assert res.run_id == f"{method}-s4"
        assert res.ga_config == expected_eff

    fcfs_res = run_controller(
        FakeSumoEnv([]),  # type: ignore[arg-type]
        ControllerConfig(method="fcfs", ga_config=base_ga),
    )
    assert fcfs_res.ga_config is None


# --- save_run_logs -----------------------------------------------------------


def test_save_run_logs_writes_exact_schema_handles_none_and_overwrites(tmp_path: Path) -> None:
    """T18 AC6: exact columns/keys, None -> '' / null, overwrites cleanly without duplicates."""
    result = RunResult(
        run_id="hybrid-s2",
        method="hybrid",
        seed=2,
        arrival_rate=None,
        n_vehicles=2,
        duration_s=15.4,
        steps_run=154,
        collisions=0,
        teleports=0,
        objective="clearing_time",
        switch_time=1.0,
        crossing_time=2.0,
        ga_config=asdict(GAConfig(seed=2)),
        vehicle_log=[
            VehicleLogRow("hybrid-s2", "L1", "L", "straight", 10.0, 2.0, 10.0, 10.1, 12.1),
            VehicleLogRow("hybrid-s2", "U1", "U", "straight", 10.5, 2.0, None, None, None),
        ],
        queue_log=[(0.1, "L", 0), (0.1, "U", 1)],
        decision_log=[DecisionRecord("hybrid-s2", 0.4, 2, "brute_force", "LU", 0.0005)],
    )

    out_root = tmp_path / "nested" / "sumo_output"
    paths = save_run_logs(result, out_root)
    assert set(paths) == {"vehicles", "queues", "decisions", "run"}
    assert all(p.parent == out_root / "hybrid-s2" and p.is_file() for p in paths.values())

    # Repeat call must overwrite cleanly without duplicating rows.
    paths_second = save_run_logs(result, out_root)
    assert paths_second == paths

    with paths["vehicles"].open(encoding="utf-8", newline="") as fh:
        v_rows = list(csv.reader(fh))
    assert v_rows == [
        [
            "run_id",
            "id",
            "lane",
            "movement",
            "arrival_time",
            "crossing_time",
            "planned_entry_time",
            "entry_time",
            "exit_time",
        ],
        ["hybrid-s2", "L1", "L", "straight", "10.0", "2.0", "10.0", "10.1", "12.1"],
        ["hybrid-s2", "U1", "U", "straight", "10.5", "2.0", "", "", ""],
    ]

    with paths["queues"].open(encoding="utf-8", newline="") as fh:
        q_rows = list(csv.reader(fh))
    assert q_rows == [
        ["run_id", "time", "lane", "queue_length"],
        ["hybrid-s2", "0.1", "L", "0"],
        ["hybrid-s2", "0.1", "U", "1"],
    ]

    with paths["decisions"].open(encoding="utf-8", newline="") as fh:
        d_rows = list(csv.reader(fh))
    assert d_rows == [
        ["run_id", "time", "n_cars", "solver", "code", "decision_time_s"],
        ["hybrid-s2", "0.4", "2", "brute_force", "LU", "0.0005"],
    ]

    raw_json = paths["run"].read_text(encoding="utf-8")
    assert '"arrival_rate": null' in raw_json
    run_data = json.loads(raw_json)
    assert list(run_data.keys()) == [
        "run_id",
        "method",
        "seed",
        "arrival_rate",
        "two_way",
        "n_vehicles",
        "duration_s",
        "collisions",
        "teleports",
        "objective",
        "switch_time",
        "crossing_time",
        "ga_config",
        "connecting_length",
        "hold_when_full",
        "seq2seq_model_id",
    ]
    assert run_data["arrival_rate"] is None
    assert run_data["two_way"] is None
    assert run_data["seq2seq_model_id"] is None
    assert (run_data["connecting_length"], run_data["hold_when_full"]) == (None, False)
    assert run_data["n_vehicles"] == 2
    assert run_data["ga_config"] == asdict(GAConfig(seed=2))


def test_seq2seq_run_saves_the_model_id_but_not_the_predictor(tmp_path: Path) -> None:
    """T47 AC3: a seq2seq run writes its model id in run.json, never its predictor."""
    env = FakeSumoEnv([FakeCar(car("L1", 1.0), 0.2), FakeCar(car("U1", 1.5), 0.2)])
    cfg = ControllerConfig(method="seq2seq", seq2seq_predictor=predict_fcfs, seq2seq_model_id="v1")

    result = run_controller(env, cfg)  # type: ignore[arg-type]
    raw_json = save_run_logs(result, tmp_path)["run"].read_text(encoding="utf-8")

    assert [(d.code, d.solver) for d in result.decision_log] == [("LU", "seq2seq")]
    assert result.seq2seq_model_id == "v1"
    assert json.loads(raw_json)["seq2seq_model_id"] == "v1"
    assert "seq2seq_predictor" not in raw_json


# --- Snapshot recording (T40) ------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"record_snapshots": 1}, "record_snapshots"),
        ({"record_snapshots": 0}, "record_snapshots"),
        ({"record_snapshots": "true"}, "record_snapshots"),
        ({"record_snapshots": "false"}, "record_snapshots"),
        ({"record_snapshots": None}, "record_snapshots"),
        ({"record_snapshots": 1.0}, "record_snapshots"),
        ({"two_way": 1}, "two_way"),
        ({"two_way": 0}, "two_way"),
        ({"two_way": "yes"}, "two_way"),
        ({"two_way": "false"}, "two_way"),
        ({"two_way": 1.0}, "two_way"),
    ],
)
def test_controller_config_rejects_invalid_record_snapshots_and_two_way(
    overrides: dict[str, object], field: str
) -> None:
    """T40 AC1: non-bool record_snapshots and invalid two_way raise ValueError naming field."""
    with pytest.raises(ValueError, match=field):
        ControllerConfig(**overrides)  # type: ignore[arg-type]


def test_controller_config_accepts_valid_snapshot_fields_and_run_result_defaults() -> None:
    """T40 AC1: valid record_snapshots/two_way values and independent default snapshot_log lists."""
    for rec in (False, True):
        for tw in (None, False, True):
            cfg = ControllerConfig(record_snapshots=rec, two_way=tw)
            assert cfg.record_snapshots is rec
            assert cfg.two_way is tw

    kwargs = {
        "run_id": "fcfs-s0",
        "method": "fcfs",
        "seed": 0,
        "arrival_rate": None,
        "n_vehicles": 0,
        "duration_s": 0.0,
        "steps_run": 0,
        "collisions": 0,
        "teleports": 0,
        "objective": "clearing_time",
        "switch_time": 1.0,
        "crossing_time": None,
        "ga_config": None,
        "vehicle_log": [],
        "queue_log": [],
        "decision_log": [],
    }
    first = RunResult(**kwargs)  # type: ignore[arg-type]
    second = RunResult(**kwargs)  # type: ignore[arg-type]
    assert first.snapshot_log == []
    assert second.snapshot_log == []
    assert first.snapshot_log is not second.snapshot_log


@pytest.mark.parametrize("method", METHODS)
def test_run_controller_record_snapshots_is_passive_and_matches_decisions(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T40 AC2: recording snapshots is passive and records uncommitted vs ready per decision."""

    def make_env() -> FakeSumoEnv:
        # L1 enters at 19.0 (still in J at 20.0, clears at 21.5).
        # At t=20.0: R1 (straight, compatible), U1 (straight, conflicts), L2 (left, same lane).
        cars = [
            FakeCar(car("L1", 19.0), detect_time=15.0, passing_time=2.5),
            FakeCar(car("R1", 20.2), detect_time=20.0, passing_time=2.0),
            FakeCar(car("U1", 20.5), detect_time=20.0, passing_time=2.0),
            FakeCar(
                dataclasses.replace(car("L2", 20.8), movement="left"),
                detect_time=20.0,
                passing_time=2.0,
            ),
        ]
        return FakeSumoEnv(cars, start_time=14.9)

    # Stub perf_counter deterministically so decision_log equality is exact including timing.
    clock_off = itertools.count(start=1.0, step=0.002)
    monkeypatch.setattr(controller.time, "perf_counter", lambda: next(clock_off))
    env_off = make_env()
    cfg_off = ControllerConfig(
        method=method,
        objective="clearing_time",
        switch_time=1.0,
        seed=3,
        record_snapshots=False,
        two_way=True,
        seq2seq_predictor=predict_fcfs,
    )
    res_off = run_controller(env_off, cfg_off)  # type: ignore[arg-type]

    clock_on = itertools.count(start=1.0, step=0.002)
    monkeypatch.setattr(controller.time, "perf_counter", lambda: next(clock_on))
    env_on = make_env()
    cfg_on = ControllerConfig(
        method=method,
        objective="clearing_time",
        switch_time=1.0,
        seed=3,
        record_snapshots=True,
        two_way=True,
        seq2seq_predictor=predict_fcfs,
    )
    res_on = run_controller(env_on, cfg_on)  # type: ignore[arg-type]

    # Passive: logs, releases and holds are identical.
    assert res_on.vehicle_log == res_off.vehicle_log
    assert res_on.queue_log == res_off.queue_log
    assert res_on.decision_log == res_off.decision_log
    assert env_on.release_calls == env_off.release_calls
    assert env_on.hold_calls == env_off.hold_calls
    assert res_off.two_way is True
    assert res_on.two_way is True

    # Disabled -> empty snapshot_log; enabled -> 1-to-1 with decision_log.
    assert res_off.snapshot_log == []
    assert len(res_on.snapshot_log) == len(res_on.decision_log) == 2

    for idx, (snap, dec) in enumerate(zip(res_on.snapshot_log, res_on.decision_log, strict=True)):
        assert isinstance(snap, SnapshotRecord)
        assert snap.run_id == res_on.run_id == dec.run_id
        assert snap.decision_index == idx
        assert snap.time == dec.time
        assert snap.switch_time == cfg_on.switch_time
        assert snap.objective == cfg_on.objective
        assert snap.solver == dec.solver
        assert snap.code == dec.code
        assert snap.decision_time_s == dec.decision_time_s
        assert isinstance(snap.uncommitted, tuple)
        assert isinstance(snap.ready, tuple)
        assert len(snap.uncommitted) == len(snap.ready) == dec.n_cars

    # Mid-run replan (decision_index == 1, t == 20.0): uncommitted keeps original arrival_time,
    # while ready holds shifted ready copies (R1=20.2, U1=22.0, L2=21.0).
    mid = res_on.snapshot_log[1]
    assert mid.time == pytest.approx(20.0)
    uncommitted_arrivals = {v.id: v.arrival_time for v in mid.uncommitted}
    ready_arrivals = {v.id: v.arrival_time for v in mid.ready}
    assert uncommitted_arrivals == {
        "R1": pytest.approx(20.2),
        "U1": pytest.approx(20.5),
        "L2": pytest.approx(20.8),
    }
    assert ready_arrivals == {
        "R1": pytest.approx(20.2),
        "U1": pytest.approx(22.0),
        "L2": pytest.approx(21.0),
    }
    assert mid.uncommitted != mid.ready

    # two_way is metadata only and never alters controller logic.
    clock_meta = itertools.count(start=1.0, step=0.002)
    monkeypatch.setattr(controller.time, "perf_counter", lambda: next(clock_meta))
    env_false = make_env()
    res_false = run_controller(
        env_false,  # type: ignore[arg-type]
        dataclasses.replace(cfg_on, two_way=False),
    )
    assert res_false.two_way is False
    assert res_false.vehicle_log == res_on.vehicle_log
    assert res_false.decision_log == res_on.decision_log
    assert res_false.snapshot_log == res_on.snapshot_log


def test_run_controller_record_snapshots_empty_run() -> None:
    """T40 AC2: 0-step run with record_snapshots=True yields an empty snapshot_log."""
    res = run_controller(
        FakeSumoEnv([]),  # type: ignore[arg-type]
        ControllerConfig(record_snapshots=True, two_way=False),
    )
    assert res.two_way is False
    assert res.decision_log == []
    assert res.snapshot_log == []


def test_save_run_logs_snapshots_jsonl_schema_precision_and_overwrite(tmp_path: Path) -> None:
    """T40 AC3: two_way in run.json, conditional snapshots.jsonl, overwrite and float precision."""
    v_u1 = Vehicle("U1", "U", "straight", 20.123456789012345, 2.0 + 1e-12)
    v_l2 = Vehicle("L2", "L", "left", 20.0 + 1.0 / 3.0, 2.0)
    v_r1 = Vehicle("R1", "R", "right", 19.0 + math.pi / 10.0, 1.75)
    ready_u1 = dataclasses.replace(v_u1, arrival_time=22.0 + 1.0 / 7.0)
    ready_l2 = dataclasses.replace(v_l2, arrival_time=21.0 + 2.0 / 3.0)
    ready_r1 = dataclasses.replace(v_r1, arrival_time=20.0 + math.pi / 10.0)

    snap0 = SnapshotRecord(
        run_id="two_way-hybrid-s3",
        decision_index=0,
        time=15.125,
        switch_time=1.0,
        objective="clearing_time",
        uncommitted=(v_r1,),
        ready=(ready_r1,),
        solver="brute_force",
        code="R",
        decision_time_s=0.000123456789,
    )
    snap1 = SnapshotRecord(
        run_id="two_way-hybrid-s3",
        decision_index=1,
        time=20.0 + 1.0 / 3.0,
        switch_time=1.25,
        objective="average_waiting_time",
        uncommitted=(v_u1, v_l2),
        ready=(ready_u1, ready_l2),
        solver="ga",
        code="LU",
        decision_time_s=0.012345678901234,
    )

    base_result = RunResult(
        run_id="two_way-hybrid-s3",
        method="hybrid",
        seed=3,
        arrival_rate=0.2,
        n_vehicles=0,
        duration_s=25.0,
        steps_run=250,
        collisions=0,
        teleports=0,
        objective="clearing_time",
        switch_time=1.0,
        crossing_time=None,
        ga_config=asdict(GAConfig(seed=3)),
        vehicle_log=[],
        queue_log=[],
        decision_log=[],
        two_way=True,
        snapshot_log=[],
    )

    # Empty snapshot_log: no snapshots.jsonl created and only 4 keys returned.
    empty_paths = save_run_logs(base_result, tmp_path)
    assert set(empty_paths) == {"vehicles", "queues", "decisions", "run"}
    run_dir = tmp_path / "two_way-hybrid-s3"
    assert not (run_dir / "snapshots.jsonl").exists()
    run_data = json.loads(empty_paths["run"].read_text(encoding="utf-8"))
    assert run_data["two_way"] is True

    # Non-empty snapshot_log: writes snapshots.jsonl and returns "snapshots" key.
    with_snaps = dataclasses.replace(base_result, two_way=False, snapshot_log=[snap0, snap1])
    paths = save_run_logs(with_snaps, tmp_path)
    assert set(paths) == {"vehicles", "queues", "decisions", "run", "snapshots"}
    assert paths["snapshots"] == run_dir / "snapshots.jsonl"
    assert paths["snapshots"].is_file()
    run_data_false = json.loads(paths["run"].read_text(encoding="utf-8"))
    assert run_data_false["two_way"] is False

    lines = paths["snapshots"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    expected_keys = [
        "run_id",
        "decision_index",
        "time",
        "switch_time",
        "objective",
        "uncommitted",
        "ready",
        "solver",
        "code",
        "decision_time_s",
    ]
    expected_vehicle_keys = ["id", "lane", "movement", "arrival_time", "crossing_time"]
    for raw_line, snap in zip(lines, (snap0, snap1), strict=True):
        record = json.loads(raw_line)
        assert list(record.keys()) == expected_keys
        assert record["run_id"] == snap.run_id
        assert record["decision_index"] == snap.decision_index
        assert record["time"] == snap.time
        assert record["switch_time"] == snap.switch_time
        assert record["objective"] == snap.objective
        assert record["solver"] == snap.solver
        assert record["code"] == snap.code
        assert record["decision_time_s"] == snap.decision_time_s
        for field_name, orig_vehicles in (
            ("uncommitted", snap.uncommitted),
            ("ready", snap.ready),
        ):
            veh_dicts = record[field_name]
            assert len(veh_dicts) == len(orig_vehicles)
            for v_dict, orig_v in zip(veh_dicts, orig_vehicles, strict=True):
                assert list(v_dict.keys()) == expected_vehicle_keys
                assert Vehicle(**v_dict) == orig_v

    # Repeat call with a shorter snapshot_log overwrites snapshots.jsonl cleanly.
    overwritten = dataclasses.replace(with_snaps, snapshot_log=[snap0])
    paths_again = save_run_logs(overwritten, tmp_path)
    assert paths_again == paths
    overwritten_lines = paths_again["snapshots"].read_text(encoding="utf-8").splitlines()
    assert len(overwritten_lines) == 1
    assert json.loads(overwritten_lines[0])["decision_index"] == 0


# --- SUMO integration tests --------------------------------------------------


def _sumo_available() -> bool:
    """Return whether sumo, netconvert and traci are all installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    sumo_home = os.environ.get("SUMO_HOME", "")
    in_tools = bool(sumo_home) and (Path(sumo_home) / "tools" / "traci").is_dir()
    return in_tools or importlib.util.find_spec("traci") is not None


requires_sumo = pytest.mark.skipif(
    not _sumo_available(), reason="SUMO (sumo and netconvert) or traci is not installed"
)


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize("method", ("fcfs", "ga", "hybrid"))
def test_sumo_run_controller_and_save_run_logs(method: str, tmp_path: Path) -> None:
    """T18 AC7: fcfs, ga and hybrid run cleanly in SUMO with zero collisions and valid logs."""
    scenario_dir = tmp_path / "scenario"
    vehicles = generate_batch(6, seed=1, arrival_rate=0.25)
    net_path = build_network(scenario_dir)
    rou_path = write_routes(vehicles, scenario_dir / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, scenario_dir / "crossing.sumocfg")

    ctrl_cfg = ControllerConfig(
        method=method,
        seed=1,
        arrival_rate=0.25,
        ga_config=GAConfig(pop_size=15, generations=20, patience=10),
    )

    with SumoEnv(SumoEnvConfig(sumocfg=cfg_path)) as env:
        result = run_controller(env, ctrl_cfg)

    assert result.collisions == 0
    assert result.teleports == 0
    assert result.n_vehicles == len(vehicles)
    assert len(result.decision_log) >= 1
    for row in result.vehicle_log:
        assert row.entry_time is not None and row.exit_time is not None
        assert row.entry_time < row.exit_time

    paths = save_run_logs(result, tmp_path / "sumo_output")
    for path in paths.values():
        assert path.is_file() and path.stat().st_size > 0


@pytest.mark.sumo
@requires_sumo
def test_sumo_two_way_compatible_cars_cross_together(tmp_path: Path) -> None:
    """T36 AC2: two lanes share J at least once, and never with two cars that conflict."""
    vehicles = generate_batch(20, seed=0, two_way=True)
    net_path = build_network(tmp_path, NetworkConfig(two_way=True))
    rou_path = write_routes(vehicles, tmp_path / "crossing.rou.xml", two_way=True)
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")
    by_id = {v.id: v for v in vehicles}
    together: list[tuple[float, Vehicle, Vehicle]] = []  # cars of two lanes in J at one step

    class CheckedEnv(SumoEnv):
        """``SumoEnv`` that reads the junction after every step."""

        def step(self) -> StepInfo:
            info = super().step()
            inside = [by_id[vid] for vid in self.junction_vehicles()]
            for a, b in itertools.combinations(inside, 2):
                if a.lane != b.lane:
                    together.append((info.time, a, b))
            return info

    with CheckedEnv(SumoEnvConfig(sumocfg=cfg_path, two_way=True)) as env:
        result = run_controller(env, ControllerConfig(method="hybrid"))

    assert together
    assert [(t, a.id, b.id) for t, a, b in together if vehicles_conflict(a, b)] == []
    assert result.n_vehicles == 20
    assert all(row.exit_time is not None for row in result.vehicle_log)
    assert result.collisions == 0
    assert result.teleports == 0
