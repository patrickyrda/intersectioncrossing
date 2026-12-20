"""Tests for aim.controller constants, config, records, ready_vehicles and solve_snapshot.

Covers specs/controller.md#constants-and-configuration, #result-and-log-records,
#ready-times and #snapshot-solver. None of these tests needs SUMO or traci.
"""

import dataclasses
import importlib
import importlib.abc
import itertools
import math
import random
import sys

import pytest

import aim
import aim.controller as controller
from aim.brute_force import BruteForceResult, brute_force, count_codes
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
    VehicleLogRow,
    ready_vehicles,
    solve_snapshot,
)
from aim.encoding import decode
from aim.fitness import SWITCH_TIME
from aim.ga import GAConfig, GAResult, run_ga
from aim.model import Vehicle, lane_queues


def car(id: str, arrival: float, crossing: float = 2.0) -> Vehicle:
    """Build a straight car in the lane named by the first character of its id."""
    return Vehicle(
        id=id,
        lane=id[0],
        movement="straight",
        arrival_time=arrival,
        crossing_time=crossing,
    )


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
    assert METHODS == ("fcfs", "ga", "hybrid")
    assert SOLVERS == ("fcfs", "ga", "brute_force")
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
        ],
        DecisionRecord: [
            (name, no_default)
            for name in ("run_id", "time", "n_cars", "solver", "code", "decision_time_s")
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
    }
    for cls, expected in expected_fields.items():
        assert [(f.name, f.default) for f in dataclasses.fields(cls)] == expected

    cfg = ControllerConfig()
    assert cfg.method == "fcfs"
    assert cfg.hybrid_max_codes == HYBRID_MAX_CODES

    decision = DecisionRecord("fcfs-s0", 1.0, 3, "fcfs", "LUL", 0.001)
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
    for instance, attr in (
        (cfg, "method"),
        (decision, "solver"),
        (row, "entry_time"),
        (result, "collisions"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, attr, "mutated")


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"method": "brute_force"}, "method"),
        ({"method": "seq2seq"}, "method"),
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
    """AC3: mid-run worked example gives U1=22.0 and L2=21.0 in input order."""
    u1 = car("U1", 20.5)
    l2 = car("L2", 21.0)
    vehicles = [u1, l2]

    ready = ready_vehicles(vehicles, now=20.0, last_lane="L", free_at=21.0, switch_time=1.0)

    assert [v.id for v in ready] == ["U1", "L2"]
    assert ready[0].arrival_time == pytest.approx(22.0)
    assert ready[1].arrival_time == pytest.approx(21.0)
    assert [v.crossing_time for v in ready] == [2.0, 2.0]


def test_ready_vehicles_preserves_strictly_increasing_future_arrivals() -> None:
    """AC3: with free_at=None and arrivals >= now strictly increasing per lane, keep originals."""
    # Include a gap smaller than TIE_STEP (20.005 - 20.0 = 0.005 < 0.01): still strictly > prev.
    vehicles = [car("U1", 20.0), car("L1", 20.0), car("L2", 20.005), car("U2", 21.5)]

    ready = ready_vehicles(vehicles, now=20.0, last_lane=None, free_at=None, switch_time=1.0)

    assert ready == vehicles


def test_ready_vehicles_tie_rule_preserves_lane_order_l9_before_l10() -> None:
    """AC3: L9 and L10 both arrived before now get now and now + TIE_STEP, keeping L9 first."""
    # Pass L10 first in the input list to verify input order is preserved while L9 stays ahead.
    l10 = car("L10", 16.0)
    l9 = car("L9", 15.0)
    vehicles = [l10, l9]

    ready = ready_vehicles(vehicles, now=20.0, last_lane=None, free_at=None, switch_time=1.0)

    assert [v.id for v in ready] == ["L10", "L9"]
    ready_by_id = {v.id: v.arrival_time for v in ready}
    assert ready_by_id["L9"] == pytest.approx(20.0)
    assert ready_by_id["L10"] == pytest.approx(20.0 + TIE_STEP)
    assert [v.id for v in lane_queues(ready)["L"]] == ["L9", "L10"]


def test_ready_vehicles_invariants_on_random_inputs_and_empty() -> None:
    """AC3 & AC4: lower bounds, strict per-lane ordering, copies in input order, no mutation."""
    assert ready_vehicles([], now=0.0, last_lane=None, free_at=None, switch_time=1.0) == []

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
        else:
            last_lane = rng.choice(["L", "U"])
            free_at = round(rng.uniform(0.0, 25.0), 2)

        ready = ready_vehicles(vehicles, now, last_lane, free_at, switch_time)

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
        ({"last_lane": "L", "free_at": None}, "last_lane"),
        ({"last_lane": "L", "free_at": None}, "free_at"),
        ({"last_lane": None, "free_at": 10.0}, "last_lane"),
        ({"last_lane": None, "free_at": 10.0}, "free_at"),
        ({"last_lane": "R", "free_at": 10.0}, "last_lane"),
        ({"last_lane": "L", "free_at": math.nan}, "free_at"),
        ({"last_lane": "L", "free_at": math.inf}, "free_at"),
        ({"last_lane": "L", "free_at": -math.inf}, "free_at"),
        ({"last_lane": "L", "free_at": True}, "free_at"),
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
        "last_lane": None,
        "free_at": None,
        "switch_time": 1.0,
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=param):
        ready_vehicles([car("L1", 5.0)], **base)  # type: ignore[arg-type]


# --- solve_snapshot ----------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "expected_solver"),
    [("fcfs", "fcfs"), ("ga", "ga"), ("hybrid", "brute_force")],
)
def test_solve_snapshot_empty_vehicles(method: str, expected_solver: str) -> None:
    """AC5: empty snapshot returns ('', solver, [], 0.0), with 'brute_force' for 'hybrid'."""
    cfg = ControllerConfig(method=method)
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
    ready = ready_vehicles(vehicles, now=20.0, last_lane="L", free_at=21.0, switch_time=1.0)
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
    ready = ready_vehicles(vehicles, now=20.0, last_lane="L", free_at=21.0, switch_time=1.5)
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
    ready = ready_vehicles(vehicles, now=10.0, last_lane="L", free_at=10.0, switch_time=1.0)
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


# --- Import without traci ----------------------------------------------------


def test_importing_controller_does_not_import_traci(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC8: a fresh import of aim.controller never tries to import traci."""
    recorder = TraciImportRecorder()
    for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    monkeypatch.delitem(sys.modules, "aim.controller")
    monkeypatch.delattr(aim, "controller", raising=False)

    fresh = importlib.import_module("aim.controller")

    assert fresh is not controller
    assert recorder.attempts == []
