"""Tests for live SUMO evaluation and KPI summaries in aim.seq2seq_eval.

Covers ``specs/seq2seq_eval.md`` (#3, #4, #7, #8) and ``specs/kpis.md``
(#per-run-kpis, #comparison-kpis). All tests use synthetic ``RunResult`` objects
and mocked ``run_one`` so they run without SUMO or PyTorch.
"""

import dataclasses
import importlib
import importlib.abc
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import aim.runner as aim_runner
import aim.seq2seq_eval as seq2seq_eval
from aim.controller import DecisionRecord, RunResult, VehicleLogRow
from aim.model import Vehicle
from aim.seq2seq_eval import (
    SumoEvalResult,
    evaluate_offline,
    evaluate_sumo,
    save_eval_report,
    summarize_sumo_run,
)


class _BlockedImportsFinder(importlib.abc.MetaPathFinder):
    """Meta-path finder that records and refuses imports of blocked top-level packages."""

    def __init__(self, blocked: tuple[str, ...]) -> None:
        self.blocked = blocked
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        top = fullname.partition(".")[0]
        if top in self.blocked:
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by test")


class _FixedCodePredictor:
    """Minimal fake predictor for testing combined offline + SUMO reports."""

    def __init__(self, model_id: str, code: str) -> None:
        self.model_id = model_id
        self._code = code

    def predict_with_mode(
        self, vehicles: list[Vehicle], switch_time: float, *, constrained: bool
    ) -> str:
        return self._code


def _make_run_result(
    *,
    run_id: str = "two_way-seq2seq-v1-r0.2-n3-ct2-st1-s100",
    method: str = "seq2seq",
    seed: int = 100,
    arrival_rate: float | None = 0.2,
    two_way: bool | None = True,
    n_vehicles: int = 3,
    collisions: int = 0,
    teleports: int = 0,
    vehicle_log: list[VehicleLogRow] | None = None,
    queue_log: list[tuple[float, str, int]] | None = None,
    decision_log: list[DecisionRecord] | None = None,
    seq2seq_model_id: str | None = "v1",
) -> RunResult:
    """Build a synthetic ``RunResult`` with sensible defaults for unit tests."""
    return RunResult(
        run_id=run_id,
        method=method,
        seed=seed,
        arrival_rate=arrival_rate,
        n_vehicles=n_vehicles,
        duration_s=20.0,
        steps_run=200,
        collisions=collisions,
        teleports=teleports,
        objective="clearing_time",
        switch_time=1.0,
        crossing_time=2.0,
        ga_config=None,
        vehicle_log=[] if vehicle_log is None else vehicle_log,
        queue_log=[] if queue_log is None else queue_log,
        decision_log=[] if decision_log is None else decision_log,
        two_way=two_way,
        seq2seq_model_id=seq2seq_model_id,
    )


def _worked_example_run_result() -> RunResult:
    """Build the exact 3-vehicle worked example from specs/seq2seq_eval.md#7."""
    run_id = "worked-sumo-run"
    vehicles = [
        VehicleLogRow(
            run_id=run_id,
            id="L1",
            lane="L",
            movement="straight",
            arrival_time=10.0,
            crossing_time=2.0,
            planned_entry_time=10.0,
            entry_time=10.0,
            exit_time=11.4,
        ),
        VehicleLogRow(
            run_id=run_id,
            id="L2",
            lane="L",
            movement="straight",
            arrival_time=11.0,
            crossing_time=2.0,
            planned_entry_time=12.0,
            entry_time=12.0,
            exit_time=13.5,
        ),
        VehicleLogRow(
            run_id=run_id,
            id="U1",
            lane="U",
            movement="straight",
            arrival_time=10.5,
            crossing_time=2.0,
            planned_entry_time=14.0,
            entry_time=14.0,
            exit_time=15.6,
        ),
    ]
    queues = [
        (10.0, "L", 0),
        (10.0, "U", 1),
        (11.0, "L", 1),
        (11.0, "U", 2),
    ]
    decisions = [
        DecisionRecord(
            run_id=run_id, time=10.0, n_cars=2, solver="seq2seq", code="LU", decision_time_s=0.002
        ),
        DecisionRecord(
            run_id=run_id, time=11.0, n_cars=2, solver="fcfs", code="LU", decision_time_s=0.004
        ),
        DecisionRecord(
            run_id=run_id, time=12.0, n_cars=1, solver="seq2seq", code="U", decision_time_s=0.003
        ),
    ]
    return _make_run_result(
        run_id=run_id,
        method="seq2seq",
        seed=100,
        arrival_rate=0.2,
        two_way=True,
        n_vehicles=3,
        collisions=0,
        teleports=0,
        vehicle_log=vehicles,
        queue_log=queues,
        decision_log=decisions,
        seq2seq_model_id="v1",
    )


def _strict_json_loads(raw: str) -> Any:
    """Parse JSON while rejecting non-standard ``NaN``/``Infinity`` constants."""

    def _reject_constant(token: str) -> Any:
        raise AssertionError(f"Non-standard JSON constant found: {token}")

    return json.loads(raw, parse_constant=_reject_constant)


def test_import_never_touches_torch_or_traci() -> None:
    """Importing aim.seq2seq_eval (and aim.runner) must never attempt torch or traci."""
    finder = _BlockedImportsFinder(("torch", "traci"))
    saved = {name: sys.modules.pop(name, None) for name in ("aim.seq2seq_eval", "aim.runner")}
    sys.meta_path.insert(0, finder)
    try:
        reloaded = importlib.import_module("aim.seq2seq_eval")
        assert hasattr(reloaded, "summarize_sumo_run")
        assert hasattr(reloaded, "evaluate_sumo")
        assert finder.attempts == []
    finally:
        sys.meta_path.remove(finder)
        for name, mod in saved.items():
            if mod is not None:
                sys.modules[name] = mod


def test_summarize_sumo_run_matches_worked_example_and_counts_fallbacks() -> None:
    """AC1: reproduces the 3-vehicle worked example in Section 7 and counts fallbacks."""
    result = _worked_example_run_result()
    row = summarize_sumo_run(result)

    # Metadata copied verbatim.
    assert row["run_id"] == "worked-sumo-run"
    assert row["method"] == "seq2seq"
    assert row["seed"] == 100
    assert row["arrival_rate"] == 0.2
    assert row["two_way"] is True
    assert row["n_vehicles"] == 3
    assert row["seq2seq_model_id"] == "v1"

    # Exact Section 7 worked example KPIs.
    assert row["clearing_time"] == pytest.approx(15.6)
    assert row["throughput"] == pytest.approx(3.0 / 15.6 * 3600.0)
    assert row["throughput"] == pytest.approx(692.3077, rel=1e-5)
    assert row["average_waiting_time"] == pytest.approx(1.5)
    assert row["std_waiting_time"] == pytest.approx(math.sqrt(3.25))
    assert row["std_waiting_time"] == pytest.approx(1.802776, rel=1e-5)
    assert row["min_waiting_time"] == pytest.approx(0.0)
    assert row["max_waiting_time"] == pytest.approx(3.5)
    assert row["average_passing_time"] == pytest.approx(1.5)
    assert row["std_passing_time"] == pytest.approx(0.1)
    assert row["min_passing_time"] == pytest.approx(1.4)
    assert row["max_passing_time"] == pytest.approx(1.6)

    # Queues, safety, decisions and fallback count.
    assert row["average_queue_length"] == pytest.approx(1.0)
    assert row["max_queue_length"] == 2
    assert row["collisions"] == 0
    assert row["teleports"] == 0
    assert row["n_decisions"] == 3
    assert row["average_decision_time_ms"] == pytest.approx(3.0)
    assert row["max_decision_time_ms"] == pytest.approx(4.0)
    assert row["fallback_count"] == 1


def test_summarize_sumo_run_edge_cases_empty_single_and_non_seq2seq() -> None:
    """AC1: empty logs, single-vehicle logs (std=0.0), traffic_lights and non-seq2seq fallback."""
    # Empty logs (traffic lights).
    empty_tl = _make_run_result(
        run_id="tl-empty",
        method="traffic_lights",
        n_vehicles=0,
        collisions=1,
        teleports=2,
        vehicle_log=[],
        queue_log=[],
        decision_log=[],
        seq2seq_model_id=None,
    )
    row_empty = summarize_sumo_run(empty_tl)
    assert row_empty["clearing_time"] == 0.0
    assert row_empty["throughput"] == 0.0
    assert row_empty["average_waiting_time"] == 0.0
    assert row_empty["std_waiting_time"] == 0.0
    assert row_empty["min_waiting_time"] == 0.0
    assert row_empty["max_waiting_time"] == 0.0
    assert row_empty["average_passing_time"] == 0.0
    assert row_empty["std_passing_time"] == 0.0
    assert row_empty["min_passing_time"] == 0.0
    assert row_empty["max_passing_time"] == 0.0
    assert row_empty["average_queue_length"] == 0.0
    assert row_empty["max_queue_length"] == 0
    assert row_empty["collisions"] == 1
    assert row_empty["teleports"] == 2
    assert row_empty["n_decisions"] == 0
    assert row_empty["average_decision_time_ms"] is None
    assert row_empty["max_decision_time_ms"] is None
    assert row_empty["fallback_count"] == 0

    # Single exited vehicle + one incomplete vehicle; hybrid method -> fallback_count always 0.
    single_hybrid = _make_run_result(
        run_id="hybrid-single",
        method="hybrid",
        n_vehicles=2,
        vehicle_log=[
            VehicleLogRow(
                run_id="hybrid-single",
                id="L1",
                lane="L",
                movement="straight",
                arrival_time=5.0,
                crossing_time=2.0,
                planned_entry_time=6.0,
                entry_time=6.0,
                exit_time=8.0,
            ),
            VehicleLogRow(
                run_id="hybrid-single",
                id="U1",
                lane="U",
                movement="straight",
                arrival_time=7.0,
                crossing_time=2.0,
                planned_entry_time=None,
                entry_time=None,
                exit_time=None,
            ),
        ],
        queue_log=[(5.0, "L", 1)],
        decision_log=[
            DecisionRecord(
                run_id="hybrid-single",
                time=5.0,
                n_cars=1,
                solver="brute_force",
                code="L",
                decision_time_s=0.001,
            ),
            DecisionRecord(
                run_id="hybrid-single",
                time=7.0,
                n_cars=1,
                solver="ga",
                code="U",
                decision_time_s=0.015,
            ),
        ],
        seq2seq_model_id=None,
    )
    row_single = summarize_sumo_run(single_hybrid)
    assert row_single["clearing_time"] == pytest.approx(8.0)
    assert row_single["throughput"] == pytest.approx(1.0 / 8.0 * 3600.0)
    assert row_single["average_waiting_time"] == pytest.approx(1.0)
    assert row_single["std_waiting_time"] == 0.0
    assert row_single["average_passing_time"] == pytest.approx(2.0)
    assert row_single["std_passing_time"] == 0.0
    assert row_single["n_decisions"] == 2
    assert row_single["average_decision_time_ms"] == pytest.approx(8.0)
    assert row_single["max_decision_time_ms"] == pytest.approx(15.0)
    assert row_single["fallback_count"] == 0


def test_evaluate_sumo_rejects_overlapping_forbidden_seeds_before_run_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: overlapping seeds & forbidden_seeds raises ValueError naming seeds before run_one."""
    calls: list[Any] = []

    def fail_if_called(*args: Any, **kwargs: Any) -> RunResult:
        calls.append((args, kwargs))
        raise AssertionError("run_one must not be called on invalid inputs")

    monkeypatch.setattr(aim_runner, "run_one", fail_if_called)

    with pytest.raises(ValueError, match=r"seeds.*\[101, 102\]") as exc_info:
        evaluate_sumo(
            "models/v1",
            methods=("seq2seq", "fcfs"),
            arrival_rates=(0.1,),
            seeds=(100, 101, 102),
            crossing_time=2.0,
            switch_time=1.0,
            forbidden_seeds={0, 1, 101, 102},
        )
    assert "seeds" in str(exc_info.value)
    assert calls == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"methods": ()}, "methods"),
        ({"methods": "seq2seq"}, "methods"),
        ({"methods": ("seq2seq", "brute_force")}, "methods"),
        ({"arrival_rates": ()}, "arrival_rates"),
        ({"arrival_rates": (0.0,)}, "arrival_rates"),
        ({"arrival_rates": (-0.2,)}, "arrival_rates"),
        ({"arrival_rates": (float("nan"),)}, "arrival_rates"),
        ({"arrival_rates": (float("inf"),)}, "arrival_rates"),
        ({"arrival_rates": (True,)}, "arrival_rates"),
        ({"seeds": ()}, "seeds"),
        ({"seeds": (True,)}, "seeds"),
        ({"seeds": (1.5,)}, "seeds"),
        ({"n_cars": 0}, "n_cars"),
        ({"n_cars": -5}, "n_cars"),
        ({"n_cars": True}, "n_cars"),
        ({"crossing_time": 0.0}, "crossing_time"),
        ({"crossing_time": -1.0}, "crossing_time"),
        ({"crossing_time": float("nan")}, "crossing_time"),
        ({"crossing_time": True}, "crossing_time"),
        ({"switch_time": -0.1}, "switch_time"),
        ({"switch_time": float("inf")}, "switch_time"),
        ({"switch_time": False}, "switch_time"),
        ({"two_way": 1}, "two_way"),
    ],
)
def test_evaluate_sumo_validates_all_inputs_before_run_one(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any], match: str
) -> None:
    """AC2: invalid arguments raise ValueError naming the parameter before calling run_one."""
    called = False

    def fake_run_one(*args: Any, **kw: Any) -> RunResult:
        nonlocal called
        called = True
        raise AssertionError("run_one should not be called")

    monkeypatch.setattr(seq2seq_eval, "run_one", fake_run_one)

    base_kwargs: dict[str, Any] = {
        "methods": ("seq2seq", "fcfs"),
        "arrival_rates": (0.1,),
        "seeds": (100,),
        "n_cars": 10,
        "crossing_time": 2.0,
        "switch_time": 1.0,
        "two_way": True,
    }
    base_kwargs.update(kwargs)

    with pytest.raises(ValueError, match=match):
        evaluate_sumo("models/v1", **base_kwargs)
    assert called is False


def _build_synthetic_run(
    method: str,
    *,
    seed: int,
    arrival_rate: float,
    crossing_time: float,
    switch_time: float,
    n_cars: int,
    two_way: bool,
    model_path: str | Path | None,
    clearing: float,
    wait: float,
    decision_s: float | None,
    collisions: int = 0,
    teleports: int = 0,
    fallback: bool = False,
) -> RunResult:
    """Create a deterministic ``RunResult`` hitting exact KPI values."""
    run_id = f"{method}-r{arrival_rate}-s{seed}"
    vehicle_log = [
        VehicleLogRow(
            run_id=run_id,
            id="L1",
            lane="L",
            movement="straight",
            arrival_time=10.0,
            crossing_time=crossing_time,
            planned_entry_time=10.0 + wait,
            entry_time=10.0 + wait,
            exit_time=clearing,
        )
    ]
    queue_log = [(10.0, "L", 2 if method == "traffic_lights" else 1)]
    if decision_s is None:
        decision_log: list[DecisionRecord] = []
    else:
        solver = "fcfs" if (method == "seq2seq" and fallback) else method
        decision_log = [
            DecisionRecord(
                run_id=run_id,
                time=10.0,
                n_cars=n_cars,
                solver=solver,
                code="L",
                decision_time_s=decision_s,
            )
        ]
    return RunResult(
        run_id=run_id,
        method=method,
        seed=seed,
        arrival_rate=arrival_rate,
        n_vehicles=n_cars,
        duration_s=clearing,
        steps_run=100,
        collisions=collisions,
        teleports=teleports,
        objective="clearing_time",
        switch_time=switch_time,
        crossing_time=crossing_time,
        ga_config=None,
        vehicle_log=vehicle_log,
        queue_log=queue_log,
        decision_log=decision_log,
        two_way=two_way,
        seq2seq_model_id="v1" if method == "seq2seq" else None,
    )


def test_evaluate_sumo_forwards_model_path_and_computes_exact_aggregates_and_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: forwards model_path only for seq2seq; exact by_method_rate & paired metrics."""
    recorded_calls: list[dict[str, Any]] = []

    # (method, seed) -> (clearing_time, wait, decision_s, fallback)
    script: dict[tuple[str, int], tuple[float, float, float | None, bool]] = {
        ("seq2seq", 100): (80.0, 2.0, 0.002, False),
        ("seq2seq", 101): (100.0, 4.0, 0.002, True),
        ("fcfs", 100): (100.0, 4.0, 0.001, False),
        ("fcfs", 101): (125.0, 5.0, 0.001, False),
        ("ga", 100): (80.0, 2.0, 0.020, False),
        ("ga", 101): (95.0, 3.0, 0.020, False),
        ("traffic_lights", 100): (160.0, 8.0, None, False),
        ("traffic_lights", 101): (200.0, 10.0, None, False),
    }

    def fake_run_one(
        method: str,
        *,
        seed: int,
        arrival_rate: float,
        crossing_time: float,
        switch_time: float,
        n_cars: int,
        two_way: bool,
        model_path: str | Path | None = None,
    ) -> RunResult:
        recorded_calls.append(
            {
                "method": method,
                "seed": seed,
                "arrival_rate": arrival_rate,
                "crossing_time": crossing_time,
                "switch_time": switch_time,
                "n_cars": n_cars,
                "two_way": two_way,
                "model_path": model_path,
            }
        )
        clearing, wait, dec_s, fb = script[(method, seed)]
        return _build_synthetic_run(
            method,
            seed=seed,
            arrival_rate=arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=n_cars,
            two_way=two_way,
            model_path=model_path,
            clearing=clearing,
            wait=wait,
            decision_s=dec_s,
            fallback=fb,
        )

    monkeypatch.setattr(aim_runner, "run_one", fake_run_one)

    model_path = Path("models/my_ckpt/weights.pt")
    res = evaluate_sumo(
        model_path,
        methods=("seq2seq", "fcfs", "ga", "traffic_lights"),
        arrival_rates=(0.2,),
        seeds=(100, 101),
        n_cars=30,
        crossing_time=1.8,
        switch_time=0.9,
        two_way=True,
        forbidden_seeds={0, 1, 2},
    )

    assert isinstance(res, SumoEvalResult)
    assert res.model_id == "v1"
    assert len(res.runs_df) == 8
    assert len(recorded_calls) == 8

    # model_path forwarded exclusively for seq2seq.
    for call in recorded_calls:
        assert call["n_cars"] == 30
        assert call["crossing_time"] == 1.8
        assert call["switch_time"] == 0.9
        assert call["two_way"] is True
        if call["method"] == "seq2seq":
            assert call["model_path"] == model_path
        else:
            assert call["model_path"] is None

    # Check by_method_rate aggregates.
    by_mr = {(r["method"], r["arrival_rate"]): r for r in res.summary["by_method_rate"]}
    s2s_agg = by_mr[("seq2seq", 0.2)]
    assert s2s_agg["n_seeds"] == 2
    assert s2s_agg["clearing_time_mean"] == pytest.approx(90.0)
    assert s2s_agg["clearing_time_std"] == pytest.approx(math.sqrt(200.0))
    assert s2s_agg["average_waiting_time_mean"] == pytest.approx(3.0)
    assert s2s_agg["average_waiting_time_std"] == pytest.approx(math.sqrt(2.0))
    assert s2s_agg["average_decision_time_ms_mean"] == pytest.approx(2.0)
    assert s2s_agg["average_decision_time_ms_std"] == pytest.approx(0.0)
    assert s2s_agg["collisions_total"] == 0
    assert s2s_agg["teleports_total"] == 0
    assert s2s_agg["fallback_count_total"] == 1

    tl_agg = by_mr[("traffic_lights", 0.2)]
    assert tl_agg["average_decision_time_ms_mean"] is None
    assert tl_agg["average_decision_time_ms_std"] is None

    # Check paired comparisons vs baselines.
    paired = res.summary["paired_vs_baselines"]
    assert set(paired) == {"fcfs", "ga", "traffic_lights"}

    # vs fcfs:
    # seed 100: clearing gain = (100-80)/100 = 20%, wait gain = (4-2)/4 = 50%
    # seed 101: clearing gain = (125-100)/125 = 20%, wait gain = (5-4)/5 = 20%
    assert paired["fcfs"]["n_pairs"] == 2
    assert paired["fcfs"]["clearing_time"]["gain_pct_mean"] == pytest.approx(20.0)
    assert paired["fcfs"]["clearing_time"]["gain_pct_std"] == pytest.approx(0.0)
    assert paired["fcfs"]["clearing_time"]["gap_pct_mean"] == pytest.approx(-20.0)
    assert paired["fcfs"]["average_waiting_time"]["gain_pct_mean"] == pytest.approx(35.0)
    assert paired["fcfs"]["average_waiting_time"]["gap_pct_mean"] == pytest.approx(-35.0)
    assert paired["fcfs"]["decision_speedup"] == pytest.approx(0.5)

    # vs ga:
    # seed 100: clearing 80 vs 80 -> 0%, wait 2 vs 2 -> 0%
    # seed 101: clearing 100 vs 95 -> gain = -5/95*100, gap = +5/95*100
    expected_ga_gap = 0.5 * (0.0 + 100.0 * 5.0 / 95.0)
    assert paired["ga"]["clearing_time"]["gap_pct_mean"] == pytest.approx(expected_ga_gap)
    assert paired["ga"]["clearing_time"]["gain_pct_mean"] == pytest.approx(-expected_ga_gap)
    assert paired["ga"]["decision_speedup"] == pytest.approx(10.0)

    # vs traffic_lights: 50% clearing gain on both seeds, no decisions -> speedup is None.
    assert paired["traffic_lights"]["clearing_time"]["gain_pct_mean"] == pytest.approx(50.0)
    assert paired["traffic_lights"]["clearing_time"]["gap_pct_mean"] == pytest.approx(-50.0)
    assert paired["traffic_lights"]["decision_speedup"] is None


def test_evaluate_sumo_zero_decision_time_and_zero_ref_no_division_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: zero Seq2Seq decision time yields decision_speedup=None; ref==0 yields 0.0%."""

    def fake_run_one(
        method: str,
        *,
        seed: int,
        arrival_rate: float,
        crossing_time: float,
        switch_time: float,
        n_cars: int,
        two_way: bool,
        model_path: str | Path | None = None,
    ) -> RunResult:
        return _build_synthetic_run(
            method,
            seed=seed,
            arrival_rate=arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=n_cars,
            two_way=two_way,
            model_path=model_path,
            clearing=0.0 if method == "fcfs" else 10.0,
            wait=0.0,
            decision_s=0.0 if method == "seq2seq" else 0.005,
        )

    monkeypatch.setattr(seq2seq_eval, "run_one", fake_run_one)

    res = evaluate_sumo(
        "models/instant_fake",
        methods=("seq2seq", "fcfs"),
        arrival_rates=(0.1,),
        seeds=(100,),
        n_cars=5,
        crossing_time=2.0,
        switch_time=1.0,
    )

    by_mr = {(r["method"], r["arrival_rate"]): r for r in res.summary["by_method_rate"]}
    assert by_mr[("seq2seq", 0.1)]["clearing_time_std"] == 0.0
    assert res.summary["paired_vs_baselines"]["fcfs"]["clearing_time"]["gain_pct_mean"] == 0.0
    assert res.summary["paired_vs_baselines"]["fcfs"]["clearing_time"]["gap_pct_mean"] == 0.0
    assert res.summary["paired_vs_baselines"]["fcfs"]["decision_speedup"] is None


def test_evaluate_sumo_without_seq2seq_uses_path_model_id_and_empty_paired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Edge case: methods without seq2seq resolve model_id from model_path and empty paired."""

    def fake_run_one(
        method: str,
        *,
        seed: int,
        arrival_rate: float,
        crossing_time: float,
        switch_time: float,
        n_cars: int,
        two_way: bool,
        model_path: str | Path | None = None,
    ) -> RunResult:
        assert model_path is None
        return _build_synthetic_run(
            method,
            seed=seed,
            arrival_rate=arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=n_cars,
            two_way=two_way,
            model_path=None,
            clearing=50.0,
            wait=1.0,
            decision_s=0.002,
        )

    monkeypatch.setattr(aim_runner, "run_one", fake_run_one)

    res = evaluate_sumo(
        Path("models/fallback_id/weights.pt"),
        methods=("fcfs", "ga"),
        arrival_rates=(0.1,),
        seeds=(100,),
        n_cars=5,
        crossing_time=2.0,
        switch_time=1.0,
    )
    assert res.model_id == "fallback_id"
    assert res.summary["paired_vs_baselines"] == {}


def test_save_eval_report_sumo_only_and_combined_offline_plus_sumo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC3: writes sumo_summary.json, sumo_runs.csv, report.json and summary.md cleanly."""

    def fake_run_one(
        method: str,
        *,
        seed: int,
        arrival_rate: float,
        crossing_time: float,
        switch_time: float,
        n_cars: int,
        two_way: bool,
        model_path: str | Path | None = None,
    ) -> RunResult:
        return _build_synthetic_run(
            method,
            seed=seed,
            arrival_rate=arrival_rate,
            crossing_time=crossing_time,
            switch_time=switch_time,
            n_cars=n_cars,
            two_way=two_way,
            model_path=model_path,
            clearing=80.0 if method == "seq2seq" else 100.0,
            wait=2.0 if method == "seq2seq" else 4.0,
            decision_s=0.002 if method == "seq2seq" else None,
            collisions=1 if (method == "traffic_lights" and seed == 101) else 0,
            teleports=0,
        )

    monkeypatch.setattr(aim_runner, "run_one", fake_run_one)

    sumo_pass = evaluate_sumo(
        "models/v1",
        methods=("seq2seq", "traffic_lights"),
        arrival_rates=(0.1,),
        seeds=(100,),
        n_cars=10,
        crossing_time=2.0,
        switch_time=1.0,
    )

    # 1. SUMO-only report.
    sumo_dir = tmp_path / "sumo_only"
    paths_sumo = save_eval_report(
        sumo_dir,
        sumo=sumo_pass,
        pipeline_meta={"exp_name": "sumo_only"},
    )
    assert set(paths_sumo) == {"sumo_summary", "sumo_runs", "report", "summary"}
    for path in paths_sumo.values():
        assert path.is_file()
    assert not (sumo_dir / "offline_summary.json").exists()
    assert not (sumo_dir / "offline_per_snapshot.csv").exists()

    saved_sumo_summary = _strict_json_loads(paths_sumo["sumo_summary"].read_text(encoding="utf-8"))
    assert saved_sumo_summary == sumo_pass.summary

    saved_runs = pd.read_csv(paths_sumo["sumo_runs"])
    assert len(saved_runs) == 2
    assert set(saved_runs["method"]) == {"seq2seq", "traffic_lights"}

    report_sumo = _strict_json_loads(paths_sumo["report"].read_text(encoding="utf-8"))
    assert report_sumo["offline"] is None
    assert report_sumo["sumo"] == sumo_pass.summary
    assert report_sumo["pipeline_meta"] == {"exp_name": "sumo_only"}
    assert datetime.fromisoformat(report_sumo["created_at"]).tzinfo is not None

    md_sumo = paths_sumo["summary"].read_text(encoding="utf-8")
    assert "`v1`" in md_sumo
    assert "## Live SUMO Evaluation" in md_sumo
    assert "PASS" in md_sumo
    assert "Per-Method & Arrival-Rate KPIs" in md_sumo
    assert "Paired Comparisons vs Baselines (Seq2Seq)" in md_sumo
    assert "traffic_lights" in md_sumo
    assert "20.00%" in md_sumo

    # 2. Combined offline + SUMO report (with a collision to verify FAIL banner).
    sumo_fail = evaluate_sumo(
        "models/v1",
        methods=("seq2seq", "traffic_lights"),
        arrival_rates=(0.1,),
        seeds=(100, 101),
        n_cars=10,
        crossing_time=2.0,
        switch_time=1.0,
    )
    snap = [
        Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0),
        Vehicle(id="U1", lane="U", movement="straight", arrival_time=0.5, crossing_time=2.0),
    ]
    offline_df = pd.DataFrame(
        [
            {
                "id": "s1",
                "switch_time": 1.0,
                "objective": "clearing_time",
                "vehicles": [dataclasses.asdict(v) for v in snap],
                "best_code": "LU",
            }
        ]
    )
    offline = evaluate_offline(_FixedCodePredictor("v1", "LU"), offline_df, ga_benchmark_samples=0)

    combined_dir = tmp_path / "combined"
    paths_both = save_eval_report(
        combined_dir,
        offline=offline,
        sumo=sumo_fail,
        pipeline_meta={"exp_name": "both"},
    )
    assert set(paths_both) == {
        "offline_summary",
        "offline_per_snapshot",
        "sumo_summary",
        "sumo_runs",
        "report",
        "summary",
    }
    report_both = _strict_json_loads(paths_both["report"].read_text(encoding="utf-8"))
    assert report_both["offline"] == offline.summary
    assert report_both["sumo"] == sumo_fail.summary

    md_both = paths_both["summary"].read_text(encoding="utf-8")
    assert "## Offline Test-Split Evaluation" in md_both
    assert "## Live SUMO Evaluation" in md_both
    assert "FAIL" in md_both
    assert "collisions: 1" in md_both
