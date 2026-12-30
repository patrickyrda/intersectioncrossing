"""Tests for scripts/eval_seq2seq.py (specs/seq2seq_eval.md, sections 5, 8 and 9).

All tests mock the evaluation / predictor / calibration helpers and run 100%
without PyTorch or SUMO.
"""

import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH
from aim.fitness import SWITCH_TIME
from aim.seq2seq_eval import OfflineEvalResult, SumoEvalResult
from aim.sumo_env import DEFAULT_CROSSING_TIME

_EVAL_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "eval_seq2seq.py"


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


def _load_script() -> ModuleType:
    """Import ``scripts/eval_seq2seq.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("eval_seq2seq", _EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_offline_result(model_id: str = "v1") -> OfflineEvalResult:
    """Return a minimal valid ``OfflineEvalResult`` for CLI tests."""
    summary: dict[str, Any] = {
        "model_id": model_id,
        "n_snapshots": 2,
        "n_optimal_available": 2,
        "n_ga_benchmarked": 0,
        "constrained_valid_rate": 1.0,
        "constrained_invalid_rate": 0.0,
        "constrained_exact_match_rate": 0.5,
        "constrained_fitness_match_rate": 0.5,
        "constrained_beats_or_ties_fcfs_rate": 1.0,
        "mean_gain_vs_fcfs_pct": 12.5,
        "median_gain_vs_fcfs_pct": 12.5,
        "mean_gap_vs_target_pct": 1.25,
        "median_gap_vs_target_pct": 1.25,
        "max_gap_vs_target_pct": 2.5,
        "mean_gap_vs_optimal_pct": 1.25,
        "mean_gap_vs_ga_pct": None,
        "free_valid_rate": 0.5,
        "free_invalid_rate": 0.5,
        "free_exact_match_rate": 0.5,
        "free_mean_gap_vs_target_pct": 0.0,
        "inference_time_ms": {"mean": 0.42, "median": 0.4, "p95": 0.5, "max": 0.5},
        "ga_runtime_ms": None,
        "speedup_vs_ga": None,
    }
    return OfflineEvalResult(
        model_id=model_id,
        n_snapshots=2,
        n_optimal_available=2,
        n_ga_benchmarked=0,
        summary=summary,
        per_snapshot=pd.DataFrame([{"snapshot_index": 0}, {"snapshot_index": 1}]),
    )


def _fake_sumo_result(model_id: str = "v1", *, two_way: bool = True) -> SumoEvalResult:
    """Return a minimal valid ``SumoEvalResult`` for CLI tests."""
    summary: dict[str, Any] = {
        "model_id": model_id,
        "methods": ["seq2seq", "fcfs"],
        "arrival_rates": [0.1],
        "seeds": [100],
        "n_cars": 60,
        "crossing_time": 2.0,
        "switch_time": 1.0,
        "two_way": two_way,
        "n_runs": 2,
        "total_collisions": 0,
        "total_teleports": 0,
        "by_method_rate": [
            {
                "method": "seq2seq",
                "arrival_rate": 0.1,
                "n_seeds": 1,
                "clearing_time_mean": 80.0,
                "clearing_time_std": 0.0,
                "average_waiting_time_mean": 2.0,
                "average_waiting_time_std": 0.0,
                "max_waiting_time_mean": 5.0,
                "max_waiting_time_std": 0.0,
                "throughput_mean": 2700.0,
                "throughput_std": 0.0,
                "average_queue_length_mean": 0.5,
                "average_queue_length_std": 0.0,
                "max_queue_length_mean": 2.0,
                "max_queue_length_std": 0.0,
                "average_decision_time_ms_mean": 1.5,
                "average_decision_time_ms_std": 0.0,
                "collisions_total": 0,
                "teleports_total": 0,
                "fallback_count_total": 0,
            }
        ],
        "paired_vs_baselines": {
            "fcfs": {
                "n_pairs": 1,
                "clearing_time": {
                    "gain_pct_mean": 20.0,
                    "gain_pct_std": 0.0,
                    "gap_pct_mean": -20.0,
                    "gap_pct_std": 0.0,
                },
                "average_waiting_time": {
                    "gain_pct_mean": 30.0,
                    "gain_pct_std": 0.0,
                    "gap_pct_mean": -30.0,
                    "gap_pct_std": 0.0,
                },
                "decision_speedup": 0.5,
            }
        },
    }
    return SumoEvalResult(
        model_id=model_id,
        runs_df=pd.DataFrame([{"run_id": "r1", "method": "seq2seq"}]),
        summary=summary,
    )


def _write_config(model_dir: Path, metadata: dict[str, Any] | None = None) -> Path:
    """Create a fake checkpoint directory with ``config.json`` and ``weights.pt``."""
    model_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = {"schema_version": 1}
    if metadata is not None:
        config["metadata"] = metadata
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    weights = model_dir / "weights.pt"
    weights.write_bytes(b"")
    return weights


def test_import_never_touches_torch_or_traci() -> None:
    """AC3: importing scripts/eval_seq2seq.py must never attempt to import torch or traci."""
    finder = _BlockedImportsFinder(("torch", "traci"))
    saved = {name: sys.modules.pop(name, None) for name in ("aim.seq2seq_eval", "aim.runner")}
    sys.meta_path.insert(0, finder)
    try:
        module = _load_script()
        assert hasattr(module, "build_parser")
        assert hasattr(module, "main")
        assert finder.attempts == []
    finally:
        sys.meta_path.remove(finder)
        for name, mod in saved.items():
            if mod is not None:
                sys.modules[name] = mod


def test_build_parser_defaults_and_flag_validation() -> None:
    """AC1: checks required --model-path, all spec defaults, BooleanOptionalAction & errors."""
    script = _load_script()
    parser = script.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])

    args = parser.parse_args(["--model-path", "models/v1"])
    assert args.model_path == Path("models/v1")
    assert args.dataset is None
    assert args.external_test_dataset is None
    assert args.skip_offline is False
    assert args.skip_sumo is False
    assert args.ga_benchmark_samples == 50
    assert args.seed == 0
    assert args.sumo_methods == ["seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"]
    assert args.arrival_rates == [0.1, 0.2]
    assert args.eval_seeds == [100, 101, 102, 103, 104]
    assert args.n_cars == 60
    assert args.two_way is None
    assert args.placeholder_values is False
    assert args.allow_seen_seeds is False
    assert args.out is None

    assert parser.parse_args(["--model-path", "m", "--two-way"]).two_way is True
    assert parser.parse_args(["--model-path", "m", "--no-two-way"]).two_way is False

    with pytest.raises(SystemExit):
        parser.parse_args(["--model-path", "m", "--sumo-methods", "brute_force"])

    with pytest.raises(SystemExit):
        script.main(["--model-path", "m", "--skip-offline", "--skip-sumo"])


@pytest.mark.parametrize(
    ("config_metadata", "cli_flags", "use_weights_file", "expected_two_way", "expected_cal_path"),
    [
        ({"two_way": False}, ["--two-way"], False, True, CALIBRATION_TWO_WAY_PATH),
        ({"two_way": True}, ["--no-two-way"], False, False, CALIBRATION_PATH),
        ({"two_way": True}, [], False, True, CALIBRATION_TWO_WAY_PATH),
        ({"two_way": False}, [], False, False, CALIBRATION_PATH),
        ({}, [], False, False, CALIBRATION_PATH),
        ({"two_way": None}, [], False, False, CALIBRATION_PATH),
        (None, [], False, False, CALIBRATION_PATH),
        ({"two_way": True}, [], True, True, CALIBRATION_TWO_WAY_PATH),
    ],
)
def test_two_way_resolution_and_calibration_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_metadata: dict[str, Any] | None,
    cli_flags: list[str],
    use_weights_file: bool,
    expected_two_way: bool,
    expected_cal_path: Path,
) -> None:
    """AC1: --two-way forces True, --no-two-way forces False, omitted infers from config.json."""
    script = _load_script()
    model_dir = tmp_path / "models" / "ckpt_v1"
    weights_path = _write_config(model_dir, metadata=config_metadata)
    target_model = weights_path if use_weights_file else model_dir

    cal_calls: list[Path] = []
    sumo_calls: list[dict[str, Any]] = []

    def fake_load_calibration(path: Path) -> dict[str, float]:
        cal_calls.append(Path(path))
        return {"crossing_time": 1.85, "switch_time": 0.95}

    def fake_evaluate_sumo(model_path: str | Path, **kwargs: Any) -> SumoEvalResult:
        sumo_calls.append({"model_path": model_path, **kwargs})
        return _fake_sumo_result("ckpt_v1", two_way=kwargs["two_way"])

    monkeypatch.setattr(script, "load_calibration", fake_load_calibration)
    monkeypatch.setattr(script, "evaluate_sumo", fake_evaluate_sumo)
    monkeypatch.setattr(script, "save_eval_report", lambda *a, **kw: {})

    rc = script.main(
        [
            "--model-path",
            str(target_model),
            "--skip-offline",
            "--allow-seen-seeds",
            *cli_flags,
        ]
    )

    assert rc == 0
    assert cal_calls == [expected_cal_path]
    assert len(sumo_calls) == 1
    assert sumo_calls[0]["two_way"] is expected_two_way
    assert sumo_calls[0]["crossing_time"] == pytest.approx(1.85)
    assert sumo_calls[0]["switch_time"] == pytest.approx(0.95)


def test_missing_calibration_file_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing calibration JSON turns FileNotFoundError into SystemExit."""
    script = _load_script()
    model_dir = tmp_path / "models" / "v1"
    _write_config(model_dir, metadata={"two_way": True})

    def missing_cal(path: Path) -> dict[str, float]:
        raise FileNotFoundError(f"missing: {path}")

    monkeypatch.setattr(script, "load_calibration", missing_cal)

    with pytest.raises(SystemExit, match="missing"):
        script.main(["--model-path", str(model_dir), "--skip-offline", "--allow-seen-seeds"])


def test_main_full_flow_default_out_placeholders_and_forbidden_seeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC2 & AC3: full offline+SUMO flow, default --out, placeholders & forbidden_seeds."""
    script = _load_script()
    model_dir = tmp_path / "models" / "two_way_v1"
    _write_config(model_dir, metadata={"two_way": True})
    dataset_override = tmp_path / "custom.jsonl"

    fake_df = pd.DataFrame([{"id": "s1"}])
    fake_seeds = {0, 1, 2, 3, 4}
    fake_meta = {"dataset_path": dataset_override.as_posix(), "target_col": "custom_code"}
    fake_predictor = SimpleNamespace(model_id="two_way_v1")
    fake_offline = _fake_offline_result("two_way_v1")
    fake_sumo = _fake_sumo_result("two_way_v1", two_way=True)

    calls: dict[str, Any] = {}

    def fake_load_test_split(
        model_path: str | Path, dataset_path: str | Path | None = None
    ) -> tuple[pd.DataFrame, set[int], dict[str, Any]]:
        calls["load_test_split"] = (Path(model_path), dataset_path)
        return fake_df, fake_seeds, fake_meta

    def fake_load_predictor(model_path: str | Path) -> Any:
        calls["load_predictor"] = Path(model_path)
        return fake_predictor

    def fake_evaluate_offline(
        predictor: Any, test_df: pd.DataFrame, **kwargs: Any
    ) -> OfflineEvalResult:
        calls["evaluate_offline"] = {"predictor": predictor, "test_df": test_df, **kwargs}
        return fake_offline

    def fake_evaluate_sumo(model_path: str | Path, **kwargs: Any) -> SumoEvalResult:
        calls["evaluate_sumo"] = {"model_path": Path(model_path), **kwargs}
        return fake_sumo

    def fake_save_report(out_dir: str | Path, **kwargs: Any) -> dict[str, Path]:
        calls["save_eval_report"] = {"out_dir": Path(out_dir), **kwargs}
        return {}

    def fail_load_calibration(path: Path) -> dict[str, float]:
        raise AssertionError("load_calibration must not be called with --placeholder-values")

    monkeypatch.setattr(script, "load_test_split", fake_load_test_split)
    monkeypatch.setattr(script, "load_seq2seq_predictor", fake_load_predictor)
    monkeypatch.setattr(script, "evaluate_offline", fake_evaluate_offline)
    monkeypatch.setattr(script, "evaluate_sumo", fake_evaluate_sumo)
    monkeypatch.setattr(script, "save_eval_report", fake_save_report)
    monkeypatch.setattr(script, "load_calibration", fail_load_calibration)

    # Default (no --allow-seen-seeds): forbidden_seeds=all_dataset_seeds.
    rc = script.main(
        [
            "--model-path",
            str(model_dir),
            "--dataset",
            str(dataset_override),
            "--ga-benchmark-samples",
            "10",
            "--seed",
            "7",
            "--sumo-methods",
            "seq2seq",
            "fcfs",
            "--arrival-rates",
            "0.15",
            "--eval-seeds",
            "200",
            "201",
            "--n-cars",
            "25",
            "--placeholder-values",
        ]
    )
    assert rc == 0
    assert calls["load_test_split"] == (model_dir, dataset_override)
    assert calls["load_predictor"] == model_dir
    assert calls["evaluate_offline"] == {
        "predictor": fake_predictor,
        "test_df": fake_df,
        "target_col": "custom_code",
        "ga_benchmark_samples": 10,
        "seed": 7,
    }
    assert calls["evaluate_sumo"] == {
        "model_path": model_dir,
        "methods": ["seq2seq", "fcfs"],
        "arrival_rates": [0.15],
        "seeds": [200, 201],
        "n_cars": 25,
        "crossing_time": DEFAULT_CROSSING_TIME,
        "switch_time": SWITCH_TIME,
        "two_way": True,
        "forbidden_seeds": fake_seeds,
    }
    assert calls["save_eval_report"]["out_dir"] == Path("results/seq2seq/two_way_v1")
    assert calls["save_eval_report"]["offline"] is fake_offline
    assert calls["save_eval_report"]["sumo"] is fake_sumo

    stdout = capsys.readouterr().out
    assert "two_way_v1" in stdout
    assert "offline:" in stdout
    assert "sumo:" in stdout
    assert "results/seq2seq/two_way_v1" in stdout

    # With --allow-seen-seeds: forbidden_seeds=None.
    rc_allowed = script.main(
        [
            "--model-path",
            str(model_dir),
            "--placeholder-values",
            "--allow-seen-seeds",
        ]
    )
    assert rc_allowed == 0
    assert calls["evaluate_sumo"]["forbidden_seeds"] is None


def test_external_test_dataset_and_skip_sumo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC2: --external-test-dataset uses load_dataset instead of load_test_split; --skip-sumo."""
    script = _load_script()
    model_dir = tmp_path / "models" / "ext_v1"
    _write_config(model_dir, metadata={"two_way": True})
    ext_path = tmp_path / "external_test.jsonl"

    ext_df = pd.DataFrame([{"id": "e1", "seed": 50}, {"id": "e2", "seed": 51}])
    seen: dict[str, Any] = {}

    def fail_load_test_split(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_test_split must not be called with --external-test-dataset")

    def fail_evaluate_sumo(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("evaluate_sumo must not be called with --skip-sumo")

    def fail_load_calibration(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_calibration must not be called with --skip-sumo")

    def fake_load_dataset(path: str | Path) -> pd.DataFrame:
        seen["load_dataset"] = Path(path)
        return ext_df

    def fake_evaluate_offline(
        predictor: Any, test_df: pd.DataFrame, **kwargs: Any
    ) -> OfflineEvalResult:
        seen["test_df"] = test_df
        seen["offline_kwargs"] = kwargs
        return _fake_offline_result("ext_v1")

    def fake_save_report(out_dir: str | Path, **kwargs: Any) -> dict[str, Path]:
        seen["save"] = {"out_dir": Path(out_dir), **kwargs}
        return {}

    monkeypatch.setattr(script, "load_test_split", fail_load_test_split)
    monkeypatch.setattr(script, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        script, "load_seq2seq_predictor", lambda p: SimpleNamespace(model_id="ext_v1")
    )
    monkeypatch.setattr(script, "evaluate_offline", fake_evaluate_offline)
    monkeypatch.setattr(script, "evaluate_sumo", fail_evaluate_sumo)
    monkeypatch.setattr(script, "load_calibration", fail_load_calibration)
    monkeypatch.setattr(script, "save_eval_report", fake_save_report)

    rc = script.main(
        [
            "--model-path",
            str(model_dir),
            "--external-test-dataset",
            str(ext_path),
            "--skip-sumo",
        ]
    )
    assert rc == 0
    assert seen["load_dataset"] == ext_path
    assert seen["test_df"] is ext_df
    assert seen["offline_kwargs"]["target_col"] == "best_code"
    assert seen["save"]["offline"] is not None
    assert seen["save"]["sumo"] is None
    assert seen["save"]["out_dir"] == Path("results/seq2seq/ext_v1")
    assert seen["save"]["pipeline_meta"]["external_test_dataset"] == ext_path.as_posix()


def test_skip_offline_still_enforces_forbidden_seeds_unless_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC2: --skip-offline skips offline eval; loads dataset seeds unless --allow-seen-seeds."""
    script = _load_script()
    model_dir = tmp_path / "models" / "sumo_only_v1"
    _write_config(model_dir, metadata={"two_way": False})

    split_calls = 0
    sumo_calls: list[dict[str, Any]] = []
    save_calls: list[dict[str, Any]] = []

    def fail_offline(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("offline helpers must not be called with --skip-offline")

    def fake_load_test_split(
        model_path: str | Path, dataset_path: str | Path | None = None
    ) -> tuple[pd.DataFrame, set[int], dict[str, Any]]:
        nonlocal split_calls
        split_calls += 1
        return pd.DataFrame(), {10, 11}, {"dataset_path": "data/train.jsonl"}

    def fake_evaluate_sumo(model_path: str | Path, **kwargs: Any) -> SumoEvalResult:
        sumo_calls.append(kwargs)
        return _fake_sumo_result("sumo_only_v1", two_way=kwargs["two_way"])

    def fake_save_report(out_dir: str | Path, **kwargs: Any) -> dict[str, Path]:
        save_calls.append({"out_dir": Path(out_dir), **kwargs})
        return {}

    monkeypatch.setattr(script, "load_seq2seq_predictor", fail_offline)
    monkeypatch.setattr(script, "evaluate_offline", fail_offline)
    monkeypatch.setattr(script, "load_test_split", fake_load_test_split)
    monkeypatch.setattr(script, "evaluate_sumo", fake_evaluate_sumo)
    monkeypatch.setattr(script, "save_eval_report", fake_save_report)

    custom_out = tmp_path / "custom_out"
    rc1 = script.main(
        [
            "--model-path",
            str(model_dir),
            "--skip-offline",
            "--placeholder-values",
            "--out",
            str(custom_out),
        ]
    )
    assert rc1 == 0
    assert split_calls == 1
    assert sumo_calls[-1]["forbidden_seeds"] == {10, 11}
    assert save_calls[-1]["offline"] is None
    assert save_calls[-1]["sumo"] is not None
    assert save_calls[-1]["out_dir"] == custom_out

    # With --allow-seen-seeds: does not call load_test_split and passes forbidden_seeds=None.
    rc2 = script.main(
        [
            "--model-path",
            str(model_dir),
            "--skip-offline",
            "--placeholder-values",
            "--allow-seen-seeds",
        ]
    )
    assert rc2 == 0
    assert split_calls == 1
    assert sumo_calls[-1]["forbidden_seeds"] is None


def test_main_writes_real_eval_reports_with_save_eval_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC3: end-to-end report writing via real save_eval_report (still no PyTorch/SUMO)."""
    script = _load_script()
    model_dir = tmp_path / "models" / "e2e_v1"
    _write_config(model_dir, metadata={"two_way": True})
    out_dir = tmp_path / "reports" / "e2e_v1"

    monkeypatch.setattr(
        script,
        "load_test_split",
        lambda p, dataset_path=None: (pd.DataFrame([{"id": "s1"}]), {0, 1}, {}),
    )
    monkeypatch.setattr(
        script, "load_seq2seq_predictor", lambda p: SimpleNamespace(model_id="e2e_v1")
    )
    monkeypatch.setattr(script, "evaluate_offline", lambda *a, **kw: _fake_offline_result("e2e_v1"))
    monkeypatch.setattr(script, "evaluate_sumo", lambda *a, **kw: _fake_sumo_result("e2e_v1"))

    rc = script.main(
        [
            "--model-path",
            str(model_dir),
            "--placeholder-values",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    for filename in (
        "offline_summary.json",
        "offline_per_snapshot.csv",
        "sumo_summary.json",
        "sumo_runs.csv",
        "report.json",
        "summary.md",
    ):
        assert (out_dir / filename).is_file()

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert report["offline"]["model_id"] == "e2e_v1"
    assert report["sumo"]["model_id"] == "e2e_v1"
    assert report["pipeline_meta"]["calibration_source"] == "placeholders"

    stdout = capsys.readouterr().out
    assert "e2e_v1" in stdout
    assert "vs fcfs" in stdout
    assert out_dir.as_posix() in stdout
