"""Tests for scripts/run_seq2seq_pipeline.py (specs/seq2seq_eval.md, sections 6, 8 and 9).

Unit tests mock all heavy stages so they run 100% without PyTorch or SUMO.
The ``@pytest.mark.sumo`` smoke test runs the full pipeline end-to-end inside an
isolated ``tmp_path`` working directory so nothing lands in ``data/``, ``models/``
or ``results/``.
"""

import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from aim.calibration import CALIBRATION_PATH, CALIBRATION_TWO_WAY_PATH
from aim.fitness import SWITCH_TIME
from aim.seq2seq_eval import OfflineEvalResult, SumoEvalResult
from aim.sumo_env import DEFAULT_CROSSING_TIME, find_sumo
from aim.sumo_network import find_netconvert

_PIPELINE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_seq2seq_pipeline.py"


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
    """Import ``scripts/run_seq2seq_pipeline.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("run_seq2seq_pipeline", _PIPELINE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_train_result() -> SimpleNamespace:
    """Return a minimal training result object for mocked Stage 2 tests."""
    return SimpleNamespace(
        best_epoch=3,
        best_val_loss=0.321,
        val_token_accuracy=0.875,
        val_exact_match=0.5,
        train_time_s=1.25,
        history=[{"epoch": 1}, {"epoch": 2}, {"epoch": 3}],
    )


def _fake_offline_result(model_id: str = "exp_v1") -> OfflineEvalResult:
    """Return a minimal valid ``OfflineEvalResult`` for pipeline unit tests."""
    summary: dict[str, Any] = {
        "model_id": model_id,
        "n_snapshots": 4,
        "n_optimal_available": 4,
        "n_ga_benchmarked": 2,
        "constrained_valid_rate": 1.0,
        "constrained_invalid_rate": 0.0,
        "constrained_exact_match_rate": 0.75,
        "constrained_fitness_match_rate": 0.75,
        "constrained_beats_or_ties_fcfs_rate": 1.0,
        "mean_gain_vs_fcfs_pct": 14.0,
        "median_gain_vs_fcfs_pct": 14.0,
        "mean_gap_vs_target_pct": 0.5,
        "median_gap_vs_target_pct": 0.5,
        "max_gap_vs_target_pct": 1.0,
        "mean_gap_vs_optimal_pct": 0.5,
        "mean_gap_vs_ga_pct": 0.25,
        "free_valid_rate": 0.5,
        "free_invalid_rate": 0.5,
        "free_exact_match_rate": 0.5,
        "free_mean_gap_vs_target_pct": 0.0,
        "inference_time_ms": {"mean": 0.5, "median": 0.5, "p95": 0.6, "max": 0.6},
        "ga_runtime_ms": {"mean": 20.0, "median": 20.0, "p95": 25.0, "max": 25.0},
        "speedup_vs_ga": 40.0,
    }
    return OfflineEvalResult(
        model_id=model_id,
        n_snapshots=4,
        n_optimal_available=4,
        n_ga_benchmarked=2,
        summary=summary,
        per_snapshot=pd.DataFrame([{"snapshot_index": 0}, {"snapshot_index": 1}]),
    )


def _fake_sumo_result(model_id: str = "exp_v1", *, two_way: bool = False) -> SumoEvalResult:
    """Return a minimal valid ``SumoEvalResult`` for pipeline unit tests."""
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
                "clearing_time_mean": 75.0,
                "clearing_time_std": 0.0,
                "average_waiting_time_mean": 1.8,
                "average_waiting_time_std": 0.0,
                "max_waiting_time_mean": 4.5,
                "max_waiting_time_std": 0.0,
                "throughput_mean": 2880.0,
                "throughput_std": 0.0,
                "average_queue_length_mean": 0.4,
                "average_queue_length_std": 0.0,
                "max_queue_length_mean": 2.0,
                "max_queue_length_std": 0.0,
                "average_decision_time_ms_mean": 1.2,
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
                    "gain_pct_mean": 18.0,
                    "gain_pct_std": 0.0,
                    "gap_pct_mean": -18.0,
                    "gap_pct_std": 0.0,
                },
                "average_waiting_time": {
                    "gain_pct_mean": 25.0,
                    "gain_pct_std": 0.0,
                    "gap_pct_mean": -25.0,
                    "gap_pct_std": 0.0,
                },
                "decision_speedup": 0.6,
            }
        },
    }
    return SumoEvalResult(
        model_id=model_id,
        runs_df=pd.DataFrame([{"run_id": "r1", "method": "seq2seq"}]),
        summary=summary,
    )


def _patch_all_stages(
    monkeypatch: pytest.MonkeyPatch,
    script: ModuleType,
    *,
    dataset_seeds: set[int] | None = None,
    problems: dict[int, dict[str, int]] | None = None,
    model_id: str = "exp_v1",
) -> dict[str, Any]:
    """Patch all pipeline stages with lightweight fakes and record every call."""
    calls: dict[str, Any] = {
        "run_one": [],
        "build_snapshot_dataset": [],
        "save_dataset": [],
        "load_dataset": [],
        "train_seq2seq": [],
        "save_seq2seq_model": [],
        "load_test_split": [],
        "load_seq2seq_predictor": [],
        "evaluate_offline": [],
        "evaluate_sumo": [],
        "load_calibration": [],
    }
    fake_df = pd.DataFrame(
        {
            "id": ["s1", "s2"],
            "seed": [0, 1],
            "two_way": [True, True],
            "objective": ["clearing_time", "clearing_time"],
            "switch_time": [1.0, 1.0],
        }
    )
    effective_seeds = {0, 1, 2, 3, 4} if dataset_seeds is None else set(dataset_seeds)

    def fake_run_one(method: str, **kwargs: Any) -> SimpleNamespace:
        calls["run_one"].append({"method": method, **kwargs})
        run_id = f"{method}-r{kwargs['arrival_rate']}-s{kwargs['seed']}"
        counts = {"collisions": 0, "teleports": 0, **(problems or {}).get(kwargs["seed"], {})}
        return SimpleNamespace(run_id=run_id, **counts)

    def fake_build(run_dirs: list[Path], **kwargs: Any) -> pd.DataFrame:
        calls["build_snapshot_dataset"].append({"run_dirs": list(run_dirs), **kwargs})
        return fake_df

    def fake_save_dataset(df: pd.DataFrame, path: Path) -> None:
        calls["save_dataset"].append({"df": df, "path": Path(path)})

    def fake_load_dataset(path: Path) -> pd.DataFrame:
        calls["load_dataset"].append(Path(path))
        return fake_df

    def fake_train(
        df: pd.DataFrame, *, model_config: Any = None, train_config: Any = None
    ) -> SimpleNamespace:
        calls["train_seq2seq"].append(
            {"df": df, "model_config": model_config, "train_config": train_config}
        )
        return _fake_train_result()

    def fake_save_model(
        model_dir: str | Path, result: Any, *, metadata: dict[str, Any] | None = None
    ) -> dict[str, Path]:
        calls["save_seq2seq_model"].append(
            {"model_dir": Path(model_dir), "result": result, "metadata": metadata}
        )
        return {}

    def fake_load_test_split(
        model_dir: str | Path, dataset_path: str | Path | None = None
    ) -> tuple[pd.DataFrame, set[int], dict[str, Any]]:
        calls["load_test_split"].append(
            {
                "model_dir": Path(model_dir),
                "dataset_path": None if dataset_path is None else Path(dataset_path),
            }
        )
        return (
            fake_df,
            set(effective_seeds),
            {"dataset_path": "data/from_config.jsonl", "target_col": "best_code"},
        )

    def fake_load_predictor(model_path: str | Path, **kwargs: Any) -> SimpleNamespace:
        calls["load_seq2seq_predictor"].append({"model_path": Path(model_path), **kwargs})
        return SimpleNamespace(model_id=model_id)

    def fake_evaluate_offline(
        predictor: Any, test_df: pd.DataFrame, **kwargs: Any
    ) -> OfflineEvalResult:
        calls["evaluate_offline"].append({"predictor": predictor, "test_df": test_df, **kwargs})
        return _fake_offline_result(model_id)

    def fake_evaluate_sumo(model_path: str | Path, **kwargs: Any) -> SumoEvalResult:
        calls["evaluate_sumo"].append({"model_path": Path(model_path), **kwargs})
        return _fake_sumo_result(model_id, two_way=kwargs["two_way"])

    def fake_load_calibration(path: Path) -> dict[str, float]:
        calls["load_calibration"].append(Path(path))
        return {"crossing_time": 1.85, "switch_time": 0.95}

    monkeypatch.setattr(script, "run_one", fake_run_one)
    monkeypatch.setattr(script, "build_snapshot_dataset", fake_build)
    monkeypatch.setattr(script, "save_dataset", fake_save_dataset)
    monkeypatch.setattr(script, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(script, "train_seq2seq", fake_train)
    monkeypatch.setattr(script, "save_seq2seq_model", fake_save_model)
    monkeypatch.setattr(script, "load_test_split", fake_load_test_split)
    monkeypatch.setattr(script, "load_seq2seq_predictor", fake_load_predictor)
    monkeypatch.setattr(script, "evaluate_offline", fake_evaluate_offline)
    monkeypatch.setattr(script, "evaluate_sumo", fake_evaluate_sumo)
    monkeypatch.setattr(script, "load_calibration", fake_load_calibration)
    return calls


def test_import_never_touches_torch_or_traci() -> None:
    """Importing scripts/run_seq2seq_pipeline.py must never import torch or traci."""
    finder = _BlockedImportsFinder(("torch", "traci"))
    saved = {
        name: sys.modules.pop(name, None)
        for name in ("aim.seq2seq_eval", "aim.runner", "aim.snapshot_dataset")
    }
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


def test_build_parser_defaults_and_choices() -> None:
    """All CLI flags and defaults match specs/seq2seq_eval.md#6 and issue #91."""
    parser = _load_script().build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])

    args = parser.parse_args(["--exp-name", "two_way_v1"])
    assert args.exp_name == "two_way_v1"
    assert args.two_way is False
    assert args.placeholder_values is False

    # Stage 1 defaults
    assert args.dataset is None
    assert args.collect_methods == ["hybrid"]
    assert args.collect_rates == [0.1, 0.15, 0.2, 0.25]
    assert args.collect_seeds == [0, 1, 2, 3, 4]
    assert args.collect_n_cars == 60
    assert args.min_cars == 2
    assert args.min_codes == 2
    assert args.no_deduplicate is False
    assert args.brute_force_max_codes == 10_000
    assert args.strict is False

    # Stage 2 defaults
    assert args.model_path is None
    assert args.hidden_size == 64
    assert args.embed_dim == 16
    assert args.num_layers == 1
    assert args.dropout == pytest.approx(0.1)
    assert args.epochs == 40
    assert args.batch_size == 64
    assert args.lr == pytest.approx(1e-3)
    assert args.patience == 8
    assert args.val_ratio == pytest.approx(0.15)
    assert args.test_ratio == pytest.approx(0.15)
    assert args.group_col == "seed"
    assert args.seed == 0
    assert args.device == "cpu"

    # Stage 3 defaults
    assert args.ga_benchmark_samples == 50

    # Stage 4 defaults
    assert args.skip_sumo is False
    assert args.eval_methods == ["seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"]
    assert args.eval_rates == [0.1, 0.2]
    assert args.eval_seeds == [100, 101, 102, 103, 104]
    assert args.eval_n_cars == 60
    assert args.allow_seen_seeds is False

    # --group-col none converts to None
    assert parser.parse_args(["--exp-name", "x", "--group-col", "none"]).group_col is None
    assert parser.parse_args(["--exp-name", "x", "--group-col", "None"]).group_col is None

    # Invalid method choices rejected
    with pytest.raises(SystemExit):
        parser.parse_args(["--exp-name", "x", "--collect-methods", "traffic_lights"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--exp-name", "x", "--eval-methods", "brute_force"])


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", "foo/bar", r"foo\bar", "../escape", ".", "..", "/abs"],
)
def test_exp_name_validation_rejects_invalid_values(
    monkeypatch: pytest.MonkeyPatch, bad_name: str
) -> None:
    """AC1: --exp-name rejects empty strings and path separators before starting."""
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script)

    with pytest.raises(SystemExit) as exc_info:
        script.main(["--exp-name", bad_name])
    assert exc_info.value.code != 0
    assert calls["run_one"] == []
    assert calls["load_calibration"] == []


def test_overlapping_collect_and_eval_seeds_fail_fast_before_run_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: overlapping collect and eval seeds fail fast before run_one unless allowed."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script, dataset_seeds={0, 1, 2})

    # Fails fast before run_one or load_calibration is ever called.
    with pytest.raises(SystemExit) as exc_info:
        script.main(
            [
                "--exp-name",
                "overlap_fail",
                "--collect-rates",
                "0.2",
                "--collect-seeds",
                "0",
                "1",
                "2",
                "--eval-rates",
                "0.2",
                "--eval-seeds",
                "2",
                "100",
                "--placeholder-values",
            ]
        )
    assert exc_info.value.code != 0
    assert calls["run_one"] == []
    assert calls["train_seq2seq"] == []
    assert calls["evaluate_sumo"] == []

    # With --allow-seen-seeds: succeeds and passes forbidden_seeds=None.
    rc = script.main(
        [
            "--exp-name",
            "overlap_allowed",
            "--collect-rates",
            "0.2",
            "--collect-seeds",
            "0",
            "1",
            "2",
            "--eval-rates",
            "0.2",
            "--eval-seeds",
            "2",
            "100",
            "--placeholder-values",
            "--allow-seen-seeds",
        ]
    )
    assert rc == 0
    assert len(calls["run_one"]) == 3
    assert len(calls["evaluate_sumo"]) == 1
    assert calls["evaluate_sumo"][0]["forbidden_seeds"] is None


def test_overlapping_seeds_ignored_when_skip_sumo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fail-fast seed overlap check only applies when both Stage 1 and Stage 4 run."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script)

    rc = script.main(
        [
            "--exp-name",
            "offline_only",
            "--collect-rates",
            "0.2",
            "--collect-seeds",
            "0",
            "1",
            "--eval-seeds",
            "0",
            "--skip-sumo",
            "--placeholder-values",
        ]
    )
    assert rc == 0
    assert len(calls["run_one"]) == 2
    assert calls["evaluate_sumo"] == []


def test_full_pipeline_mocked_wires_all_stages_and_writes_reports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Full mocked pipeline executes Stages 1-5, forwards options, and writes reports."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script, dataset_seeds={0, 1, 2}, model_id="full_demo")

    rc = script.main(
        [
            "--exp-name",
            "full_demo",
            "--two-way",
            "--collect-methods",
            "hybrid",
            "fcfs",
            "--collect-rates",
            "0.15",
            "--collect-seeds",
            "0",
            "1",
            "--collect-n-cars",
            "24",
            "--min-cars",
            "3",
            "--min-codes",
            "4",
            "--no-deduplicate",
            "--brute-force-max-codes",
            "500",
            "--hidden-size",
            "32",
            "--embed-dim",
            "8",
            "--num-layers",
            "2",
            "--dropout",
            "0.2",
            "--epochs",
            "5",
            "--batch-size",
            "16",
            "--lr",
            "0.002",
            "--patience",
            "3",
            "--val-ratio",
            "0.2",
            "--test-ratio",
            "0.2",
            "--group-col",
            "none",
            "--seed",
            "7",
            "--device",
            "cpu",
            "--ga-benchmark-samples",
            "12",
            "--eval-methods",
            "seq2seq",
            "fcfs",
            "--eval-rates",
            "0.2",
            "--eval-seeds",
            "100",
            "101",
            "--eval-n-cars",
            "30",
        ]
    )
    assert rc == 0

    # Calibration lookup used CALIBRATION_TWO_WAY_PATH
    assert calls["load_calibration"] == [CALIBRATION_TWO_WAY_PATH]

    # Stage 1: 2 methods * 1 rate * 2 seeds = 4 runs
    assert len(calls["run_one"]) == 4
    assert all(c["record_snapshots"] is True for c in calls["run_one"])
    assert all(c["two_way"] is True for c in calls["run_one"])
    assert all(c["n_cars"] == 24 for c in calls["run_one"])
    assert all(c["crossing_time"] == pytest.approx(1.85) for c in calls["run_one"])
    assert all(c["switch_time"] == pytest.approx(0.95) for c in calls["run_one"])

    assert calls["build_snapshot_dataset"] == [
        {
            "run_dirs": [
                Path("sumo_output/hybrid-r0.15-s0"),
                Path("sumo_output/hybrid-r0.15-s1"),
                Path("sumo_output/fcfs-r0.15-s0"),
                Path("sumo_output/fcfs-r0.15-s1"),
            ],
            "min_cars": 3,
            "min_codes": 4,
            "deduplicate": False,
            "brute_force_max_codes": 500,
        }
    ]
    expected_dataset = Path("data/snapshots_full_demo.jsonl")
    assert len(calls["save_dataset"]) == 1
    assert calls["save_dataset"][0]["path"] == expected_dataset

    # Stage 2: loads dataset, trains, saves checkpoint under models/full_demo/
    assert calls["load_dataset"] == [expected_dataset]
    assert len(calls["train_seq2seq"]) == 1
    assert calls["train_seq2seq"][0]["model_config"] == {
        "hidden_size": 32,
        "embed_dim": 8,
        "num_layers": 2,
        "dropout": 0.2,
    }
    assert calls["train_seq2seq"][0]["train_config"] == {
        "epochs": 5,
        "batch_size": 16,
        "lr": pytest.approx(0.002),
        "patience": 3,
        "val_ratio": pytest.approx(0.2),
        "test_ratio": pytest.approx(0.2),
        "group_col": None,
        "seed": 7,
        "device": "cpu",
    }
    expected_model_dir = Path("models/full_demo")
    assert len(calls["save_seq2seq_model"]) == 1
    assert calls["save_seq2seq_model"][0]["model_dir"] == expected_model_dir
    assert calls["save_seq2seq_model"][0]["metadata"] == {
        "dataset_path": expected_dataset.as_posix(),
        "two_way": True,
        "objective": "clearing_time",
        "switch_time": 1.0,
    }

    # Stage 3: offline eval
    assert calls["load_test_split"] == [
        {"model_dir": expected_model_dir, "dataset_path": expected_dataset}
    ]
    assert calls["load_seq2seq_predictor"] == [{"model_path": expected_model_dir}]
    assert calls["evaluate_offline"][0]["target_col"] == "best_code"
    assert calls["evaluate_offline"][0]["ga_benchmark_samples"] == 12
    assert calls["evaluate_offline"][0]["seed"] == 7

    # Stage 4: live SUMO eval receives forbidden_seeds=all_dataset_seeds
    assert calls["evaluate_sumo"] == [
        {
            "model_path": expected_model_dir,
            "methods": ["seq2seq", "fcfs"],
            "arrival_rates": [0.2],
            "seeds": [100, 101],
            "n_cars": 30,
            "crossing_time": 1.85,
            "switch_time": 0.95,
            "two_way": True,
            "forbidden_seeds": {0, 1, 2},
        }
    ]

    # Stage 5: report files written under results/seq2seq/full_demo/
    report_dir = tmp_path / "results" / "seq2seq" / "full_demo"
    for filename in (
        "offline_summary.json",
        "offline_per_snapshot.csv",
        "sumo_summary.json",
        "sumo_runs.csv",
        "report.json",
        "summary.md",
    ):
        assert (report_dir / filename).is_file()

    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    assert report["pipeline_meta"]["exp_name"] == "full_demo"
    assert report["pipeline_meta"]["stages"] == {
        "collect": True,
        "train": True,
        "offline_eval": True,
        "sumo_eval": True,
    }
    assert report["pipeline_meta"]["calibration_source"] == CALIBRATION_TWO_WAY_PATH.as_posix()

    stdout = capsys.readouterr().out
    assert "full_demo" in stdout
    assert "collect:" in stdout
    assert "train:" in stdout
    assert "offline:" in stdout
    assert "sumo:" in stdout
    assert "results/seq2seq/full_demo" in stdout


def test_dataset_flag_skips_stage_1_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """AC1: --dataset skips Stage 1 (collection), runs Stage 2-4 with forbidden_seeds."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script, dataset_seeds={10, 11})
    existing = Path("data/existing.jsonl")

    rc = script.main(
        [
            "--exp-name",
            "from_dataset",
            "--dataset",
            str(existing),
            "--placeholder-values",
        ]
    )
    assert rc == 0
    assert calls["run_one"] == []
    assert calls["build_snapshot_dataset"] == []
    assert calls["save_dataset"] == []
    assert calls["load_dataset"] == [existing]
    assert len(calls["train_seq2seq"]) == 1
    assert len(calls["save_seq2seq_model"]) == 1
    assert calls["load_test_split"] == [
        {"model_dir": Path("models/from_dataset"), "dataset_path": existing}
    ]
    assert calls["evaluate_sumo"][0]["forbidden_seeds"] == {10, 11}
    assert calls["evaluate_sumo"][0]["crossing_time"] == DEFAULT_CROSSING_TIME
    assert calls["evaluate_sumo"][0]["switch_time"] == SWITCH_TIME
    assert calls["load_calibration"] == []


@pytest.mark.parametrize("with_dataset", [False, True])
def test_model_path_skips_stage_1_and_stage_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_dataset: bool
) -> None:
    """AC1: --model-path skips Stage 1 and Stage 2, evaluating the existing checkpoint."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script, dataset_seeds={5, 6})
    existing_model = Path("models/pretrained_v1")
    argv = [
        "--exp-name",
        "eval_existing",
        "--model-path",
        str(existing_model),
        "--placeholder-values",
    ]
    expected_ds: Path | None = None
    if with_dataset:
        expected_ds = Path("data/override.jsonl")
        argv.extend(["--dataset", str(expected_ds)])

    rc = script.main(argv)
    assert rc == 0
    assert calls["run_one"] == []
    assert calls["build_snapshot_dataset"] == []
    assert calls["save_dataset"] == []
    assert calls["load_dataset"] == []
    assert calls["train_seq2seq"] == []
    assert calls["save_seq2seq_model"] == []
    assert calls["load_test_split"] == [{"model_dir": existing_model, "dataset_path": expected_ds}]
    assert calls["load_seq2seq_predictor"] == [{"model_path": existing_model}]
    assert calls["evaluate_sumo"][0]["model_path"] == existing_model
    assert calls["evaluate_sumo"][0]["forbidden_seeds"] == {5, 6}


def test_skip_sumo_skips_stage_4_and_calibration_when_no_sumo_stage_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: --skip-sumo skips Stage 4; with --dataset or --model-path skips calibration too."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script)

    rc = script.main(
        [
            "--exp-name",
            "offline_iter",
            "--dataset",
            "data/existing.jsonl",
            "--skip-sumo",
        ]
    )
    assert rc == 0
    assert calls["run_one"] == []
    assert calls["evaluate_sumo"] == []
    assert calls["load_calibration"] == []
    assert len(calls["train_seq2seq"]) == 1
    assert len(calls["evaluate_offline"]) == 1

    report_dir = tmp_path / "results" / "seq2seq" / "offline_iter"
    assert (report_dir / "report.json").is_file()
    assert (report_dir / "summary.md").is_file()
    assert (report_dir / "offline_summary.json").is_file()
    assert not (report_dir / "sumo_summary.json").exists()


@pytest.mark.parametrize(
    ("two_way_flag", "expected_cal_path"),
    [
        ([], CALIBRATION_PATH),
        (["--two-way"], CALIBRATION_TWO_WAY_PATH),
    ],
)
def test_calibration_lookup_one_way_and_two_way(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    two_way_flag: list[str],
    expected_cal_path: Path,
) -> None:
    """AC1: verifies CALIBRATION_PATH vs CALIBRATION_TWO_WAY_PATH lookup."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script)

    rc = script.main(
        [
            "--exp-name",
            "cal_check",
            "--model-path",
            "models/pretrained",
            *two_way_flag,
        ]
    )
    assert rc == 0
    assert calls["load_calibration"] == [expected_cal_path]
    assert calls["evaluate_sumo"][0]["two_way"] is bool(two_way_flag)
    assert calls["evaluate_sumo"][0]["crossing_time"] == pytest.approx(1.85)
    assert calls["evaluate_sumo"][0]["switch_time"] == pytest.approx(0.95)


def test_missing_calibration_file_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing calibration JSON turns FileNotFoundError into SystemExit before Stage 1."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script)

    def missing_cal(path: Path) -> dict[str, float]:
        raise FileNotFoundError(f"missing calibration file: {path}")

    monkeypatch.setattr(script, "load_calibration", missing_cal)

    with pytest.raises(SystemExit, match="missing calibration file"):
        script.main(["--exp-name", "missing_cal", "--two-way"])
    assert calls["run_one"] == []


@pytest.mark.parametrize("problem", ["collisions", "teleports"])
def test_stage_1_bad_run_warns_and_skips_by_default_but_raises_with_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    problem: str,
) -> None:
    """Stage 1 excludes runs with collisions/teleports by default, or fails fast with --strict."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_all_stages(monkeypatch, script, problems={1: {problem: 2}})

    base_argv = [
        "--exp-name",
        "bad_run_check",
        "--collect-rates",
        "0.2",
        "--collect-seeds",
        "0",
        "1",
        "2",
        "--skip-sumo",
        "--placeholder-values",
    ]
    rc = script.main(base_argv)
    assert rc == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "hybrid-r0.2-s1" in warnings[0]
    assert calls["build_snapshot_dataset"][0]["run_dirs"] == [
        Path("sumo_output/hybrid-r0.2-s0"),
        Path("sumo_output/hybrid-r0.2-s2"),
    ]

    # With --strict: raises RuntimeError naming the failing run_id before building dataset.
    calls_strict = _patch_all_stages(monkeypatch, script, problems={1: {problem: 1}})
    with pytest.raises(RuntimeError, match=r"hybrid-r0\.2-s1"):
        script.main([*base_argv, "--strict"])
    assert calls_strict["build_snapshot_dataset"] == []
    assert calls_strict["train_seq2seq"] == []


def _sumo_and_torch_available() -> bool:
    """Return whether sumo, netconvert, traci and torch are all installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    sumo_home = os.environ.get("SUMO_HOME", "")
    in_tools = bool(sumo_home) and (Path(sumo_home) / "tools" / "traci").is_dir()
    has_traci = in_tools or importlib.util.find_spec("traci") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    return has_traci and has_torch


@pytest.mark.sumo
@pytest.mark.skipif(
    not _sumo_and_torch_available(),
    reason="SUMO (sumo, netconvert, traci) or torch is not installed",
)
def test_end_to_end_pipeline_sumo_smoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """AC2: tiny end-to-end SUMO + PyTorch pipeline smoke test in an isolated temp directory."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()

    exit_code = script.main(
        [
            "--exp-name",
            "smoke_e2e",
            "--placeholder-values",
            "--collect-methods",
            "hybrid",
            "--collect-rates",
            "0.2",
            "--collect-seeds",
            "0",
            "1",
            "2",
            "--collect-n-cars",
            "20",
            "--hidden-size",
            "16",
            "--embed-dim",
            "8",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--ga-benchmark-samples",
            "2",
            "--eval-methods",
            "seq2seq",
            "fcfs",
            "--eval-rates",
            "0.2",
            "--eval-seeds",
            "100",
            "--eval-n-cars",
            "20",
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "data" / "snapshots_smoke_e2e.jsonl").is_file()
    assert (tmp_path / "models" / "smoke_e2e" / "weights.pt").is_file()

    report_dir = tmp_path / "results" / "seq2seq" / "smoke_e2e"
    report_path = report_dir / "report.json"
    summary_path = report_dir / "summary.md"
    assert report_path.is_file()
    assert summary_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["offline"]["constrained_valid_rate"] == pytest.approx(1.0)
    assert report["sumo"]["total_collisions"] == 0
    assert report["sumo"]["total_teleports"] == 0
