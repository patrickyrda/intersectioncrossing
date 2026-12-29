"""Tests for aim.seq2seq_eval (specs/seq2seq_eval.md, sections 1, 2, 4, 7 and 8).

All tests use fake predictors and run without PyTorch or SUMO.
"""

import dataclasses
import importlib
import importlib.abc
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import aim.seq2seq_eval as seq2seq_eval
from aim.dataset import save_dataset
from aim.fcfs import fcfs
from aim.ga import GAConfig
from aim.generator import generate_batch
from aim.model import Vehicle
from aim.seq2seq_data import split_dataset
from aim.seq2seq_eval import (
    OfflineEvalResult,
    evaluate_offline,
    load_test_split,
    save_eval_report,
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


class _MappingPredictor:
    """Fake predictor returning scripted constrained and free codes per snapshot key."""

    def __init__(
        self,
        model_id: str,
        constrained_by_first_id: dict[str, str],
        free_by_first_id: dict[str, str],
    ) -> None:
        self.model_id = model_id
        self._constrained = constrained_by_first_id
        self._free = free_by_first_id

    def predict_with_mode(
        self, vehicles: list[Vehicle], switch_time: float, *, constrained: bool
    ) -> str:
        first_id = vehicles[0].id
        table = self._constrained if constrained else self._free
        return table[first_id]


def _make_dataset(n_rows: int = 20, *, two_way: bool = True) -> pd.DataFrame:
    """Build a small deterministic labelled DataFrame for split/eval tests."""
    batches = [generate_batch(2 + seed % 5, seed=seed, two_way=two_way) for seed in range(n_rows)]
    return pd.DataFrame(
        {
            "id": [f"snap-{seed}" for seed in range(n_rows)],
            "seed": list(range(n_rows)),
            "two_way": [two_way] * n_rows,
            "objective": ["clearing_time"] * n_rows,
            "switch_time": [1.0] * n_rows,
            "vehicles": [[dataclasses.asdict(v) for v in batch] for batch in batches],
            "best_code": [fcfs(batch) for batch in batches],
        }
    )


def _write_fake_checkpoint(
    model_dir: Path,
    *,
    dataset_path: Path | None,
    split_sizes: dict[str, int],
    train_config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write ``config.json``, ``metrics.json`` and an empty ``weights.pt`` file."""
    model_dir.mkdir(parents=True, exist_ok=True)
    tc = {
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "group_col": "seed",
        "target_col": "best_code",
        "seed": 0,
        **(train_config or {}),
    }
    config: dict[str, Any] = {"schema_version": 1, "arch": "gru_attn"}
    if metadata is not None:
        config["metadata"] = metadata
    elif dataset_path is not None:
        config["metadata"] = {
            "dataset_path": dataset_path.as_posix(),
            "two_way": True,
            "objective": "clearing_time",
            "switch_time": 1.0,
        }
    metrics = {"train_config": tc, "split_sizes": split_sizes}
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    weights_path = model_dir / "weights.pt"
    weights_path.write_bytes(b"")
    return weights_path


def _worked_example_df() -> pd.DataFrame:
    """Build the exact 2-snapshot worked example from specs/seq2seq_eval.md#7."""
    snap1 = [
        Vehicle(id="R1", lane="R", movement="straight", arrival_time=0.2, crossing_time=2.0),
        Vehicle(id="L2", lane="L", movement="straight", arrival_time=1.0, crossing_time=2.0),
        Vehicle(id="U1", lane="U", movement="straight", arrival_time=2.0, crossing_time=2.0),
        Vehicle(id="R2", lane="R", movement="straight", arrival_time=2.5, crossing_time=2.0),
    ]
    snap2 = [
        Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0),
        Vehicle(id="U1", lane="U", movement="straight", arrival_time=0.5, crossing_time=2.0),
        Vehicle(id="L2", lane="L", movement="straight", arrival_time=1.0, crossing_time=2.0),
    ]
    return pd.DataFrame(
        [
            {
                "id": "worked-1",
                "seed": 1,
                "switch_time": 1.0,
                "objective": "clearing_time",
                "vehicles": [dataclasses.asdict(v) for v in snap1],
                "best_code": "LRRU",
                "optimal_fitness": 7.5,
            },
            {
                "id": "worked-2",
                "seed": 2,
                "switch_time": 1.0,
                "objective": "clearing_time",
                "vehicles": [dataclasses.asdict(v) for v in snap2],
                "best_code": "LLU",
                "optimal_fitness": 7.0,
            },
        ]
    )


def test_import_never_touches_torch_or_traci() -> None:
    """Section 8: importing aim.seq2seq_eval must never attempt to import torch or traci."""
    finder = _BlockedImportsFinder(("torch", "traci"))
    saved_module = sys.modules.pop("aim.seq2seq_eval", None)
    sys.meta_path.insert(0, finder)
    try:
        reloaded = importlib.import_module("aim.seq2seq_eval")
        assert hasattr(reloaded, "evaluate_offline")
        assert finder.attempts == []
    finally:
        sys.meta_path.remove(finder)
        if saved_module is not None:
            sys.modules["aim.seq2seq_eval"] = saved_module


def test_load_test_split_reconstructs_exact_split_and_metadata(tmp_path: Path) -> None:
    """AC1: accepts model_dir or weights.pt, reproduces split_dataset, returns seeds & meta."""
    df = _make_dataset(20, two_way=True)
    dataset_path = tmp_path / "snapshots.jsonl"
    save_dataset(df, dataset_path)
    train_df, val_df, expected_test_df = split_dataset(
        df, val_ratio=0.15, test_ratio=0.15, group_col="seed", seed=4
    )
    split_sizes = {"train": len(train_df), "val": len(val_df), "test": len(expected_test_df)}
    model_dir = tmp_path / "models" / "v1"
    weights_path = _write_fake_checkpoint(
        model_dir,
        dataset_path=dataset_path,
        split_sizes=split_sizes,
        train_config={"seed": 4},
    )

    for candidate in (model_dir, weights_path):
        test_df, all_seeds, meta = load_test_split(candidate)
        assert list(test_df["id"]) == list(expected_test_df["id"])
        assert all_seeds == set(range(20))
        expected_seen = sorted(set(train_df["seed"]) | set(val_df["seed"]))
        assert meta == {
            "dataset_path": dataset_path.as_posix(),
            "target_col": "best_code",
            "group_col": "seed",
            "split_seed": 4,
            "two_way": True,
            "objective": "clearing_time",
            "switch_time": 1.0,
            "seen_train_val_seeds": expected_seen,
        }
        assert set(meta["seen_train_val_seeds"]).isdisjoint(set(test_df["seed"]))


def test_load_test_split_override_and_missing_seed_column(tmp_path: Path) -> None:
    """Edge case: dataset_path override works without config metadata and without seed col."""
    df = _make_dataset(10, two_way=False).drop(columns=["seed"])
    dataset_path = tmp_path / "no_seed.jsonl"
    save_dataset(df, dataset_path)
    train_df, val_df, expected_test_df = split_dataset(
        df, val_ratio=0.2, test_ratio=0.2, group_col=None, seed=1
    )
    model_dir = tmp_path / "models" / "noseed"
    _write_fake_checkpoint(
        model_dir,
        dataset_path=None,
        split_sizes={"train": len(train_df), "val": len(val_df), "test": len(expected_test_df)},
        train_config={"val_ratio": 0.2, "test_ratio": 0.2, "group_col": None, "seed": 1},
    )

    test_df, all_seeds, meta = load_test_split(model_dir, dataset_path=dataset_path)
    assert list(test_df["id"]) == list(expected_test_df["id"])
    assert all_seeds == set()
    assert meta["seen_train_val_seeds"] == []
    assert meta["two_way"] is False
    assert meta["objective"] == "clearing_time"
    assert meta["switch_time"] == 1.0


def test_load_test_split_errors(tmp_path: Path) -> None:
    """AC1: missing files raise FileNotFoundError; bad dataset_path or split raises ValueError."""
    df = _make_dataset(20)
    dataset_path = tmp_path / "data.jsonl"
    save_dataset(df, dataset_path)
    train_df, val_df, test_df = split_dataset(df, val_ratio=0.15, test_ratio=0.15, seed=0)
    split_sizes = {"train": len(train_df), "val": len(val_df), "test": len(test_df)}

    # Missing config.json or metrics.json
    empty_dir = tmp_path / "empty_model"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_test_split(empty_dir)

    (empty_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="metrics.json"):
        load_test_split(empty_dir)

    # No dataset_path anywhere
    no_path_dir = tmp_path / "no_path"
    _write_fake_checkpoint(no_path_dir, dataset_path=None, split_sizes=split_sizes)
    with pytest.raises(ValueError, match="dataset_path"):
        load_test_split(no_path_dir)

    # Non-existent dataset file
    missing_ds_dir = tmp_path / "missing_ds"
    _write_fake_checkpoint(
        missing_ds_dir, dataset_path=tmp_path / "ghost.jsonl", split_sizes=split_sizes
    )
    with pytest.raises(FileNotFoundError, match="ghost.jsonl"):
        load_test_split(missing_ds_dir)

    # Dataset modified after training -> split_sizes mismatch
    edited_dir = tmp_path / "edited"
    _write_fake_checkpoint(edited_dir, dataset_path=dataset_path, split_sizes=split_sizes)
    save_dataset(df.iloc[:-1], dataset_path)
    with pytest.raises(ValueError, match="dataset_path"):
        load_test_split(edited_dir)


def test_evaluate_offline_matches_worked_example_and_does_not_mutate_df() -> None:
    """AC2: reproduces the exact 2-snapshot worked example in specs/seq2seq_eval.md#7."""
    test_df = _worked_example_df()
    before_json = test_df.to_json()
    predictor = _MappingPredictor(
        model_id="worked-v1",
        constrained_by_first_id={"R1": "RLRU", "L1": "ULL"},
        free_by_first_id={"R1": "LLRU", "L1": "LLU"},
    )

    result = evaluate_offline(predictor, test_df, ga_benchmark_samples=0)

    assert isinstance(result, OfflineEvalResult)
    assert test_df.to_json() == before_json
    assert result.model_id == "worked-v1"
    assert result.n_snapshots == 2
    assert result.n_optimal_available == 2
    assert result.n_ga_benchmarked == 0

    s = result.summary
    assert s["constrained_valid_rate"] == pytest.approx(1.0)
    assert s["constrained_invalid_rate"] == pytest.approx(0.0)
    assert s["constrained_valid_rate"] + s["constrained_invalid_rate"] == pytest.approx(1.0)
    assert s["constrained_exact_match_rate"] == pytest.approx(0.0)
    assert s["constrained_fitness_match_rate"] == pytest.approx(0.5)
    assert s["constrained_beats_or_ties_fcfs_rate"] == pytest.approx(1.0)
    assert s["mean_gain_vs_fcfs_pct"] == pytest.approx(11.458333333333334)
    assert s["median_gain_vs_fcfs_pct"] == pytest.approx(11.458333333333334)
    assert s["mean_gap_vs_target_pct"] == pytest.approx(3.5714285714285716)
    assert s["median_gap_vs_target_pct"] == pytest.approx(3.5714285714285716)
    assert s["max_gap_vs_target_pct"] == pytest.approx(7.142857142857143)
    assert s["mean_gap_vs_optimal_pct"] == pytest.approx(3.5714285714285716)
    assert s["mean_gap_vs_ga_pct"] is None
    assert s["free_valid_rate"] == pytest.approx(0.5)
    assert s["free_invalid_rate"] == pytest.approx(0.5)
    assert s["free_valid_rate"] + s["free_invalid_rate"] == pytest.approx(1.0)
    assert s["free_exact_match_rate"] == pytest.approx(0.5)
    assert s["free_mean_gap_vs_target_pct"] == pytest.approx(0.0)
    assert set(s["inference_time_ms"]) == {"mean", "median", "p95", "max"}
    assert s["ga_runtime_ms"] is None
    assert s["speedup_vs_ga"] is None
    assert len(result.per_snapshot) == 2


def test_evaluate_offline_ga_benchmark_and_zero_inference_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC2: live GA benchmark populates stats; zero inference time yields speedup_vs_ga=None."""
    test_df = _worked_example_df()
    predictor = _MappingPredictor(
        model_id="ga-bench",
        constrained_by_first_id={"R1": "LRRU", "L1": "LLU"},
        free_by_first_id={"R1": "LRRU", "L1": "LLU"},
    )
    small_ga = GAConfig(pop_size=10, generations=5)

    # Live GA benchmark on a deterministic subset of 1 snapshot (with real timer).
    res_one = evaluate_offline(
        predictor, test_df, ga_benchmark_samples=1, ga_config=small_ga, seed=42
    )
    assert res_one.n_ga_benchmarked == 1
    assert res_one.summary["ga_runtime_ms"] is not None
    assert res_one.summary["mean_gap_vs_ga_pct"] is not None
    assert res_one.per_snapshot["ga_benchmarked"].sum() == 1

    # Zero Seq2Seq inference time -> no ZeroDivisionError, speedup_vs_ga is None.
    monkeypatch.setattr(seq2seq_eval.time, "perf_counter", lambda: 100.0)
    res_zero = evaluate_offline(
        predictor, test_df, ga_benchmark_samples=5, ga_config=small_ga, seed=0
    )
    assert res_zero.n_ga_benchmarked == 2
    assert res_zero.summary["inference_time_ms"]["mean"] == 0.0
    assert res_zero.summary["ga_runtime_ms"] is not None
    assert res_zero.summary["speedup_vs_ga"] is None


def test_evaluate_offline_invalid_constrained_and_no_optimal_column() -> None:
    """Edge case: invalid constrained code and missing optimal_fitness handled cleanly."""
    test_df = _worked_example_df().drop(columns=["optimal_fitness"])
    predictor = _MappingPredictor(
        model_id="buggy",
        constrained_by_first_id={"R1": "LLLL", "L1": "ULL"},  # R1 invalid, L1 valid
        free_by_first_id={"R1": "LLLL", "L1": "UUU"},  # both invalid
    )

    result = evaluate_offline(predictor, test_df, ga_benchmark_samples=0)
    s = result.summary
    assert result.n_optimal_available == 0
    assert s["constrained_valid_rate"] == pytest.approx(0.5)
    assert s["constrained_invalid_rate"] == pytest.approx(0.5)
    assert s["constrained_valid_rate"] + s["constrained_invalid_rate"] == pytest.approx(1.0)
    assert s["free_valid_rate"] == pytest.approx(0.0)
    assert s["free_invalid_rate"] == pytest.approx(1.0)
    assert s["free_mean_gap_vs_target_pct"] is None
    assert s["mean_gap_vs_optimal_pct"] is None


@pytest.mark.parametrize(
    ("df_factory", "kwargs", "match"),
    [
        (lambda: pd.DataFrame(), {}, "test_df"),
        (lambda: _worked_example_df().drop(columns=["vehicles"]), {}, "test_df"),
        (lambda: _worked_example_df().drop(columns=["objective"]), {}, "test_df"),
        (_worked_example_df, {"target_col": "missing_col"}, "target_col"),
        (_worked_example_df, {"target_col": ""}, "target_col"),
        (_worked_example_df, {"ga_benchmark_samples": -1}, "ga_benchmark_samples"),
        (_worked_example_df, {"ga_benchmark_samples": True}, "ga_benchmark_samples"),
        (_worked_example_df, {"ga_benchmark_samples": 1.5}, "ga_benchmark_samples"),
        (_worked_example_df, {"seed": True}, "seed"),
        (_worked_example_df, {"seed": "0"}, "seed"),
    ],
)
def test_evaluate_offline_rejects_invalid_inputs(
    df_factory: Any, kwargs: dict[str, Any], match: str
) -> None:
    """AC2: invalid arguments raise ValueError naming the offending parameter."""
    predictor = _MappingPredictor("dummy", {}, {})
    with pytest.raises(ValueError, match=match):
        evaluate_offline(predictor, df_factory(), **kwargs)


def test_save_eval_report_writes_offline_artifacts_and_validates_inputs(tmp_path: Path) -> None:
    """AC3: writes JSON, CSV and Markdown reports cleanly; rejects both offline/sumo None."""
    with pytest.raises(ValueError):
        save_eval_report(tmp_path / "empty")

    test_df = _worked_example_df()
    predictor = _MappingPredictor(
        model_id="report-v1",
        constrained_by_first_id={"R1": "RLRU", "L1": "ULL"},
        free_by_first_id={"R1": "LLRU", "L1": "LLU"},
    )
    offline = evaluate_offline(predictor, test_df, ga_benchmark_samples=0)

    out_dir = tmp_path / "results" / "seq2seq" / "exp1"
    paths = save_eval_report(
        out_dir,
        offline=offline,
        pipeline_meta={"exp_name": "exp1", "two_way": True},
    )

    assert set(paths) == {"offline_summary", "offline_per_snapshot", "report", "summary"}
    for path in paths.values():
        assert path.is_file()

    saved_offline = json.loads(paths["offline_summary"].read_text(encoding="utf-8"))
    assert saved_offline == offline.summary

    saved_csv = pd.read_csv(paths["offline_per_snapshot"])
    assert len(saved_csv) == 2
    assert list(saved_csv["id"]) == ["worked-1", "worked-2"]

    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert report["pipeline_meta"] == {"exp_name": "exp1", "two_way": True}
    assert report["offline"] == offline.summary
    assert report["sumo"] is None
    assert datetime.fromisoformat(report["created_at"]).tzinfo is not None

    md = paths["summary"].read_text(encoding="utf-8")
    assert "report-v1" in md
    assert "Constrained vs Free Decoding" in md
    assert "Inference Latency & Speedup vs GA" in md

    # Overwriting existing files succeeds cleanly.
    save_eval_report(out_dir, offline=offline)
    assert paths["report"].is_file()
