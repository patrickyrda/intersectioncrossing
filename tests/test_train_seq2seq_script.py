"""Tests for ``scripts/train_seq2seq.py`` (specs/seq2seq.md, sections 6, 9 and 10)."""

import dataclasses
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from aim.dataset import save_dataset
from aim.encoding import decode
from aim.fcfs import fcfs
from aim.generator import generate_batch
from aim.seq2seq import Seq2SeqConfig, TrainConfig, load_seq2seq_predictor

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "train_seq2seq.py"


def _load_script() -> ModuleType:
    """Import ``scripts/train_seq2seq.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("train_seq2seq", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_tiny_dataset(*, two_way: bool = True, switch_time: float = 1.0) -> pd.DataFrame:
    """Return 24 labelled snapshots (2 to 7 cars) suitable for fast CPU training."""
    batches = [generate_batch(2 + seed % 6, seed=seed, two_way=two_way) for seed in range(24)]
    return pd.DataFrame(
        {
            "seed": list(range(24)),
            "two_way": [two_way] * 24,
            "objective": ["clearing_time"] * 24,
            "switch_time": [switch_time] * 24,
            "vehicles": [[dataclasses.asdict(v) for v in vehicles] for vehicles in batches],
            "best_code": [fcfs(vehicles) for vehicles in batches],
        }
    )


def test_gitignore_ignores_models_directory() -> None:
    """Section 10: ``models/`` must be listed in ``.gitignore``."""
    lines = (_REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "models/" in [line.strip() for line in lines]


def test_build_parser_defaults_and_required_arguments() -> None:
    """Section 6: parser enforces required flags and matches all spec defaults."""
    parser = _load_script().build_parser()

    for bad_argv in ([], ["--dataset", "data.jsonl"], ["--out", "models/v1"]):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(bad_argv)
        assert exc_info.value.code != 0

    args = parser.parse_args(["--dataset", "data/train.jsonl", "--out", "models/v1"])
    assert args.dataset == Path("data/train.jsonl")
    assert args.out == Path("models/v1")
    assert args.hidden_size == 64
    assert args.embed_dim == 16
    assert args.num_layers == 1
    assert args.dropout == pytest.approx(0.1)
    assert args.no_remaining_counts is False
    assert args.epochs == 40
    assert args.batch_size == 64
    assert args.lr == pytest.approx(1e-3)
    assert args.patience == 8
    assert args.teacher_forcing == pytest.approx(1.0)
    assert args.val_ratio == pytest.approx(0.15)
    assert args.test_ratio == pytest.approx(0.15)
    assert args.group_col == "seed"
    assert args.target_col == "best_code"
    assert args.seed == 0
    assert args.device == "cpu"


@pytest.mark.parametrize("none_token", ["none", "None"])
def test_build_parser_options_no_remaining_counts_and_group_col_none(none_token: str) -> None:
    """Section 6: ``--no-remaining-counts`` and ``--group-col none`` parse as specified."""
    parser = _load_script().build_parser()
    args = parser.parse_args(
        [
            "--dataset",
            "data.jsonl",
            "--out",
            "models/v2",
            "--no-remaining-counts",
            "--group-col",
            none_token,
        ]
    )
    assert args.no_remaining_counts is True
    assert args.group_col is None


def test_main_forwards_all_options_to_train_and_save(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI options reach ``Seq2SeqConfig``, ``TrainConfig`` and ``save_seq2seq_model``."""
    script = _load_script()
    captured: dict[str, Any] = {}
    fake_df = pd.DataFrame(
        {
            "two_way": [True, True],
            "objective": ["waiting_time", "waiting_time"],
            "switch_time": [0.8, 0.8],
        }
    )

    def fake_load_dataset(path: Path) -> pd.DataFrame:
        captured["dataset_arg"] = path
        return fake_df

    def fake_train(
        df: pd.DataFrame,
        *,
        model_config: Seq2SeqConfig,
        train_config: TrainConfig,
    ) -> SimpleNamespace:
        captured["df"] = df
        captured["model_config"] = model_config
        captured["train_config"] = train_config
        return SimpleNamespace(
            best_epoch=2,
            best_val_loss=0.4567,
            val_token_accuracy=0.8125,
            val_exact_match=0.5,
            train_time_s=1.25,
            history=[{"epoch": 1}, {"epoch": 2}, {"epoch": 3}],
        )

    def fake_save(
        model_dir: Path, result: Any, *, metadata: dict[str, Any] | None = None
    ) -> dict[str, Path]:
        captured["out_dir"] = model_dir
        captured["result"] = result
        captured["metadata"] = metadata
        return {}

    monkeypatch.setattr(script, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(script, "train_seq2seq", fake_train)
    monkeypatch.setattr(script, "save_seq2seq_model", fake_save)

    argv = [
        "--dataset",
        "data/custom.jsonl",
        "--out",
        "models/custom_v1",
        "--hidden-size",
        "32",
        "--embed-dim",
        "8",
        "--num-layers",
        "2",
        "--dropout",
        "0.25",
        "--no-remaining-counts",
        "--epochs",
        "12",
        "--batch-size",
        "16",
        "--lr",
        "0.005",
        "--patience",
        "4",
        "--teacher-forcing",
        "0.75",
        "--val-ratio",
        "0.2",
        "--test-ratio",
        "0.1",
        "--group-col",
        "none",
        "--target-col",
        "optimal_code",
        "--seed",
        "7",
        "--device",
        "cpu",
    ]
    assert script.main(argv) == 0

    assert captured["dataset_arg"] == Path("data/custom.jsonl")
    assert captured["out_dir"] == Path("models/custom_v1")
    assert captured["model_config"] == Seq2SeqConfig(
        hidden_size=32,
        embed_dim=8,
        num_layers=2,
        dropout=0.25,
        use_remaining_counts=False,
    )
    assert captured["train_config"] == TrainConfig(
        epochs=12,
        batch_size=16,
        lr=0.005,
        patience=4,
        teacher_forcing_ratio=0.75,
        val_ratio=0.2,
        test_ratio=0.1,
        group_col=None,
        target_col="optimal_code",
        seed=7,
        device="cpu",
    )
    assert captured["metadata"] == {
        "dataset_path": "data/custom.jsonl",
        "two_way": True,
        "objective": "waiting_time",
        "switch_time": 0.8,
    }
    output = capsys.readouterr().out
    for label in (
        "best_epoch",
        "best_val_loss",
        "val_token_accuracy",
        "val_exact_match",
        "train_time_s",
        "models/custom_v1",
    ):
        assert label in output


def test_main_end_to_end_trains_saves_and_reloads_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end: tiny JSONL -> train -> checkpoint files, metadata, summary, reload."""
    dataset_path = tmp_path / "tiny_two_way.jsonl"
    out_dir = tmp_path / "models" / "tiny_gru16_v1"
    save_dataset(_make_tiny_dataset(two_way=True, switch_time=1.25), dataset_path)

    script = _load_script()
    exit_code = script.main(
        [
            "--dataset",
            str(dataset_path),
            "--out",
            str(out_dir),
            "--hidden-size",
            "16",
            "--embed-dim",
            "8",
            "--epochs",
            "3",
            "--batch-size",
            "8",
            "--seed",
            "3",
        ]
    )
    assert exit_code == 0

    weights_path = out_dir / "weights.pt"
    config_path = out_dir / "config.json"
    metrics_path = out_dir / "metrics.json"
    assert weights_path.is_file()
    assert config_path.is_file()
    assert metrics_path.is_file()

    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["schema_version"] == 1
    assert config["model_config"]["hidden_size"] == 16
    assert config["model_config"]["embed_dim"] == 8
    assert config["model_config"]["use_remaining_counts"] is True
    assert config["metadata"] == {
        "dataset_path": dataset_path.as_posix(),
        "two_way": True,
        "objective": "clearing_time",
        "switch_time": 1.25,
    }

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert 1 <= metrics["best_epoch"] <= 3
    assert metrics["split_sizes"] == {"train": 16, "val": 4, "test": 4}
    assert metrics["train_config"]["seed"] == 3

    summary = capsys.readouterr().out
    assert "best_epoch" in summary
    assert "best_val_loss" in summary
    assert "val_token_accuracy" in summary
    assert "val_exact_match" in summary
    assert "train_time_s" in summary
    assert out_dir.as_posix() in summary

    sample_vehicles = generate_batch(5, seed=99, two_way=True)
    predictor_from_dir = load_seq2seq_predictor(out_dir)
    predictor_from_weights = load_seq2seq_predictor(weights_path)
    assert predictor_from_dir.model_id == "tiny_gru16_v1"
    assert predictor_from_weights.model_id == "tiny_gru16_v1"

    code = predictor_from_dir(sample_vehicles, 1.25)
    assert len(decode(code, sample_vehicles)) == len(sample_vehicles)
    assert predictor_from_weights(sample_vehicles, 1.25) == code


def test_main_handles_missing_metadata_columns_and_row_split(tmp_path: Path) -> None:
    """Edge case: dataset without ``two_way``/``objective`` columns + ``--group-col none``."""
    df = _make_tiny_dataset(two_way=False, switch_time=1.0).drop(columns=["two_way", "objective"])
    dataset_path = tmp_path / "minimal.jsonl"
    out_dir = tmp_path / "models" / "minimal_v1"
    save_dataset(df, dataset_path)

    script = _load_script()
    exit_code = script.main(
        [
            "--dataset",
            str(dataset_path),
            "--out",
            str(out_dir),
            "--hidden-size",
            "8",
            "--embed-dim",
            "4",
            "--no-remaining-counts",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--group-col",
            "none",
        ]
    )
    assert exit_code == 0

    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert config["model_config"]["use_remaining_counts"] is False
    assert config["metadata"] == {
        "dataset_path": dataset_path.as_posix(),
        "two_way": None,
        "objective": None,
        "switch_time": 1.0,
    }
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_config"]["group_col"] is None

    predictor = load_seq2seq_predictor(out_dir)
    sample_vehicles = generate_batch(4, seed=42, two_way=False)
    code = predictor(sample_vehicles, 1.0)
    assert len(decode(code, sample_vehicles)) == len(sample_vehicles)
