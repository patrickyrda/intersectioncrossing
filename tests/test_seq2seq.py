"""Tests for aim.seq2seq (specs/seq2seq.md, sections 3, 4, 5 and 9)."""

import dataclasses
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch.nn.functional import cross_entropy
from torch.nn.utils.rnn import pad_sequence

from aim.encoding import decode
from aim.fcfs import fcfs
from aim.generator import generate_batch
from aim.model import LANES, Vehicle
from aim.seq2seq import (
    Seq2SeqConfig,
    Seq2SeqModel,
    Seq2SeqPredictor,
    TrainConfig,
    TrainResult,
    decode_greedy,
    load_seq2seq_predictor,
    save_seq2seq_model,
    train_seq2seq,
)
from aim.seq2seq_data import (
    PAD_ID,
    FeatureScaler,
    apply_scaler,
    encode_code,
    encode_vehicles,
    extract_examples,
    remaining_count_features,
    split_dataset,
)

SCALER = FeatureScaler(mean=(5.0, 1.0, 2.0, 1.0, 1.0), std=(4.0, 1.0, 1.0, 1.0, 1.0))
"""A scaler for the tests that do not train."""

SNAPSHOTS = [
    generate_batch(n_cars, seed=n_cars, two_way=two_way)
    for two_way in (False, True)
    for n_cars in (1, 2, 5, 12)
]
"""Stage-1 (one-way) and Stage-2 (two-way) snapshots of several sizes."""


def random_model(use_remaining_counts: bool = True, num_layers: int = 1) -> Seq2SeqModel:
    """Return a small untrained model, always with the same weights."""
    torch.manual_seed(0)
    config = Seq2SeqConfig(
        hidden_size=16, num_layers=num_layers, use_remaining_counts=use_remaining_counts
    )
    return Seq2SeqModel(config).eval()


def make_batch(snapshots: list[list[Vehicle]]) -> tuple[torch.Tensor, ...]:
    """Return the padded features, lengths, FCFS targets and remaining counts of a batch."""
    features, targets, counts = [], [], []
    for vehicles in snapshots:
        ids = encode_code(fcfs(vehicles))
        features.append(torch.from_numpy(apply_scaler(encode_vehicles(vehicles)[1], SCALER)))
        targets.append(torch.from_numpy(ids))
        counts.append(torch.from_numpy(remaining_count_features(vehicles, ids)))
    return (
        pad_sequence(features, batch_first=True),
        torch.tensor([len(vehicles) for vehicles in snapshots]),
        pad_sequence(targets, batch_first=True, padding_value=PAD_ID),
        pad_sequence(counts, batch_first=True),
    )


def tiny_dataset() -> pd.DataFrame:
    """Return 24 two-way snapshots of 2 to 7 cars, labelled with their FCFS code."""
    batches = [generate_batch(2 + seed % 6, seed=seed, two_way=True) for seed in range(24)]
    return pd.DataFrame(
        {
            "seed": range(24),
            "switch_time": 1.0,
            "vehicles": [[dataclasses.asdict(v) for v in vehicles] for vehicles in batches],
            "best_code": [fcfs(vehicles) for vehicles in batches],
        }
    )


def validation_loss(result: TrainResult, df: pd.DataFrame) -> float:
    """Return the validation loss of the returned model, one snapshot at a time (no padding)."""
    config = result.train_config
    _, val, _ = split_dataset(
        df, val_ratio=config.val_ratio, test_ratio=config.test_ratio, seed=config.seed
    )
    total, n_tokens = 0.0, 0
    for vehicles, switch_time, code in extract_examples(val):
        features = apply_scaler(encode_vehicles(vehicles, switch_time)[1], result.scaler)
        ids = encode_code(code)
        target = torch.from_numpy(ids)
        logits = result.model(
            torch.from_numpy(features)[None],
            torch.tensor([len(ids)]),
            target[None],
            torch.from_numpy(remaining_count_features(vehicles, ids))[None],
        )
        total += cross_entropy(logits[0], target, reduction="sum").item()
        n_tokens += len(ids)
    return total / n_tokens


@pytest.mark.parametrize(
    ("config_class", "field", "value"),
    [
        (Seq2SeqConfig, "input_dim", 0),
        (Seq2SeqConfig, "hidden_size", 7),
        (Seq2SeqConfig, "embed_dim", 3),
        (Seq2SeqConfig, "num_layers", True),
        (Seq2SeqConfig, "dropout", 0.6),
        (Seq2SeqConfig, "dropout", math.nan),
        (Seq2SeqConfig, "use_remaining_counts", 1),
        (TrainConfig, "epochs", 0),
        (TrainConfig, "batch_size", 1.5),
        (TrainConfig, "lr", 0.0),
        (TrainConfig, "lr", math.inf),
        (TrainConfig, "weight_decay", -1.0),
        (TrainConfig, "grad_clip", math.nan),
        (TrainConfig, "patience", 0),
        (TrainConfig, "teacher_forcing_ratio", 1.1),
        (TrainConfig, "val_ratio", 0.0),
        (TrainConfig, "test_ratio", 1.0),
        (TrainConfig, "test_ratio", 0.9),
        (TrainConfig, "group_col", ""),
        (TrainConfig, "target_col", ""),
        (TrainConfig, "seed", True),
        (TrainConfig, "device", ""),
    ],
)
def test_configs_name_the_invalid_field(config_class: type, field: str, value: object) -> None:
    """AC2: an invalid field (or val_ratio + test_ratio >= 1) raises ValueError naming it."""
    with pytest.raises(ValueError, match=field):
        config_class(**{field: value})


@pytest.mark.parametrize("teacher_forcing_ratio", [1.0, 0.5])
@pytest.mark.parametrize("use_remaining_counts", [True, False])
def test_forward_gives_finite_logits(
    use_remaining_counts: bool, teacher_forcing_ratio: float
) -> None:
    """AC2: [B, T, 4] finite logits, with and without counts and full teacher forcing."""
    features, lengths, targets, counts = make_batch(SNAPSHOTS)
    model = random_model(use_remaining_counts, num_layers=2)

    logits = model(
        features,
        lengths,
        targets,
        counts if use_remaining_counts else None,
        teacher_forcing_ratio=teacher_forcing_ratio,
    )

    assert logits.shape == (len(SNAPSHOTS), 12, 4)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("use_remaining_counts", [True, False])
def test_decode_greedy_always_gives_a_valid_code(use_remaining_counts: bool) -> None:
    """AC3: valid and deterministic even with random weights; free mode gives N labels."""
    model = random_model(use_remaining_counts)
    predictor = Seq2SeqPredictor(model, SCALER, model_id="random")

    for vehicles in SNAPSHOTS:
        code = decode_greedy(model, vehicles, SCALER, 1.0)
        assert len(decode(code, vehicles)) == len(vehicles)  # decode refuses an invalid code
        assert predictor(vehicles, 1.0) == code

        free_code = predictor.predict_with_mode(vehicles, 1.0, constrained=False)
        assert len(free_code) == len(vehicles)
        assert set(free_code) <= set(LANES)

    assert decode_greedy(model, [], SCALER) == ""


def test_forward_without_teacher_forcing_matches_decode_greedy() -> None:
    """Edge case: training and use agree, also for the short codes of a padded batch."""
    features, lengths, targets, counts = make_batch(SNAPSHOTS)
    model = random_model()
    with torch.no_grad():
        for weights in model.parameters():
            weights.mul_(4)  # untrained weights are small: every step would give the same lane

    predicted = model(features, lengths, targets, counts, teacher_forcing_ratio=0.0).argmax(-1)

    for vehicles, ids in zip(SNAPSHOTS, predicted, strict=True):
        free_code = decode_greedy(model, vehicles, SCALER, constrained=False)
        assert ids[: len(vehicles)].tolist() == encode_code(free_code).tolist()


def test_remaining_counts_follow_the_tokens_given(monkeypatch: pytest.MonkeyPatch) -> None:
    """Edge case: with teacher forcing < 1, a predicted token removes a car of its own lane."""
    features, lengths, targets, counts = make_batch(SNAPSHOTS)
    model = random_model()
    decode_step, tokens, given_counts = model.decode_step, [], []

    def spy(prev_ids: torch.Tensor, rem_counts: torch.Tensor, *state: object) -> object:
        """Record what the decoder receives at each step."""
        tokens.append(prev_ids.tolist())
        given_counts.append(rem_counts)
        return decode_step(prev_ids, rem_counts, *state)

    monkeypatch.setattr(model, "decode_step", spy)
    model(features, lengths, targets, counts, teacher_forcing_ratio=0.5)

    for row, vehicles in enumerate(SNAPSHOTS):
        given = [step[row] for step in tokens]
        assert len(vehicles) < 5 or given[1:] != targets[row, :-1].tolist()  # some predictions
        for t in range(len(vehicles)):
            left = [
                max(0, sum(v.lane == lane for v in vehicles) - given[: t + 1].count(lane_id))
                for lane_id, lane in enumerate(LANES)
            ]
            expected = torch.tensor(left) / len(vehicles)
            assert torch.equal(given_counts[t][row], expected)


def test_train_save_and_load(tmp_path: Path) -> None:
    """AC4: best weights restored, same seed same weights, identical reloaded predictions."""
    df = tiny_dataset()
    before = df.to_json()
    model_config = Seq2SeqConfig(hidden_size=16)
    train_config = TrainConfig(epochs=8, batch_size=8, lr=0.1, patience=2)  # lr too high

    result = train_seq2seq(df, model_config, train_config)

    best = result.history[result.best_epoch - 1]
    assert result.best_epoch < len(result.history) < 8  # stopped early, after the best epoch
    assert result.best_val_loss == min(row["val_loss"] for row in result.history)
    assert result.val_token_accuracy == best["val_token_accuracy"]
    assert result.val_exact_match == best["val_exact_match"]
    assert validation_loss(result, df) == pytest.approx(result.best_val_loss, abs=1e-5)
    assert result.split_sizes == {"train": 16, "val": 4, "test": 4}
    assert (result.config, result.train_config) == (model_config, train_config)
    assert df.to_json() == before

    again = train_seq2seq(df, model_config, train_config).model.state_dict()
    assert all(torch.equal(w, again[name]) for name, w in result.model.state_dict().items())

    model_dir = tmp_path / "models" / "v1"
    paths = save_seq2seq_model(model_dir, result, metadata={"two_way": True})
    assert {path.name for path in paths.values()} == {"weights.pt", "config.json", "metrics.json"}
    saved_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    assert saved_config["arch"] == "gru_attn"
    assert saved_config["metadata"] == {"two_way": True}
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["train_config"] == dataclasses.asdict(train_config)
    assert metrics["history"] == result.history

    trained = Seq2SeqPredictor(result.model, result.scaler, model_id="v1")
    for path in (model_dir, model_dir / "weights.pt"):
        loaded = load_seq2seq_predictor(path)
        assert loaded.model_id == "v1"
        weights = loaded.model.state_dict()
        assert all(torch.equal(w, weights[name]) for name, w in result.model.state_dict().items())
        assert [loaded(v, 1.0) for v in SNAPSHOTS] == [trained(v, 1.0) for v in SNAPSHOTS]


def test_load_refuses_a_bad_checkpoint(tmp_path: Path) -> None:
    """AC4: FileNotFoundError for each missing file, ValueError for another schema version."""
    config_path, weights_path = tmp_path / "config.json", tmp_path / "weights.pt"
    config_path.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="weights.pt"):
        load_seq2seq_predictor(tmp_path)
    weights_path.touch()
    with pytest.raises(ValueError, match="schema_version"):
        load_seq2seq_predictor(tmp_path)
    config_path.unlink()
    with pytest.raises(FileNotFoundError, match="config.json"):
        load_seq2seq_predictor(weights_path)
