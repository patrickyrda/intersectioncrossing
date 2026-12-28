"""PyTorch Seq2Seq model: architecture, decoding, training and checkpoints (specs/seq2seq.md).

The encoder reads the cars of a snapshot in FCFS order; the decoder then writes
the passing order one lane label at a time. Import this module only where a model
is needed: the controller and the optimizers never import ``torch``.
"""

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn.functional import one_hot
from torch.nn.utils import clip_grad_norm_
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from aim.fitness import SWITCH_TIME
from aim.model import Vehicle
from aim.seq2seq_data import (
    BOS_ID,
    ID_TO_LANE,
    INPUT_DIM,
    NUM_LANE_CLASSES,
    PAD_ID,
    VOCAB_SIZE,
    FeatureScaler,
    apply_scaler,
    decode_ids,
    encode_code,
    encode_vehicles,
    extract_examples,
    fit_scaler,
    remaining_count_features,
    split_dataset,
)

SCHEMA_VERSION: int = 1
"""Version of the checkpoint format, written in ``config.json``."""

_IMPROVEMENT_TOL: float = 1e-6
"""The validation loss must drop by more than this to count as an improvement."""

_Memory = tuple[Tensor, Tensor, Tensor]
"""What the decoder reads from the encoder: outputs, attention keys and padding mask."""


def _check_int(name: str, value: object, minimum: int) -> None:
    """Raise ``ValueError`` naming the field unless ``value`` is an int ``>= minimum``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class Seq2SeqConfig:
    """Size and options of a ``Seq2SeqModel``; an invalid field raises ``ValueError``.

    Attributes:
        input_dim: Number of features per vehicle.
        hidden_size: Size of the GRU states (encoder: per direction).
        embed_dim: Size of the vector that represents the previous token.
        num_layers: Number of stacked GRU layers in the encoder and in the decoder.
        dropout: Share of values set to zero during training, in ``[0, 0.5]``.
        use_remaining_counts: Also give the decoder the share of cars left in each lane.
    """

    input_dim: int = INPUT_DIM
    hidden_size: int = 64
    embed_dim: int = 16
    num_layers: int = 1
    dropout: float = 0.1
    use_remaining_counts: bool = True

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        _check_int("input_dim", self.input_dim, 1)
        _check_int("hidden_size", self.hidden_size, 8)
        _check_int("embed_dim", self.embed_dim, 4)
        _check_int("num_layers", self.num_layers, 1)
        if not 0.0 <= self.dropout <= 0.5:  # also refuses nan
            raise ValueError(f"dropout must be in [0, 0.5], got {self.dropout!r}")
        if not isinstance(self.use_remaining_counts, bool):
            raise ValueError(
                f"use_remaining_counts must be a bool, got {self.use_remaining_counts!r}"
            )


class Seq2SeqModel(nn.Module):
    """Bidirectional GRU encoder and GRU decoder with attention over the cars.

    In the shapes below, ``B`` is the batch size, ``N`` the number of cars, ``T``
    the number of decoder steps and ``H`` the hidden size.
    """

    def __init__(self, config: Seq2SeqConfig) -> None:
        """Create the layers with random weights (drawn from the global torch seed)."""
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        # PyTorch only applies the GRU dropout between stacked layers.
        gru_options = {
            "num_layers": config.num_layers,
            "batch_first": True,
            "dropout": config.dropout if config.num_layers > 1 else 0.0,
        }
        self.input_proj = nn.Sequential(
            nn.Linear(config.input_dim, hidden), nn.ReLU(), nn.Dropout(config.dropout)
        )
        self.encoder = nn.GRU(hidden, hidden, bidirectional=True, **gru_options)
        self.init_proj = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh())
        self.attn_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.embedding = nn.Embedding(VOCAB_SIZE, config.embed_dim, padding_idx=PAD_ID)
        counts_dim = NUM_LANE_CLASSES if config.use_remaining_counts else 0
        self.decoder = nn.GRU(config.embed_dim + counts_dim, hidden, **gru_options)
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.Tanh(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, NUM_LANE_CLASSES),
        )

    def encode(self, src_features: Tensor, src_lengths: Tensor) -> tuple[_Memory, Tensor]:
        """Read all the cars once.

        Args:
            src_features: Scaled features ``[B, N, input_dim]``, padded with zeros.
            src_lengths: Real number of cars of each snapshot ``[B]``, ``>= 1``.

        Returns:
            What the decoder reads at each step, and its first hidden state
            ``[num_layers, B, H]``.
        """
        # Packing makes the GRU skip the padding: a snapshot gives the same result
        # alone or in a batch with longer ones.
        packed = pack_padded_sequence(
            self.input_proj(src_features),
            src_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, last = self.encoder(packed)
        enc_out, _ = pad_packed_sequence(packed_out, batch_first=True)  # [B, N, 2H]
        positions = torch.arange(enc_out.size(1), device=enc_out.device)
        padding = positions >= src_lengths.to(enc_out.device).unsqueeze(1)  # [B, N]
        # ``last`` holds forward, backward, forward, backward, ... one pair per layer.
        hidden = self.init_proj(torch.cat([last[0::2], last[1::2]], dim=-1))
        return (enc_out, self.attn_proj(enc_out), padding), hidden

    def decode_step(
        self, prev_ids: Tensor, rem_counts: Tensor | None, memory: _Memory, hidden: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Score the 4 lanes for the next position of the passing order.

        Training (``forward``) and use (``decode_greedy``) both call this function,
        so the model is used exactly as it was trained.

        Args:
            prev_ids: Previous token of each snapshot ``[B]`` (``BOS_ID`` at step 0).
            rem_counts: Share of cars left in each lane ``[B, 4]``; ignored without
                ``use_remaining_counts``.
            memory: First result of ``encode``.
            hidden: Decoder state ``[num_layers, B, H]`` after the previous step.

        Returns:
            The scores (logits) ``[B, 4]`` and the new decoder state.
        """
        enc_out, keys, padding = memory
        step_input = self.embedding(prev_ids)
        if self.config.use_remaining_counts:
            step_input = torch.cat([step_input, rem_counts], dim=-1)
        _, hidden = self.decoder(step_input.unsqueeze(1), hidden)
        state = hidden[-1]  # top layer, [B, H]

        # Attention: compare the state with each car, then average the cars with these
        # weights. A padded position gets the score -inf, so its weight is 0.
        scores = torch.bmm(keys, state.unsqueeze(-1)).squeeze(-1)
        scores = scores / math.sqrt(self.config.hidden_size)
        weights = torch.softmax(scores.masked_fill(padding, -math.inf), dim=-1)  # [B, N]
        context = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # [B, 2H]
        return self.head(torch.cat([state, context], dim=-1)), hidden

    def forward(
        self,
        src_features: Tensor,
        src_lengths: Tensor,
        tgt_ids: Tensor,
        rem_counts: Tensor | None = None,
        teacher_forcing_ratio: float = 1.0,
        rng: random.Random | None = None,
    ) -> Tensor:
        """Score every step of a batch of passing orders (used for training).

        Teacher forcing gives the decoder the right previous token instead of its own
        prediction. The choice is drawn once per step, for the whole batch.

        Args:
            src_features: Scaled features ``[B, N, input_dim]``, padded with zeros.
            src_lengths: Real number of cars of each snapshot ``[B]``, ``>= 1``.
            tgt_ids: Target token ids ``[B, T]``, padded with ``PAD_ID``.
            rem_counts: ``remaining_count_features`` of the targets ``[B, T, 4]``,
                padded with zeros; required with ``use_remaining_counts``.
            teacher_forcing_ratio: Probability of giving the right previous token.
            rng: Random generator for that choice; ``None`` uses ``random.Random(0)``.

        Returns:
            The logits ``[B, T, 4]``.

        Raises:
            ValueError: If ``rem_counts`` is required but missing.
        """
        if not self.config.use_remaining_counts:
            rem_counts = None
        elif rem_counts is None:
            raise ValueError("rem_counts is required when use_remaining_counts is True")
        rng = random.Random(0) if rng is None else rng

        memory, hidden = self.encode(src_features, src_lengths)
        prev_ids = torch.full_like(tgt_ids[:, 0], BOS_ID)
        n_cars = src_lengths.to(tgt_ids.device).unsqueeze(1)
        cars_left = None if rem_counts is None else (rem_counts[:, 0] * n_cars).round()
        logits: list[Tensor] = []
        for t in range(tgt_ids.size(1)):
            if t > 0:
                use_target = rng.random() < teacher_forcing_ratio
                prev_ids = tgt_ids[:, t - 1] if use_target else logits[-1].argmax(dim=-1)
            step_counts = None
            if rem_counts is not None and teacher_forcing_ratio == 1.0:
                step_counts = rem_counts[:, t]
            elif cars_left is not None:
                # The prepared counts follow the target. Here a predicted token may have
                # been given instead, so remove the car of the token really given
                # (BOS_ID and PAD_ID are not lanes: they remove nothing).
                given = one_hot(prev_ids, VOCAB_SIZE)[:, :NUM_LANE_CLASSES]
                cars_left = (cars_left - given).clamp(min=0)
                step_counts = cars_left / n_cars
            step_logits, hidden = self.decode_step(prev_ids, step_counts, memory, hidden)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)


def decode_greedy(
    model: Seq2SeqModel,
    vehicles: list[Vehicle],
    scaler: FeatureScaler,
    switch_time: float = SWITCH_TIME,
    *,
    constrained: bool = True,
    device: str = "cpu",
) -> str:
    """Predict a passing order, taking the lane with the best score at each step.

    Args:
        model: Model, already on ``device``; left in evaluation mode (no dropout).
        vehicles: Vehicles of the snapshot; not modified.
        scaler: Scaler fitted on the training split of ``model``.
        switch_time: Switching time (s) between conflicting cars; finite and ``>= 0``.
        constrained: ``True`` never picks a lane without cars left, so the code is
            always valid. ``False`` shows what the model does alone: the code has the
            right length but may be invalid.
        device: PyTorch device of ``model``.

    Returns:
        A lane-label code with one label per vehicle; ``""`` without vehicles.
    """
    if not vehicles:
        return ""
    ordered, raw = encode_vehicles(vehicles, switch_time)
    features = torch.from_numpy(apply_scaler(raw, scaler)).unsqueeze(0).to(device)
    n_cars = len(ordered)
    remaining = [sum(v.lane == lane for v in ordered) for lane in ID_TO_LANE]
    prev_id = BOS_ID
    out_ids: list[int] = []
    model.eval()
    with torch.no_grad():
        memory, hidden = model.encode(features, torch.tensor([n_cars]))
        for _ in range(n_cars):
            prev_ids = torch.tensor([prev_id], device=device)
            rem_counts = torch.tensor([[count / n_cars for count in remaining]], device=device)
            logits, hidden = model.decode_step(prev_ids, rem_counts, memory, hidden)
            if constrained:
                exhausted = torch.tensor([count == 0 for count in remaining], device=device)
                logits = logits.masked_fill(exhausted, -math.inf)
            prev_id = int(torch.argmax(logits).item())
            out_ids.append(prev_id)
            remaining[prev_id] = max(0, remaining[prev_id] - 1)
    return decode_ids(out_ids)


@dataclass(frozen=True)
class Seq2SeqPredictor:
    """A trained model that the controller calls like a function.

    Attributes:
        model: Model, already on ``device``.
        scaler: Scaler fitted on the training split of ``model``.
        model_id: Name of the checkpoint, used in run ids and logs.
        constrained: Default decoding mode, see ``decode_greedy``.
        device: PyTorch device of ``model``.
    """

    model: Seq2SeqModel
    scaler: FeatureScaler
    model_id: str
    constrained: bool = True
    device: str = "cpu"

    def __call__(self, vehicles: list[Vehicle], switch_time: float) -> str:
        """Return the predicted passing order, in the default decoding mode."""
        return self.predict_with_mode(vehicles, switch_time, constrained=self.constrained)

    def predict_with_mode(
        self, vehicles: list[Vehicle], switch_time: float, *, constrained: bool
    ) -> str:
        """Return the predicted passing order, in the given decoding mode."""
        return decode_greedy(
            self.model,
            vehicles,
            self.scaler,
            switch_time,
            constrained=constrained,
            device=self.device,
        )


@dataclass(frozen=True)
class TrainConfig:
    """Settings of a training run; an invalid field raises ``ValueError``.

    Attributes:
        epochs: Maximum number of passes over the training split.
        batch_size: Number of snapshots per optimizer step.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Largest gradient norm; ``0`` disables clipping.
        patience: Stop after this many epochs without improvement; ``None`` never stops.
        teacher_forcing_ratio: Probability of giving the right previous token.
        val_ratio: Share of the groups used for validation.
        test_ratio: Share of the groups kept for the final test.
        group_col: Column whose groups are never split; ``None`` splits by row.
        target_col: Column of the code to learn.
        seed: Controls the split, the first weights, the shuffling and teacher forcing.
        device: PyTorch device, ``"cpu"`` or ``"cuda"``.
    """

    epochs: int = 40
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int | None = 8
    teacher_forcing_ratio: float = 1.0
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    group_col: str | None = "seed"
    target_col: str = "best_code"
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        _check_int("epochs", self.epochs, 1)
        _check_int("batch_size", self.batch_size, 1)
        if self.patience is not None:
            _check_int("patience", self.patience, 1)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an int, got {self.seed!r}")
        # These comparisons also refuse nan.
        if not 0.0 < self.lr < math.inf:
            raise ValueError(f"lr must be finite and > 0, got {self.lr!r}")
        for name in ("weight_decay", "grad_clip"):
            if not 0.0 <= getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and >= 0, got {getattr(self, name)!r}")
        if not 0.0 <= self.teacher_forcing_ratio <= 1.0:
            raise ValueError(
                f"teacher_forcing_ratio must be in [0, 1], got {self.teacher_forcing_ratio!r}"
            )
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError(f"val_ratio must be in (0, 1), got {self.val_ratio!r}")
        if not 0.0 <= self.test_ratio < 1.0:
            raise ValueError(f"test_ratio must be in [0, 1), got {self.test_ratio!r}")
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError(
                f"val_ratio + test_ratio must be < 1, got {self.val_ratio} + {self.test_ratio}"
            )
        for name in ("group_col", "target_col", "device"):
            value = getattr(self, name)
            if name == "group_col" and value is None:
                continue
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty str, got {value!r}")


@dataclass(frozen=True)
class TrainResult:
    """Outcome of a training run.

    Attributes:
        model: Model with the weights of the best epoch.
        config: Configuration of ``model``.
        scaler: Scaler fitted on the training split.
        best_epoch: Epoch with the lowest validation loss, counted from 1.
        best_val_loss: Validation loss at ``best_epoch``.
        val_token_accuracy: Share of right labels on validation at ``best_epoch``, when
            the right previous labels are given.
        val_exact_match: Share of validation snapshots whose whole predicted code is the
            target at ``best_epoch``.
        history: One dict per epoch: ``epoch``, ``train_loss``, ``val_loss``,
            ``val_token_accuracy`` and ``val_exact_match``.
        split_sizes: Number of rows in ``train``, ``val`` and ``test``.
        train_time_s: Duration of the run (s).
        train_config: Settings really used, needed to rebuild the same split later.
    """

    model: Seq2SeqModel
    config: Seq2SeqConfig
    scaler: FeatureScaler
    best_epoch: int
    best_val_loss: float
    val_token_accuracy: float
    val_exact_match: float
    history: list[dict[str, float | int]]
    split_sizes: dict[str, int]
    train_time_s: float
    train_config: TrainConfig


def _to_tensors(
    vehicles: list[Vehicle], switch_time: float, code: str, scaler: FeatureScaler
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the scaled features, target ids and remaining counts of one example."""
    _, raw = encode_vehicles(vehicles, switch_time)
    ids = encode_code(code)
    return (
        torch.from_numpy(apply_scaler(raw, scaler)),
        torch.from_numpy(ids),
        torch.from_numpy(remaining_count_features(vehicles, ids)),
    )


def _run_epoch(
    model: Seq2SeqModel,
    examples: list[tuple[Tensor, Tensor, Tensor]],
    config: TrainConfig,
    rng: random.Random,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run ``model`` once over ``examples`` and return its loss and accuracy per token.

    The weights change only if an ``optimizer`` is given (training). Without it
    (validation), dropout is off and teacher forcing is always on.
    """
    training = optimizer is not None
    model.train(training)
    ratio = config.teacher_forcing_ratio if training else 1.0
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    total_loss, n_correct, n_tokens = 0.0, 0, 0
    for start in range(0, len(examples), config.batch_size):
        batch = examples[start : start + config.batch_size]
        features, targets, counts = zip(*batch, strict=True)
        lengths = torch.tensor([len(ids) for ids in targets])
        src = pad_sequence(features, batch_first=True).to(config.device)
        tgt = pad_sequence(targets, batch_first=True, padding_value=PAD_ID).to(config.device)
        rem = pad_sequence(counts, batch_first=True).to(config.device)

        with torch.set_grad_enabled(training):
            logits = model(src, lengths, tgt, rem, ratio, rng)
            loss = loss_fn(logits.flatten(0, 1), tgt.flatten())
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            if config.grad_clip > 0:
                clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

        # The loss is a mean over the labels of the batch, and batches differ in size:
        # weight it by the number of labels to get the mean over the whole split.
        n_batch = int(lengths.sum())
        total_loss += loss.item() * n_batch
        n_correct += int((logits.argmax(dim=-1) == tgt).sum())  # never true on PAD_ID
        n_tokens += n_batch
    return total_loss / n_tokens, n_correct / n_tokens


def train_seq2seq(
    df: pd.DataFrame,
    model_config: Seq2SeqConfig | None = None,
    train_config: TrainConfig | None = None,
) -> TrainResult:
    """Train a model on a labelled dataset and keep the weights of its best epoch.

    The best epoch is the one with the lowest validation loss. The test split is
    not used here. The same seed gives the same weights on CPU.

    Args:
        df: Dataset from ``aim.snapshot_dataset`` or ``aim.dataset``; not modified.
        model_config: Model size and options; ``None`` uses ``Seq2SeqConfig()``.
        train_config: Training settings; ``None`` uses ``TrainConfig()``.

    Returns:
        The trained model, its scaler and its training metrics.

    Raises:
        ValueError: If ``df`` cannot be split or has an invalid target.
        RuntimeError: If the validation loss is never a finite number.
    """
    start_time = time.perf_counter()
    model_config = Seq2SeqConfig() if model_config is None else model_config
    config = TrainConfig() if train_config is None else train_config
    rng = random.Random(config.seed)
    np.random.seed(config.seed % 2**32)  # NumPy refuses seeds outside this range
    torch.manual_seed(config.seed)

    train_df, val_df, test_df = split_dataset(
        df,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        group_col=config.group_col,
        seed=config.seed,
    )
    # A snapshot without cars has nothing to learn, and the GRU refuses it.
    train_examples, val_examples = (
        [example for example in extract_examples(part, target_col=config.target_col) if example[0]]
        for part in (train_df, val_df)
    )
    # Fitted on the training split only: validation must stay unseen data.
    scaler = fit_scaler([encode_vehicles(cars, switch)[1] for cars, switch, _ in train_examples])
    train_tensors = [_to_tensors(*example, scaler) for example in train_examples]
    val_tensors = [_to_tensors(*example, scaler) for example in val_examples]

    model = Seq2SeqModel(model_config).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    history: list[dict[str, float | int]] = []
    best_epoch, best_val_loss, best_state = 0, math.inf, None
    for epoch in range(1, config.epochs + 1):
        rng.shuffle(train_tensors)
        train_loss, _ = _run_epoch(model, train_tensors, config, rng, optimizer)
        val_loss, val_accuracy = _run_epoch(model, val_tensors, config, rng)
        n_exact = sum(
            decode_greedy(model, cars, scaler, switch, device=config.device) == code
            for cars, switch, code in val_examples
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_token_accuracy": val_accuracy,
                "val_exact_match": n_exact / len(val_examples),
            }
        )
        if val_loss < best_val_loss - _IMPROVEMENT_TOL:
            best_epoch, best_val_loss = epoch, val_loss
            best_state = copy.deepcopy(model.state_dict())  # the next epochs change the weights
        elif config.patience is not None and epoch - best_epoch >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("the validation loss was never finite: try a smaller lr")
    model.load_state_dict(best_state)
    model.eval()

    best = history[best_epoch - 1]
    return TrainResult(
        model=model,
        config=model_config,
        scaler=scaler,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        val_token_accuracy=best["val_token_accuracy"],
        val_exact_match=best["val_exact_match"],
        history=history,
        split_sizes={"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        train_time_s=time.perf_counter() - start_time,
        train_config=config,
    )


def save_seq2seq_model(
    model_dir: str | Path, result: TrainResult, *, metadata: dict[str, Any] | None = None
) -> dict[str, Path]:
    """Write ``config.json``, ``metrics.json`` and ``weights.pt`` in ``model_dir``.

    Args:
        model_dir: Checkpoint folder, usually ``models/<model_name>``; created if
            needed, its three files are replaced.
        result: Outcome of ``train_seq2seq``.
        metadata: Facts about the dataset to keep in ``config.json``.

    Returns:
        The three paths, with the keys ``"weights"``, ``"config"`` and ``"metrics"``.
    """
    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "arch": "gru_attn",
        "model_config": asdict(result.config),
        "scaler": asdict(result.scaler),
    }
    if metadata is not None:
        config["metadata"] = metadata
    metrics = {
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "val_token_accuracy": result.val_token_accuracy,
        "val_exact_match": result.val_exact_match,
        "split_sizes": result.split_sizes,
        "train_time_s": result.train_time_s,
        "history": result.history,
        "train_config": asdict(result.train_config),
        "created_at": datetime.now(UTC).isoformat(),
    }
    folder = Path(model_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "weights": folder / "weights.pt",
        "config": folder / "config.json",
        "metrics": folder / "metrics.json",
    }
    paths["config"].write_text(json.dumps(config, indent=2), encoding="utf-8")
    paths["metrics"].write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(result.model.state_dict(), paths["weights"])
    return paths


def load_seq2seq_predictor(
    model_path: str | Path, *, constrained: bool = True, device: str = "cpu"
) -> Seq2SeqPredictor:
    """Load a checkpoint written by ``save_seq2seq_model``, ready to predict.

    Args:
        model_path: Checkpoint folder, or its ``weights.pt`` file.
        constrained: Default decoding mode of the predictor, see ``decode_greedy``.
        device: PyTorch device to load the model on.

    Returns:
        The predictor; its ``model_id`` is the name of the checkpoint folder.

    Raises:
        FileNotFoundError: If ``config.json`` or ``weights.pt`` is missing.
        ValueError: If the ``schema_version`` of the checkpoint is not supported.
    """
    path = Path(model_path)
    model_dir = path.parent if path.is_file() or path.suffix == ".pt" else path
    config_path, weights_path = model_dir / "config.json", model_dir / "weights.pt"
    for needed in (config_path, weights_path):
        if not needed.is_file():
            raise FileNotFoundError(f"missing checkpoint file: {needed}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"schema_version must be {SCHEMA_VERSION}, got {config.get('schema_version')!r}"
        )
    scaler = FeatureScaler(mean=tuple(config["scaler"]["mean"]), std=tuple(config["scaler"]["std"]))
    model = Seq2SeqModel(Seq2SeqConfig(**config["model_config"])).to(device)
    # weights_only: reads tensors only, never runs code hidden in the file.
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return Seq2SeqPredictor(
        model, scaler, model_id=model_dir.name, constrained=constrained, device=device
    )
