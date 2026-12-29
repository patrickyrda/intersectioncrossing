"""Train a Seq2Seq passing-order model from a labelled JSONL dataset.

See ``specs/seq2seq.md#6-training-cli-scriptstrain_seq2seqpy``.

Usage, from the repo root with the virtual environment active:
    python scripts/train_seq2seq.py --dataset data/snapshots_two_way.jsonl --out models/two_way_v1
    python scripts/train_seq2seq.py --dataset data/snapshots_two_way.jsonl --out models/v1 \
        --epochs 20
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from aim.dataset import load_dataset
from aim.seq2seq import Seq2SeqConfig, TrainConfig, save_seq2seq_model, train_seq2seq


def _parse_group_col(value: str) -> str | None:
    """Convert ``"none"`` (case-insensitive) to ``None`` for ``--group-col``."""
    return None if value.lower() == "none" else value


def _unique_scalar(df: pd.DataFrame, col: str, cast: Callable[[Any], Any]) -> Any:
    """Return the single unique non-null value in ``df[col]`` cast via ``cast``, else ``None``."""
    if col not in df.columns:
        return None
    values = df[col].dropna().unique()
    if len(values) != 1:
        return None
    return cast(values[0])


def _infer_metadata(df: pd.DataFrame, dataset_path: Path) -> dict[str, Any]:
    """Infer dataset metadata to store in ``config.json`` alongside the checkpoint."""
    return {
        "dataset_path": dataset_path.as_posix(),
        "two_way": _unique_scalar(df, "two_way", bool),
        "objective": _unique_scalar(df, "objective", str),
        "switch_time": _unique_scalar(df, "switch_time", float),
    }


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with the spec defaults."""
    parser = argparse.ArgumentParser(
        description="Train a Seq2Seq model from a labelled JSONL dataset and save a checkpoint."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="labelled JSONL dataset from snapshot_dataset or dataset",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output checkpoint directory (e.g. models/two_way_gru64_v1)",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="GRU hidden state size per direction (default: 64)",
    )
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=16,
        help="decoder token embedding size (default: 16)",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=1,
        help="number of stacked GRU layers (default: 1)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="dropout probability in [0.0, 0.5] (default: 0.1)",
    )
    parser.add_argument(
        "--no-remaining-counts",
        action="store_true",
        help="disable remaining lane counts in decoder input",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=40,
        help="maximum number of training epochs (default: 40)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="mini-batch size (default: 64)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="AdamW learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help="early stopping patience in epochs (default: 8)",
    )
    parser.add_argument(
        "--teacher-forcing",
        type=float,
        default=1.0,
        help="teacher forcing probability during training (default: 1.0)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="fraction of groups for validation (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="fraction of groups for held-out test (default: 0.15)",
    )
    parser.add_argument(
        "--group-col",
        type=_parse_group_col,
        default="seed",
        help='column for grouped split; pass "none" to split by row (default: seed)',
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="best_code",
        help="target code column in the dataset (default: best_code)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for split, weights and shuffling (default: 0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device (default: cpu)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Train a Seq2Seq model from CLI arguments, save its checkpoint, print a summary, return 0."""
    args = build_parser().parse_args(argv)

    model_config = Seq2SeqConfig(
        hidden_size=args.hidden_size,
        embed_dim=args.embed_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_remaining_counts=not args.no_remaining_counts,
    )
    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        teacher_forcing_ratio=args.teacher_forcing,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        group_col=args.group_col,
        target_col=args.target_col,
        seed=args.seed,
        device=args.device,
    )

    df = load_dataset(args.dataset)
    result = train_seq2seq(df, model_config=model_config, train_config=train_config)
    metadata = _infer_metadata(df, args.dataset)
    save_seq2seq_model(args.out, result, metadata=metadata)

    print(f"best_epoch:         {result.best_epoch} / {len(result.history)}")
    print(f"best_val_loss:      {result.best_val_loss:.4f}")
    print(f"val_token_accuracy: {result.val_token_accuracy:.4f}")
    print(f"val_exact_match:    {result.val_exact_match:.4f}")
    print(f"train_time_s:       {result.train_time_s:.2f}")
    print(f"out:                {args.out.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
