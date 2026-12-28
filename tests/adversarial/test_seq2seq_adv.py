"""Adversarial tests for aim.seq2seq (specs/seq2seq.md, sections 3 to 5)."""

import dataclasses

import pandas as pd

from aim.fcfs import fcfs
from aim.generator import generate_batch
from aim.model import Vehicle
from aim.seq2seq import Seq2SeqConfig, TrainConfig, decode_greedy, train_seq2seq
from aim.seq2seq_data import split_dataset


def test_the_model_learns_from_its_inputs() -> None:
    """Risk: a model that sees its target or ignores its cars, with no error raised.

    The 4 snapshots have the same lanes: only the arrival times and the movements tell
    which code is right. The labels are arbitrary, so they must really be learned.
    """
    cases = []
    codes = iter(("LRLRUD", "DURRLL", "RRLLDU", "UDLLRR"))
    for gap in (0.5, 3.0):
        for movement in ("straight", "left"):
            vehicles = [
                Vehicle(
                    id=f"car{i}",
                    lane=lane,
                    arrival_time=gap * i,
                    movement=movement,
                    crossing_time=2.0,
                )
                for i, lane in enumerate("LRLRUD")
            ]
            cases.append((vehicles, next(codes)))
    rows = [
        {
            "seed": 4 * copy + i,
            "switch_time": 1.0,
            "vehicles": [dataclasses.asdict(v) for v in vehicles],
            "best_code": code,
        }
        for copy in range(16)
        for i, (vehicles, code) in enumerate(cases)
    ]

    result = train_seq2seq(
        pd.DataFrame(rows),
        Seq2SeqConfig(hidden_size=32, dropout=0.0),
        TrainConfig(epochs=25, batch_size=8, lr=0.01, patience=None),
    )

    predicted = [decode_greedy(result.model, v, result.scaler, 1.0) for v, _ in cases]
    assert predicted == [code for _, code in cases]


def test_validation_and_test_rows_do_not_change_the_training() -> None:
    """Risk: a leak from the validation or test split into the scaler or the weights."""
    batches = [generate_batch(2 + seed % 6, seed=seed, two_way=True) for seed in range(24)]
    df = pd.DataFrame(
        {
            "seed": range(24),
            "switch_time": 1.0,
            "vehicles": [[dataclasses.asdict(v) for v in vehicles] for vehicles in batches],
            "best_code": [fcfs(vehicles) for vehicles in batches],
        }
    )
    train_seeds = set(split_dataset(df, seed=0)[0]["seed"])
    changed = df.copy()
    changed["vehicles"] = [
        cars
        if seed in train_seeds
        else [{**car, "arrival_time": 10 * car["arrival_time"]} for car in cars]
        for seed, cars in zip(df["seed"], df["vehicles"], strict=True)
    ]

    first, second = (
        train_seq2seq(data, Seq2SeqConfig(hidden_size=8), TrainConfig(epochs=3, batch_size=4))
        for data in (df, changed)
    )

    assert first.best_val_loss != second.best_val_loss  # the change is really seen
    assert first.scaler == second.scaler
    losses = [[epoch["train_loss"] for epoch in result.history] for result in (first, second)]
    assert losses[0] == losses[1]
