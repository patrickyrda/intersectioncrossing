"""Verifier test for ``scripts/collect_snapshots.py`` (specs/snapshot_dataset.md#6)."""

import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aim.dataset import load_dataset

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "collect_snapshots.py"


def test_dataset_with_a_40_car_snapshot_can_be_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: one very large snapshot makes the whole dataset file unreadable.

    With 36 waiting cars or more, spread over 4 lanes, the number of possible orders can
    exceed 2**64. This happens in real two-way runs of 60 cars at 0.25 cars/s per lane.
    """
    monkeypatch.chdir(tmp_path)
    spec = importlib.util.spec_from_file_location("collect_snapshots", _SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cars = [
        {
            "id": f"{lane}{k}",
            "lane": lane,
            "movement": "straight",
            "arrival_time": 10.0 + k,
            "crossing_time": 2.0,
        }
        for k in range(10)
        for lane in "LRUD"
    ]

    def fake_run_one(method: str, **kwargs: Any) -> SimpleNamespace:
        """Write the raw logs of a run with one snapshot of 40 cars."""
        run_dir = tmp_path / "sumo_output" / "big"
        run_dir.mkdir(parents=True)
        meta = {"method": method, "seed": 0, "arrival_rate": 0.25, "two_way": True}
        snapshot = {
            "run_id": "big",
            "decision_index": 0,
            "time": 10.0,
            "switch_time": 1.0,
            "objective": "clearing_time",
            "uncommitted": cars,
            "ready": cars,
            "solver": "ga",
            "code": "LRUD" * 10,
            "decision_time_s": 0.5,
        }
        (run_dir / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        (run_dir / "snapshots.jsonl").write_text(json.dumps(snapshot), encoding="utf-8")
        return SimpleNamespace(run_id="big", collisions=0, teleports=0)

    monkeypatch.setattr(script, "run_one", fake_run_one)
    argv = "--two-way --placeholder-values --arrival-rates 0.25 --seeds 0 --out big.jsonl"
    assert script.main(argv.split()) == 0

    df = load_dataset(tmp_path / "big.jsonl")
    assert list(df["n_cars"]) == [40]
    assert Counter(df["best_code"][0]) == Counter("LRUD" * 10)
