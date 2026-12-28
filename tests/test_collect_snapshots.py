"""Tests for ``scripts/collect_snapshots.py`` (specs/snapshot_dataset.md#6).

Unit tests mock ``run_one``, ``load_calibration`` and ``build_snapshot_dataset`` so they
run without SUMO; the ``@pytest.mark.sumo`` test makes one real run. Every test runs in a
temporary working directory so no file lands in the repo.
"""

import csv
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from aim.dataset import load_dataset
from aim.sumo_env import find_sumo
from aim.sumo_network import find_netconvert

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_snapshots.py"
_DEFAULT_OPTIONS = {
    "min_cars": 2,
    "max_cars": None,
    "min_codes": 2,
    "deduplicate": True,
    "brute_force_max_codes": 10_000,
    "label_mode": "hybrid",
}


def _load_script() -> ModuleType:
    """Import ``scripts/collect_snapshots.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("collect_snapshots", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_script(
    monkeypatch: pytest.MonkeyPatch,
    script: ModuleType,
    problems: dict[int, dict[str, int]] | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[list[Path], dict[str, Any]]]]:
    """Fake ``run_one`` and ``build_snapshot_dataset``; return the calls of each one.

    ``problems`` gives the collisions or teleports of a seed (none by default). The run_id
    of a fake run is ``<method>-r<rate>-s<seed>`` and the fake dataset has 3 snapshots.
    """
    runs: list[dict[str, Any]] = []
    builds: list[tuple[list[Path], dict[str, Any]]] = []

    def fake_run_one(method: str, **kwargs: Any) -> SimpleNamespace:
        """Record the run and return its fake result."""
        runs.append({"method": method, **kwargs})
        run_id = f"{method}-r{kwargs['arrival_rate']}-s{kwargs['seed']}"
        counts = {"collisions": 0, "teleports": 0, **(problems or {}).get(kwargs["seed"], {})}
        return SimpleNamespace(run_id=run_id, **counts)

    def fake_build(run_dirs: list[Path], **kwargs: Any) -> pd.DataFrame:
        """Record the build and return a small dataset."""
        builds.append((list(run_dirs), kwargs))
        return pd.DataFrame(
            {
                "n_cars": [2, 9, 4],
                "label_source": ["brute_force", "ga", "brute_force"],
                "gain_pct": [0.0, 10.0, 20.0],
            }
        )

    monkeypatch.setattr(script, "run_one", fake_run_one)
    monkeypatch.setattr(script, "build_snapshot_dataset", fake_build)
    return runs, builds


@pytest.mark.parametrize(
    ("argv", "calibration", "times", "grid", "n_cars", "options", "out"),
    [
        (
            [],
            "results/calibration.json",
            (1.75, 0.65),
            (["hybrid"], [0.1, 0.15, 0.2, 0.25], [0, 1, 2, 3, 4]),
            60,
            {},
            "data/snapshots_one_way.jsonl",
        ),
        (
            "--two-way --methods fcfs ga --arrival-rates 0.1 0.3 --seeds 7 8 --n-cars 12 "
            "--no-deduplicate --label-mode both".split(),
            "results/calibration_two_way.json",
            (2.2, 1.8),
            (["fcfs", "ga"], [0.1, 0.3], [7, 8]),
            12,
            {"deduplicate": False, "label_mode": "both"},
            "data/snapshots_two_way.jsonl",
        ),
        (
            "--placeholder-values --arrival-rates 0.2 --seeds 1 --min-cars 3 --max-cars 8 "
            "--min-codes 5 --brute-force-max-codes 50 --out other/mine.jsonl".split(),
            None,
            (2.0, 1.0),
            (["hybrid"], [0.2], [1]),
            60,
            {"min_cars": 3, "max_cars": 8, "min_codes": 5, "brute_force_max_codes": 50},
            "other/mine.jsonl",
        ),
    ],
    ids=["defaults", "two_way", "placeholders"],
)
def test_main_runs_the_grid_and_saves_the_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    calibration: str | None,
    times: tuple[float, float],
    grid: tuple[list[str], list[float], list[int]],
    n_cars: int,
    options: dict[str, Any],
    out: str,
) -> None:
    """AC1: the options reach run_one and the builder; the dataset and summary are written."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    runs, builds = _patch_script(monkeypatch, script)
    crossing_time, switch_time = times
    # Only the expected file exists: reading another one (or any placeholder) is a KeyError.
    values = {"crossing_time": crossing_time, "switch_time": switch_time}
    files = {Path(calibration): values} if calibration else {}
    monkeypatch.setattr(script, "load_calibration", lambda asked: files[asked])

    assert script.main(argv) == 0

    methods, rates, seeds = grid
    expected = [(m, rate, seed) for m in methods for rate in rates for seed in seeds]
    assert runs == [
        {
            "method": method,
            "seed": seed,
            "arrival_rate": rate,
            "crossing_time": crossing_time,
            "switch_time": switch_time,
            "n_cars": n_cars,
            "two_way": "--two-way" in argv,
            "record_snapshots": True,
        }
        for method, rate, seed in expected
    ]
    run_dirs = [Path("sumo_output") / f"{m}-r{rate}-s{seed}" for m, rate, seed in expected]
    assert builds == [(run_dirs, {**_DEFAULT_OPTIONS, **options})]
    assert len(load_dataset(tmp_path / out)) == 3

    summary = capsys.readouterr().out
    assert f"{len(expected)} executed, {len(expected)} kept" in summary
    assert "3 kept (2 brute force, 1 GA)" in summary
    assert "2 to 9" in summary
    assert "10.00 %" in summary
    assert out in summary


@pytest.mark.parametrize("problem", ["collisions", "teleports"])
def test_main_corrupted_run_is_excluded_or_raises_with_strict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    problem: str,
) -> None:
    """AC2: a run with collisions or teleports is skipped with a warning, or raises."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    _, builds = _patch_script(monkeypatch, script, problems={1: {problem: 2}})
    argv = ["--placeholder-values", "--arrival-rates", "0.2", "--seeds", "0", "1", "2"]
    out = tmp_path / "data" / "snapshots_one_way.jsonl"

    with pytest.raises(RuntimeError, match="hybrid-r0.2-s1"):
        script.main([*argv, "--strict"])
    assert builds == [] and not out.exists()

    assert script.main(argv) == 0
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "hybrid-r0.2-s1" in warnings[0]
    clean = [Path("sumo_output") / f"hybrid-r0.2-s{seed}" for seed in (0, 2)]
    assert [run_dirs for run_dirs, _ in builds] == [clean]
    assert out.is_file()
    assert "3 executed, 2 kept" in capsys.readouterr().out


def _sumo_available() -> bool:
    """Return whether sumo, netconvert and traci are all installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    sumo_home = os.environ.get("SUMO_HOME", "")
    in_tools = bool(sumo_home) and (Path(sumo_home) / "tools" / "traci").is_dir()
    return in_tools or importlib.util.find_spec("traci") is not None


@pytest.mark.sumo
@pytest.mark.skipif(
    not _sumo_available(), reason="SUMO (sumo and netconvert) or traci is not installed"
)
def test_main_real_sumo_two_way_run_gives_a_valid_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC3: one real two-way run gives one snapshot per decision and a valid dataset."""
    monkeypatch.chdir(tmp_path)
    argv = "--two-way --placeholder-values --arrival-rates 0.2 --seeds 0 --n-cars 20 --strict"
    assert _load_script().main(argv.split()) == 0

    run_id = "two_way-hybrid-r0.2-n20-ct2-st1-s0"
    run_dir = tmp_path / "sumo_output" / run_id
    snapshots = (run_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
    with (run_dir / "decisions.csv").open(encoding="utf-8", newline="") as fh:
        decisions = list(csv.DictReader(fh))
    assert len(snapshots) == len(decisions) > 0
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["two_way"] is True

    df = load_dataset(tmp_path / "data" / "snapshots_two_way.jsonl")
    assert 0 < len(df) <= len(snapshots)
    assert set(df["run_id"]) == {run_id} and df["two_way"].all()
    assert (df["n_cars"] >= 2).all() and (df["n_codes"] >= 2).all()
    assert (df["best_fitness"] <= df["fcfs_fitness"] + 1e-9).all()
    for row in df.itertuples():
        assert sorted(row.best_code) == sorted(car["lane"] for car in row.vehicles)
