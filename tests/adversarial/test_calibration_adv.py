"""Adversarial test for scripts/calibrate.py (specs/calibration.md#calibration-script)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aim.calibration import load_calibration
from aim.controller import ControllerConfig, VehicleLogRow

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "calibrate.py"


class _FakeEnv:
    """Stands in for ``SumoEnv``: only keeps its configuration."""

    def __init__(self, config: Any) -> None:
        self.config = config

    def __enter__(self) -> "_FakeEnv":
        return self

    def __exit__(self, *_: object) -> None:
        return None


def test_one_way_and_two_way_defaults_never_share_a_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: without ``--out``, one network's values land in the other network's file.

    Nothing would raise: every later run would read the wrong times. The author's one-way
    tests all pass ``--out``, so none proves that the one-way default is still
    ``results/calibration.json``. The scenario folders are checked too.
    """
    spec = importlib.util.spec_from_file_location("calibrate_adv", _SCRIPT)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.chdir(tmp_path)
    runs: list[tuple[str, str, bool]] = []  # (scenario folder, run_id, two_way of SumoEnv)

    def fake_run(env: _FakeEnv, config: ControllerConfig) -> SimpleNamespace:
        two_way = env.config.two_way
        runs.append((env.config.sumocfg.parent.as_posix(), str(config.run_id), two_way))
        gap = 2.2 if two_way else 1.6  # recognisable crossing_time of each network
        times = [("L1", 0.0), ("L2", gap), ("U1", 9.0)]
        rows = [
            VehicleLogRow("r", i, i[0], "straight", 0.0, 2.0, None, entry, entry + 1.0)
            for i, entry in times
        ]
        return SimpleNamespace(collisions=0, teleports=0, vehicle_log=rows)

    monkeypatch.setattr(script, "build_network", lambda folder, config: folder / "net.xml")
    monkeypatch.setattr(script, "write_routes", lambda cars, path, vtype, two_way: path)
    monkeypatch.setattr(script, "write_sumocfg", lambda net, routes, path, config: path)
    monkeypatch.setattr(script, "SumoEnv", _FakeEnv)
    monkeypatch.setattr(script, "run_controller", fake_run)
    monkeypatch.setattr(script, "save_run_logs", lambda result, folder: {})

    argv = "--arrival-rates 0.2 --seeds 3 --n-cars 5 --min-samples 1".split()
    assert script.main(argv) == 0
    assert [p.name for p in Path("results").iterdir()] == ["calibration.json"]
    assert script.main([*argv, "--two-way"]) == 0

    one_way = load_calibration("results/calibration.json")
    two_way = load_calibration("results/calibration_two_way.json")
    assert one_way["crossing_time"] == pytest.approx(1.6, abs=1e-9)
    assert two_way["crossing_time"] == pytest.approx(2.2, abs=1e-9)
    assert one_way["setup"]["network"]["two_way"] is False
    assert two_way["setup"]["network"]["two_way"] is True
    assert runs == [
        ("sumo/calibration/r0.2-s3", "calib-r0.2-s3", False),
        ("sumo/calibration/two_way-r0.2-s3", "two_way-calib-r0.2-s3", True),
    ]
