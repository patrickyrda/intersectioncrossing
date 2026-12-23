"""Verifier tests for ``aim.runner.run_one`` (specs/run.md#run_one), without SUMO."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aim import runner
from aim.fitness import SWITCH_TIME
from aim.sumo_env import DEFAULT_CROSSING_TIME


def _fake_sumo(monkeypatch: pytest.MonkeyPatch, result: Any) -> list[str]:
    """Mock only the SUMO-facing calls; keep generate_batch/write_routes/write_sumocfg real."""
    calls: list[str] = []

    class FakeEnv:
        """Stand-in for SumoEnv."""

        def __init__(self, config: Any) -> None:
            """Record the opening."""
            calls.append("SumoEnv")

        def __enter__(self) -> "FakeEnv":
            """Return itself."""
            return self

        def __exit__(self, *exc: object) -> None:
            """Record the close."""
            calls.append("close")

    def fake_build_network(out_dir: Path, config: Any) -> Path:
        """Pretend to build the network."""
        calls.append("build_network")
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        return Path(out_dir) / "crossing.net.xml"

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        """Return the given result."""
        calls.append("run")
        return result

    def fake_save(res: Any, out_dir: str) -> dict[str, Path]:
        """Record the save."""
        calls.append("save_run_logs")
        return {}

    monkeypatch.setattr(runner, "SumoEnv", FakeEnv)
    monkeypatch.setattr(runner, "build_network", fake_build_network)
    monkeypatch.setattr(runner, "run_controller", fake_run)
    monkeypatch.setattr(runner, "run_baseline", fake_run)
    monkeypatch.setattr(runner, "save_run_logs", fake_save)
    return calls


def test_four_methods_get_identical_route_files_and_demands_do_not_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: runs of different methods are not paired (different cars), or runs with
    another demand overwrite the same scenario folder. Stronger than the author's mocked
    tests, which replace generate_batch/write_routes by fakes: here the real route files
    are written and compared byte for byte.
    """
    monkeypatch.chdir(tmp_path)
    _fake_sumo(monkeypatch, SimpleNamespace(run_id="x"))
    for method in runner.RUN_METHODS:
        for rate in (0.2, 0.1):
            runner.run_one(
                method,
                seed=5,
                arrival_rate=rate,
                crossing_time=DEFAULT_CROSSING_TIME,
                switch_time=SWITCH_TIME,
                n_cars=12,
            )
    root = tmp_path / "sumo" / "runs"
    for rate in (0.2, 0.1):
        texts = {
            next(root.glob(f"{m}-r{rate}-*s5/crossing.rou.xml")).read_bytes()
            for m in runner.RUN_METHODS
        }
        assert len(texts) == 1, rate
        for m in runner.RUN_METHODS:
            assert next(root.glob(f"{m}-r{rate}-*s5/crossing.sumocfg")).is_file()
    a = next(root.glob("fcfs-r0.2-*s5/crossing.rou.xml")).read_bytes()
    b = next(root.glob("fcfs-r0.1-*s5/crossing.rou.xml")).read_bytes()
    assert a != b


@pytest.mark.parametrize("method", runner.RUN_METHODS)
def test_collisions_and_teleports_are_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str
) -> None:
    """Risk: run_one raises (or skips saving the logs) when the run had collisions or
    teleports; the spec says they are in the result and the logs, not raised.
    """
    monkeypatch.chdir(tmp_path)
    bad = SimpleNamespace(run_id="x", collisions=2, teleports=1)
    calls = _fake_sumo(monkeypatch, bad)
    returned = runner.run_one(
        method, seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0, n_cars=5
    )
    assert returned is bad
    assert calls[-1] == "save_run_logs"


@pytest.mark.parametrize("method", ["GA", "", "traffic_light", "seq2seq", " fcfs"])
def test_near_miss_method_names_are_rejected_before_anything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str
) -> None:
    """Risk: loose method matching (case, spaces, singular traffic_light, seq2seq not yet
    a method) lets a wrong name through. The author only tries "random".
    """
    monkeypatch.chdir(tmp_path)
    calls = _fake_sumo(monkeypatch, SimpleNamespace(run_id="x"))
    with pytest.raises(ValueError, match="method"):
        runner.run_one(method, seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0)
    assert calls == []
    assert list(tmp_path.iterdir()) == []
