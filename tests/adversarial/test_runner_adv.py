"""Verifier tests for ``aim.runner.run_one`` (specs/run.md#run_one).

Only the test of the two-way light needs SUMO.
"""

import importlib.util
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aim import runner
from aim.fitness import SWITCH_TIME
from aim.sumo_env import DEFAULT_CROSSING_TIME, find_sumo
from aim.sumo_network import find_netconvert

# The methods that run_one accepts without a model_path.
METHODS_WITHOUT_MODEL = ("fcfs", "ga", "hybrid", "traffic_lights")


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
    for method in METHODS_WITHOUT_MODEL:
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
            for m in METHODS_WITHOUT_MODEL
        }
        assert len(texts) == 1, rate
        for m in METHODS_WITHOUT_MODEL:
            assert next(root.glob(f"{m}-r{rate}-*s5/crossing.sumocfg")).is_file()
    a = next(root.glob("fcfs-r0.2-*s5/crossing.rou.xml")).read_bytes()
    b = next(root.glob("fcfs-r0.1-*s5/crossing.rou.xml")).read_bytes()
    assert a != b


@pytest.mark.parametrize("method", METHODS_WITHOUT_MODEL)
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


@pytest.mark.parametrize("method", ["GA", "", "traffic_light", " fcfs"])
def test_near_miss_method_names_are_rejected_before_anything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str
) -> None:
    """Risk: loose method matching (case, spaces, singular traffic_light) lets a wrong
    name through. The author only tries "random".
    """
    monkeypatch.chdir(tmp_path)
    calls = _fake_sumo(monkeypatch, SimpleNamespace(run_id="x"))
    with pytest.raises(ValueError, match="method"):
        runner.run_one(method, seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0)
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def _sumo_installed() -> bool:
    """Return whether sumo, netconvert and traci are all installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    tools = Path(os.environ.get("SUMO_HOME", "")) / "tools" / "traci"
    return tools.is_dir() or importlib.util.find_spec("traci") is not None


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_installed(), reason="SUMO or traci is not installed")
def test_two_way_light_run_has_the_four_phases_of_the_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: a two-way ``traffic_lights`` run without the light of specs/baseline_lights.md
    (a "priority" junction, or another program after a SUMO update), so our methods are
    compared with the wrong baseline. The other tests do not see it: the cars also cross
    safely without a light, and the mocked two-way row only runs ``ga``.
    """
    monkeypatch.chdir(tmp_path)
    result = runner.run_one(
        "traffic_lights",
        seed=0,
        arrival_rate=0.2,
        crossing_time=DEFAULT_CROSSING_TIME,
        switch_time=SWITCH_TIME,
        n_cars=4,
        two_way=True,
    )
    net = ET.parse(tmp_path / "sumo" / "runs" / result.run_id / "crossing.net.xml").getroot()
    # Link index -> (lane label, SUMO direction "s", "l" or "r").
    links = {
        int(c.attrib["linkIndex"]): (c.attrib["from"][0], c.attrib["dir"])
        for c in net.iter("connection")
        if c.get("tl") == "J"
    }
    assert len(links) == 12
    phases = [
        (float(p.attrib["duration"]), {links[i]: s for i, s in enumerate(p.attrib["state"])})
        for p in net.iter("phase")
    ]

    def signals(lanes: str, straight_right: str, left: str) -> dict[tuple[str, str], str]:
        """Return the signal of the 12 links: red, except for the given lanes."""
        return {
            (lane, turn): "r" if lane not in lanes else left if turn == "l" else straight_right
            for lane, turn in links.values()
        }

    # "g" is a green that gives way: a left turn waits for the oncoming cars.
    assert phases == [
        (42.0, signals("UD", "G", "g")),
        (3.0, signals("UD", "y", "y")),
        (42.0, signals("LR", "G", "g")),
        (3.0, signals("LR", "y", "y")),
    ]
