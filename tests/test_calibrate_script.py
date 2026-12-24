"""Tests for scripts/calibrate.py: CLI parsing, mocked pipeline and SUMO integration.

Covers specs/calibration.md#calibration-script. Unit tests run without SUMO or traci
by mocking the SUMO builders and controller; the ``@pytest.mark.sumo`` test executes a
small real calibration run in SUMO.
"""

import importlib.util
import os
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from aim.calibration import MIN_SAMPLES, load_calibration
from aim.controller import ControllerConfig, RunResult, VehicleLogRow
from aim.model import Vehicle
from aim.sumo_env import STOP_MARGIN, SumoEnvConfig, find_sumo
from aim.sumo_network import (
    STEP_LENGTH,
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    find_netconvert,
)

_CALIBRATE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "calibrate.py"


def _load_calibrate_script() -> ModuleType:
    """Import ``scripts/calibrate.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("calibrate", _CALIBRATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(
    run_id: str,
    vid: str,
    lane: str,
    arrival_time: float,
    entry_time: float | None,
) -> VehicleLogRow:
    """Build one ``VehicleLogRow`` for mocked calibration runs."""
    exit_time = None if entry_time is None else entry_time + 1.0
    return VehicleLogRow(
        run_id=run_id,
        id=vid,
        lane=lane,
        movement="straight",
        arrival_time=arrival_time,
        crossing_time=2.0,
        planned_entry_time=entry_time,
        entry_time=entry_time,
        exit_time=exit_time,
    )


def _sample_result(
    run_id: str,
    seed: int,
    arrival_rate: float,
    *,
    collisions: int = 0,
    teleports: int = 0,
    missing_entry: bool = False,
) -> RunResult:
    """Build a synthetic ``RunResult`` with known same-lane and switch gaps."""
    rows = [
        _row(run_id, "L1", "L", 10.0, 10.0),
        _row(run_id, "L2", "L", 10.5, 11.6),  # same_lane gap = 1.6
        _row(run_id, "U1", "U", 11.0, 14.0),  # switch gap = 2.4
        _row(run_id, "U2", "U", 12.4, None if missing_entry else 15.9),  # same_lane gap = 1.9
    ]
    return RunResult(
        run_id=run_id,
        method="fcfs",
        seed=seed,
        arrival_rate=arrival_rate,
        n_vehicles=len(rows),
        duration_s=20.0,
        steps_run=200,
        collisions=collisions,
        teleports=teleports,
        objective="clearing_time",
        switch_time=1.0,
        crossing_time=2.0,
        ga_config=None,
        vehicle_log=rows,
        queue_log=[],
        decision_log=[],
    )


# --- AC1: CLI parser defaults and arguments ----------------------------------


def test_calibrate_cli_defaults_and_custom_args() -> None:
    """AC1: build_parser exposes the spec defaults and parses custom arguments."""
    script = _load_calibrate_script()

    defaults = script.build_parser().parse_args([])
    assert vars(defaults) == {
        "arrival_rates": [0.1, 0.2],
        "seeds": [0, 1, 2, 3, 4],
        "n_cars": 60,
        "two_way": False,
        "out": None,
        "min_samples": MIN_SAMPLES,
    }

    custom = script.build_parser().parse_args(
        [
            "--arrival-rates",
            "0.15",
            "0.3",
            "--seeds",
            "7",
            "8",
            "--n-cars",
            "25",
            "--out",
            "tmp/cal.json",
            "--min-samples",
            "5",
        ]
    )
    assert vars(custom) == {
        "arrival_rates": [0.15, 0.3],
        "seeds": [7, 8],
        "n_cars": 25,
        "two_way": False,
        "out": Path("tmp/cal.json"),
        "min_samples": 5,
    }


# --- AC2 & AC3: mocked pipeline without SUMO ---------------------------------


def test_calibrate_main_mocked_pipeline_builds_runs_logs_and_saves(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC2: mocked end-to-end calibration executes every step, saves JSON + setup, prints."""
    script = _load_calibrate_script()
    monkeypatch.chdir(tmp_path)

    build_calls: list[tuple[Path, NetworkConfig]] = []
    gen_calls: list[tuple[int, int, float]] = []
    route_calls: list[tuple[list[Vehicle], Path, VehicleTypeConfig]] = []
    cfg_calls: list[tuple[Path, Path, Path, SimConfig]] = []
    env_configs: list[SumoEnvConfig] = []
    env_lifecycle: list[str] = []
    controller_configs: list[ControllerConfig] = []
    log_calls: list[tuple[str, Path]] = []

    def fake_build_network(out_dir: Path, config: NetworkConfig) -> Path:
        build_calls.append((Path(out_dir), config))
        return Path(out_dir) / "crossing.net.xml"

    def fake_generate_batch(
        n_cars: int, seed: int, arrival_rate: float, two_way: bool = False
    ) -> list[Vehicle]:
        gen_calls.append((n_cars, seed, arrival_rate))
        return [
            Vehicle(id="L1", lane="L", movement="straight", arrival_time=1.0, crossing_time=2.0)
        ]

    def fake_write_routes(
        vehicles: list[Vehicle], path: Path, vtype: VehicleTypeConfig, two_way: bool = False
    ) -> Path:
        route_calls.append((vehicles, Path(path), vtype))
        return Path(path)

    def fake_write_sumocfg(
        net_path: Path, rou_path: Path, path: Path, sim_config: SimConfig
    ) -> Path:
        cfg_calls.append((Path(net_path), Path(rou_path), Path(path), sim_config))
        return Path(path)

    class FakeSumoEnv:
        def __init__(self, config: SumoEnvConfig) -> None:
            self.config = config
            env_configs.append(config)

        def __enter__(self) -> "FakeSumoEnv":
            env_lifecycle.append("enter")
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            env_lifecycle.append("exit")

    def fake_run_controller(env: FakeSumoEnv, config: ControllerConfig) -> RunResult:
        assert isinstance(env, FakeSumoEnv)
        controller_configs.append(config)
        assert config.run_id is not None and config.arrival_rate is not None
        return _sample_result(config.run_id, config.seed, config.arrival_rate)

    def fake_save_run_logs(result: RunResult, out_dir: Path | str) -> dict[str, Path]:
        log_calls.append((result.run_id, Path(out_dir)))
        return {}

    monkeypatch.setattr(script, "build_network", fake_build_network)
    monkeypatch.setattr(script, "generate_batch", fake_generate_batch)
    monkeypatch.setattr(script, "write_routes", fake_write_routes)
    monkeypatch.setattr(script, "write_sumocfg", fake_write_sumocfg)
    monkeypatch.setattr(script, "SumoEnv", FakeSumoEnv)
    monkeypatch.setattr(script, "run_controller", fake_run_controller)
    monkeypatch.setattr(script, "save_run_logs", fake_save_run_logs)

    out_path = tmp_path / "out" / "calibration.json"
    exit_code = script.main(
        [
            "--arrival-rates",
            "0.1",
            "0.2",
            "--seeds",
            "0",
            "1",
            "--n-cars",
            "12",
            "--min-samples",
            "1",
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    expected_pairs = [(0.1, 0), (0.1, 1), (0.2, 0), (0.2, 1)]
    expected_dirs = [Path("sumo/calibration") / f"r{r}-s{s}" for r, s in expected_pairs]

    assert build_calls == [(d, NetworkConfig()) for d in expected_dirs]
    assert gen_calls == [(12, s, r) for r, s in expected_pairs]
    assert [(p, vt) for _, p, vt in route_calls] == [
        (d / "crossing.rou.xml", VehicleTypeConfig()) for d in expected_dirs
    ]
    assert cfg_calls == [
        (d / "crossing.net.xml", d / "crossing.rou.xml", d / "crossing.sumocfg", SimConfig())
        for d in expected_dirs
    ]
    assert env_configs == [
        SumoEnvConfig(sumocfg=d / "crossing.sumocfg", seed=s)
        for d, (_, s) in zip(expected_dirs, expected_pairs, strict=True)
    ]
    assert env_lifecycle == ["enter", "exit"] * len(expected_pairs)
    assert controller_configs == [
        ControllerConfig(
            method="fcfs",
            seed=s,
            arrival_rate=r,
            run_id=f"calib-r{r}-s{s}",
        )
        for r, s in expected_pairs
    ]
    assert log_calls == [
        (f"calib-r{r}-s{s}", Path("sumo_output/calibration")) for r, s in expected_pairs
    ]

    saved = load_calibration(out_path)
    assert saved["crossing_time"] == pytest.approx(1.75, abs=1e-9)
    assert saved["switch_time"] == pytest.approx(0.65, abs=1e-9)
    assert saved["n_crossing_samples"] == 8
    assert saved["n_switch_samples"] == 4

    setup = saved["setup"]
    assert setup["network"] == {
        "road_length": 200.0,
        "max_speed": 13.89,
        "junction_type": "priority",
        "two_way": False,
    }
    assert setup["vehicle_type"]["id"] == "car"
    assert setup["vehicle_type"]["length"] == 5.0
    assert setup["step_length"] == STEP_LENGTH
    assert setup["stop_margin"] == STOP_MARGIN
    assert setup["method"] == "fcfs"
    assert setup["arrival_rates"] == [0.1, 0.2]
    assert setup["seeds"] == [0, 1]
    assert setup["n_cars"] == 12
    date.fromisoformat(setup["date"])  # valid ISO date

    stdout = capsys.readouterr().out
    assert "1.75" in stdout and "0.65" in stdout
    assert "8" in stdout and "4" in stdout


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"collisions": 1},
        {"teleports": 2},
        {"missing_entry": True},
    ],
)
def test_calibrate_main_raises_runtime_error_and_does_not_write_on_bad_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_kwargs: dict[str, Any],
) -> None:
    """AC3: collisions, teleports or missing entry_time raise RuntimeError naming run_id."""
    script = _load_calibrate_script()
    monkeypatch.chdir(tmp_path)

    closed = False

    class FakeSumoEnv:
        def __init__(self, config: SumoEnvConfig) -> None:
            self.config = config

        def __enter__(self) -> "FakeSumoEnv":
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            nonlocal closed
            closed = True

    def fake_run_controller(env: FakeSumoEnv, config: ControllerConfig) -> RunResult:
        assert config.run_id is not None and config.arrival_rate is not None
        if config.run_id == "calib-r0.2-s1":
            return _sample_result(config.run_id, config.seed, config.arrival_rate, **bad_kwargs)
        return _sample_result(config.run_id, config.seed, config.arrival_rate)

    monkeypatch.setattr(script, "build_network", lambda d, c: Path(d) / "crossing.net.xml")
    monkeypatch.setattr(
        script,
        "generate_batch",
        lambda n, s, r, two_way: [
            Vehicle(id="L1", lane="L", movement="straight", arrival_time=1.0, crossing_time=2.0)
        ],
    )
    monkeypatch.setattr(script, "write_routes", lambda v, p, vt, two_way: Path(p))
    monkeypatch.setattr(script, "write_sumocfg", lambda n, r, p, sc: Path(p))
    monkeypatch.setattr(script, "SumoEnv", FakeSumoEnv)
    monkeypatch.setattr(script, "run_controller", fake_run_controller)
    monkeypatch.setattr(script, "save_run_logs", lambda res, d: {})

    out_path = tmp_path / "calibration.json"
    with pytest.raises(RuntimeError, match=r"calib-r0\.2-s1"):
        script.main(
            [
                "--arrival-rates",
                "0.2",
                "--seeds",
                "0",
                "1",
                "--n-cars",
                "10",
                "--min-samples",
                "1",
                "--out",
                str(out_path),
            ]
        )

    assert closed
    assert not out_path.exists()


# --- AC4: SUMO integration test ----------------------------------------------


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


requires_sumo = pytest.mark.skipif(
    not _sumo_available(), reason="SUMO (sumo and netconvert) or traci is not installed"
)


@pytest.mark.sumo
@requires_sumo
def test_calibrate_main_runs_real_sumo_and_writes_loadable_calibration(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AC4: small real SUMO run writes a valid calibration file readable by load_calibration."""
    script = _load_calibrate_script()
    monkeypatch.chdir(tmp_path)
    out_path = tmp_path / "calibration.json"

    exit_code = script.main(
        [
            "--arrival-rates",
            "0.2",
            "--seeds",
            "0",
            "--n-cars",
            "20",
            "--min-samples",
            "1",
            "--out",
            str(out_path),
        ]
    )

    assert exit_code == 0
    assert out_path.is_file()

    data = load_calibration(out_path)
    assert data["crossing_time"] > 0.0
    assert data["switch_time"] >= 0.0
    assert data["n_crossing_samples"] >= 1
    assert data["n_switch_samples"] >= 1
    assert isinstance(data["setup"], dict)
    assert data["setup"]["method"] == "fcfs"
    assert (tmp_path / "sumo_output" / "calibration" / "calib-r0.2-s0" / "vehicles.csv").is_file()


@pytest.mark.sumo
@requires_sumo
def test_calibrate_main_two_way_writes_the_two_way_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """T38 AC2: --two-way without --out writes results/calibration_two_way.json and its logs."""
    script = _load_calibrate_script()
    monkeypatch.chdir(tmp_path)

    argv = "--two-way --arrival-rates 0.2 --seeds 0 --n-cars 20 --min-samples 1".split()
    assert script.main(argv) == 0

    data = load_calibration("results/calibration_two_way.json")
    assert data["crossing_time"] > 0.0
    assert data["setup"]["network"]["two_way"] is True
    logs = Path("sumo_output/calibration/two_way-calib-r0.2-s0")
    assert "left" in (logs / "vehicles.csv").read_text(encoding="utf-8")  # cars can turn
