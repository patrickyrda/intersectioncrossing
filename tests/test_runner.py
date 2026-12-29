"""Tests for ``aim.runner.run_one`` and ``scripts/run_sumo.py`` (specs/run.md).

Unit tests mock the SUMO builders, ``SumoEnv`` and the controllers so they run without
SUMO; the ``@pytest.mark.sumo`` tests run the five methods in real SUMO. Every test
runs in a temporary working directory so no file lands in the repo.
"""

import csv
import importlib.abc
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from aim import runner
from aim.controller import ControllerConfig
from aim.dataset import build_dataset
from aim.fitness import SWITCH_TIME
from aim.sumo_env import DEFAULT_CROSSING_TIME, SumoEnvConfig, find_sumo
from aim.sumo_network import NetworkConfig, find_netconvert

_RUN_SUMO_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_sumo.py"
_LOG_FILES = ("vehicles.csv", "queues.csv", "decisions.csv", "run.json")


def _load_script() -> ModuleType:
    """Import ``scripts/run_sumo.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("run_sumo", _RUN_SUMO_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_runner(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """Replace every SUMO-facing call of ``aim.runner`` with a recording fake."""
    calls: list[tuple[str, Any]] = []
    result = SimpleNamespace(run_id="fake")

    class FakeSumoEnv:
        """Context manager standing in for ``SumoEnv``."""

        def __init__(self, config: SumoEnvConfig) -> None:
            """Record the config."""
            calls.append(("SumoEnv", config))

        def __enter__(self) -> "FakeSumoEnv":
            """Return itself."""
            return self

        def __exit__(self, *exc: object) -> None:
            """Record the close."""
            calls.append(("close", None))

    def fake_build_network(out_dir: Path, config: NetworkConfig) -> Path:
        """Record the network build."""
        calls.append(("build_network", (Path(out_dir), config)))
        return Path(out_dir) / "crossing.net.xml"

    def fake_generate_batch(
        n_cars: int, seed: int, arrival_rate: float, *, two_way: bool
    ) -> list[str]:
        """Record the batch generation."""
        calls.append(("generate_batch", (n_cars, seed, arrival_rate, two_way)))
        return ["cars"]

    def fake_write_routes(vehicles: list[str], path: Path, *, two_way: bool) -> Path:
        """Record the routes file."""
        calls.append(("write_routes", (vehicles, Path(path), two_way)))
        return Path(path)

    def fake_write_sumocfg(net: Path, rou: Path, path: Path) -> Path:
        """Record the sumocfg file."""
        calls.append(("write_sumocfg", (Path(net), Path(rou), Path(path))))
        return Path(path)

    def fake_run_controller(env: FakeSumoEnv, config: ControllerConfig) -> SimpleNamespace:
        """Record the controller call."""
        calls.append(("run_controller", config))
        return result

    def fake_run_baseline(env: FakeSumoEnv, **kwargs: Any) -> SimpleNamespace:
        """Record the baseline call."""
        calls.append(("run_baseline", kwargs))
        return result

    def fake_save_run_logs(res: SimpleNamespace, out_dir: str) -> dict[str, Path]:
        """Record the log saving."""
        calls.append(("save_run_logs", (res, out_dir)))
        return {}

    monkeypatch.setattr(runner, "SumoEnv", FakeSumoEnv)
    monkeypatch.setattr(runner, "build_network", fake_build_network)
    monkeypatch.setattr(runner, "generate_batch", fake_generate_batch)
    monkeypatch.setattr(runner, "write_routes", fake_write_routes)
    monkeypatch.setattr(runner, "write_sumocfg", fake_write_sumocfg)
    monkeypatch.setattr(runner, "run_controller", fake_run_controller)
    monkeypatch.setattr(runner, "run_baseline", fake_run_baseline)
    monkeypatch.setattr(runner, "save_run_logs", fake_save_run_logs)
    calls.append(("result", result))
    return calls


def test_run_one_unknown_method_raises_before_building(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: an unknown method raises ValueError naming method, before anything is built.

    T48: so does "seq2seq" on two intersections, where it is not supported.
    """
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    with pytest.raises(ValueError, match="method"):
        runner.run_one("random", seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0)
    with pytest.raises(ValueError, match="^method "):
        runner.run_two_intersections(
            "seq2seq", seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0
        )
    assert [name for name, _ in calls] == ["result"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("method", "junction_type", "disable_row", "two_way"),
    [
        ("fcfs", "priority", True, False),
        ("ga", "priority", True, False),
        ("hybrid", "priority", True, False),
        ("traffic_lights", "traffic_light", False, False),
        ("ga", "priority", True, True),
    ],
)
def test_run_one_mocked_builds_scenario_runs_method_and_saves_logs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    method: str,
    junction_type: str,
    disable_row: bool,
    two_way: bool,
) -> None:
    """AC2, T37 AC1: run_one builds sumo/runs/<run_id>/, runs the method, passes two_way on."""
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    result = calls.pop(0)[1]

    returned = runner.run_one(
        method, seed=3, arrival_rate=0.2, crossing_time=1.75, switch_time=0.65, two_way=two_way
    )

    run_id = f"{'two_way-' if two_way else ''}{method}-r0.2-n60-ct1.75-st0.65-s3"
    scenario = Path("sumo") / "runs" / run_id
    cfg = scenario / "crossing.sumocfg"
    rou = scenario / "crossing.rou.xml"
    net = scenario / "crossing.net.xml"
    if method == "traffic_lights":
        run_call = ("run_baseline", {"seed": 3, "arrival_rate": 0.2, "run_id": run_id})
    else:
        run_call = (
            "run_controller",
            ControllerConfig(
                method=method,
                switch_time=0.65,
                seed=3,
                arrival_rate=0.2,
                run_id=run_id,
                record_snapshots=False,
                two_way=two_way,
            ),
        )
    assert calls == [
        ("build_network", (scenario, NetworkConfig(junction_type=junction_type, two_way=two_way))),
        ("generate_batch", (60, 3, 0.2, two_way)),
        ("write_routes", (["cars"], rou, two_way)),
        ("write_sumocfg", (net, rou, cfg)),
        (
            "SumoEnv",
            SumoEnvConfig(
                sumocfg=cfg,
                gui=False,
                crossing_time=1.75,
                disable_right_of_way=disable_row,
                seed=3,
                two_way=two_way,
            ),
        ),
        run_call,
        ("close", None),
        ("save_run_logs", (result, "sumo_output")),
    ]
    assert returned is result


def test_run_one_mocked_passes_n_cars_and_gui(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Edge case: n_cars reaches generate_batch and gui reaches SumoEnvConfig."""
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    runner.run_one(
        "fcfs", seed=1, arrival_rate=0.1, crossing_time=2.0, switch_time=1.0, n_cars=7, gui=True
    )
    by_name = dict(calls)
    assert by_name["generate_batch"] == (7, 1, 0.1, False)
    assert by_name["SumoEnv"].gui is True
    assert by_name["run_controller"].run_id == "fcfs-r0.1-n7-ct2-st1-s1"


@pytest.mark.parametrize(
    ("method", "model_path"),
    [("seq2seq", None), ("ga", "models/v1"), ("traffic_lights", Path("models/v1"))],
)
def test_run_one_invalid_model_path_raises_before_building(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str, model_path: str | Path | None
) -> None:
    """T48 AC1: seq2seq without a model, or another method with one, raises before building."""
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    with pytest.raises(ValueError, match="^model_path "):
        runner.run_one(method, 0, 0.2, 2.0, 1.0, model_path=model_path)
    assert [name for name, _ in calls] == ["result"]
    assert list(tmp_path.iterdir()) == []


def test_importing_runner_never_imports_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """T48 AC1: a fresh import of aim.runner, and of all it imports, never asks for torch."""
    attempts: list[str] = []

    class TorchBlocker(importlib.abc.MetaPathFinder):
        """Records, then refuses, every import of ``torch``."""

        def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
            """Refuse ``torch`` and leave every other module to the usual finders."""
            if fullname.partition(".")[0] == "torch":
                attempts.append(fullname)
                raise ImportError(f"import of {fullname!r} blocked by the test")

    for name in list(sys.modules):
        if name.partition(".")[0] in ("aim", "torch"):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [TorchBlocker(), *sys.meta_path])

    assert importlib.import_module("aim.runner") is not runner
    assert attempts == []


def test_run_one_seq2seq_uses_the_id_of_the_loaded_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T48 AC2: the predictor and its model_id, not the file name, reach run_id and the config."""
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    predictor = Mock(model_id="v1")
    load = Mock(return_value=predictor)
    # A fake module, so that the test does not need PyTorch.
    fake_module = SimpleNamespace(load_seq2seq_predictor=load)
    monkeypatch.setitem(sys.modules, "aim.seq2seq", fake_module)

    runner.run_one("seq2seq", 3, 0.2, 2.0, 1.0, two_way=True, model_path="models/v1/weights.pt")

    load.assert_called_once_with("models/v1/weights.pt")
    run_id = "two_way-seq2seq-v1-r0.2-n60-ct2-st1-s3"
    by_name = dict(calls)
    assert by_name["build_network"][0] == Path("sumo") / "runs" / run_id
    assert by_name["run_controller"] == ControllerConfig(
        method="seq2seq",
        switch_time=1.0,
        seed=3,
        arrival_rate=0.2,
        run_id=run_id,
        two_way=True,
        seq2seq_predictor=predictor,
        seq2seq_model_id="v1",
    )


def _patch_script(monkeypatch: pytest.MonkeyPatch, script: ModuleType) -> list[dict[str, Any]]:
    """Replace ``run_one`` in the script with a fake that records its arguments."""
    calls: list[dict[str, Any]] = []

    def fake_run_one(method: str, **kwargs: Any) -> SimpleNamespace:
        """Record the call and return a fake result."""
        calls.append({"method": method, **kwargs})
        run_id = f"{method}-r{kwargs['arrival_rate']}-s{kwargs['seed']}"
        return SimpleNamespace(
            run_id=run_id, duration_s=212.4, steps_run=2124, collisions=0, teleports=0
        )

    monkeypatch.setattr(script, "run_one", fake_run_one)
    return calls


def test_main_placeholder_values_calls_run_one_and_prints_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC3: --placeholder-values uses the defaults, prints the summary and returns 0."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)

    def no_calibration(path: Path) -> None:
        """Fail if the calibration file is read."""
        raise AssertionError("load_calibration must not be called")

    monkeypatch.setattr(script, "load_calibration", no_calibration)

    assert script.main(["--method", "ga", "--seed", "3", "--placeholder-values"]) == 0
    assert calls == [
        {
            "method": "ga",
            "seed": 3,
            "arrival_rate": 0.2,
            "crossing_time": DEFAULT_CROSSING_TIME,
            "switch_time": SWITCH_TIME,
            "n_cars": 60,
            "gui": False,
            "two_way": False,
            "record_snapshots": False,
            "model_path": None,
        }
    ]
    out = capsys.readouterr().out
    assert "ga-r0.2-s3" in out
    values_line = next(line for line in out.splitlines() if line.startswith("values:"))
    assert "(placeholders)" in values_line
    assert str(DEFAULT_CROSSING_TIME) in values_line and str(SWITCH_TIME) in values_line
    assert "collisions:    0" in out and "teleports: 0" in out
    assert "sumo_output/ga-r0.2-s3/" in out


@pytest.mark.parametrize(
    ("option", "path", "two_way"),
    [
        ([], "results/calibration.json", False),
        (["--two-way"], "results/calibration_two_way.json", True),
    ],
)
def test_main_reads_calibration_file_by_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    option: list[str],
    path: str,
    two_way: bool,
) -> None:
    """AC3, T37 AC2: the values come from the calibration file of the chosen network."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)
    # Only the expected file exists: reading another one is a KeyError.
    files = {Path(path): {"crossing_time": 1.75, "switch_time": 0.65}}
    monkeypatch.setattr(script, "load_calibration", lambda asked: files[asked])

    argv = ["--method", "traffic_lights", "--seed", "3", "--n-cars", "20", "--gui", *option]
    assert script.main(argv) == 0
    assert calls[0]["crossing_time"] == 1.75
    assert calls[0]["switch_time"] == 0.65
    assert calls[0]["n_cars"] == 20 and calls[0]["gui"] is True
    assert calls[0]["two_way"] is two_way
    out = capsys.readouterr().out
    assert f"two_way: {'yes' if two_way else 'no'}\n" in out
    values_line = next(line for line in out.splitlines() if line.startswith("values:"))
    assert f"({path})" in values_line
    assert "1.75" in values_line and "0.65" in values_line


def test_main_missing_calibration_stops_with_its_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC3: a missing calibration file stops with the load_calibration message."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)
    with pytest.raises(SystemExit) as info:
        script.main(["--method", "fcfs"])
    assert "python scripts/calibrate.py" in str(info.value.code)
    assert "calibration.json" in str(info.value.code)
    assert calls == []


@pytest.mark.parametrize(
    "argv", [["--seed", "3"], ["--method", "random"], ["--method", "brute_force"]]
)
def test_main_method_is_required_and_restricted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> None:
    """AC3: --method is required and accepts only the five methods."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)
    with pytest.raises(SystemExit) as info:
        script.main([*argv, "--placeholder-values"])
    assert info.value.code == 2
    assert calls == []


@pytest.mark.parametrize(
    ("method", "bad_value"),
    [
        ("fcfs", 1),
        ("fcfs", 0),
        ("fcfs", None),
        ("ga", "yes"),
        ("hybrid", "true"),
        ("fcfs", 1.0),
        ("traffic_lights", 1),
        ("traffic_lights", True),
    ],
)
def test_run_one_invalid_record_snapshots_raises_before_building(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str, bad_value: object
) -> None:
    """T41 AC1: invalid record_snapshots or traffic_lights+True raises before building."""
    monkeypatch.chdir(tmp_path)
    calls = _patch_runner(monkeypatch)
    with pytest.raises(ValueError, match="record_snapshots"):
        runner.run_one(
            method,
            seed=0,
            arrival_rate=0.2,
            crossing_time=2.0,
            switch_time=1.0,
            record_snapshots=bad_value,  # type: ignore[arg-type]
        )
    assert [name for name, _ in calls] == ["result"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("method", ["fcfs", "ga", "hybrid"])
@pytest.mark.parametrize("two_way", [False, True])
def test_run_one_record_snapshots_forwards_to_controller_without_changing_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, method: str, two_way: bool
) -> None:
    """T41 AC2: controller methods forward record_snapshots and two_way without changing run_id."""
    assert runner.CONTROLLER_METHODS == ("fcfs", "ga", "hybrid", "seq2seq")
    assert runner.RUN_METHODS == ("fcfs", "ga", "hybrid", "seq2seq", "traffic_lights")

    monkeypatch.chdir(tmp_path)
    calls_off = _patch_runner(monkeypatch)
    runner.run_one(
        method,
        seed=4,
        arrival_rate=0.2,
        crossing_time=2.0,
        switch_time=1.0,
        n_cars=15,
        two_way=two_way,
        record_snapshots=False,
    )
    calls_on = _patch_runner(monkeypatch)
    runner.run_one(
        method,
        seed=4,
        arrival_rate=0.2,
        crossing_time=2.0,
        switch_time=1.0,
        n_cars=15,
        two_way=two_way,
        record_snapshots=True,
    )

    by_off = dict(calls_off)
    by_on = dict(calls_on)
    cfg_off: ControllerConfig = by_off["run_controller"]
    cfg_on: ControllerConfig = by_on["run_controller"]
    assert cfg_off.record_snapshots is False
    assert cfg_on.record_snapshots is True
    assert cfg_off.two_way is two_way
    assert cfg_on.two_way is two_way
    assert cfg_on.run_id == cfg_off.run_id
    assert by_on["build_network"][0] == by_off["build_network"][0]


@pytest.mark.parametrize(
    ("extra_args", "expected_record_snapshots", "expected_two_way"),
    [
        ([], False, False),
        (["--record-snapshots"], True, False),
        (["--two-way", "--record-snapshots"], True, True),
    ],
)
def test_main_record_snapshots_flag_forwards_to_run_one(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra_args: list[str],
    expected_record_snapshots: bool,
    expected_two_way: bool,
) -> None:
    """T41 AC3: --record-snapshots forwards record_snapshots=True, else False."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)

    argv = ["--method", "hybrid", "--placeholder-values", *extra_args]
    assert script.main(argv) == 0
    assert len(calls) == 1
    assert calls[0]["record_snapshots"] is expected_record_snapshots
    assert calls[0]["two_way"] is expected_two_way


def test_main_model_path_forwards_to_run_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T48 AC2: --model-path reaches run_one as a Path; with --two-intersections it stops."""
    monkeypatch.chdir(tmp_path)
    script = _load_script()
    calls = _patch_script(monkeypatch, script)

    argv = ["--model-path", "models/v1", "--placeholder-values"]
    assert script.main(["--method", "seq2seq", *argv]) == 0
    assert (calls[0]["method"], calls[0]["model_path"]) == ("seq2seq", Path("models/v1"))

    monkeypatch.setattr(script, "run_two_intersections", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as info:
        script.main(["--method", "ga", "--two-intersections", *argv])
    assert info.value.code == 2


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
@pytest.mark.parametrize("two_way", [False, True])
def test_run_one_real_sumo_four_methods_safe_and_paired(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, two_way: bool
) -> None:
    """AC4, T37 AC3: the four methods run 20 cars safely, write the logs, see the same cars."""
    monkeypatch.chdir(tmp_path)
    cars: dict[str, set[tuple[str, str, str]]] = {}
    for method in ("fcfs", "ga", "hybrid", "traffic_lights"):
        result = runner.run_one(
            method,
            seed=0,
            arrival_rate=0.2,
            crossing_time=DEFAULT_CROSSING_TIME,
            switch_time=SWITCH_TIME,
            n_cars=20,
            two_way=two_way,
        )
        assert result.collisions == 0, method
        assert result.teleports == 0, method
        run_id = f"{'two_way-' if two_way else ''}{method}-r0.2-n20-ct2-st1-s0"
        log_dir = tmp_path / "sumo_output" / run_id
        for name in _LOG_FILES:
            assert (log_dir / name).is_file(), (method, name)
        run = json.loads((log_dir / "run.json").read_text(encoding="utf-8"))
        assert run["method"] == method
        with (log_dir / "vehicles.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 20 and all(row["exit_time"] for row in rows), method
        cars[method] = {(row["id"], row["lane"], row["movement"]) for row in rows}
    assert len(cars["fcfs"]) == 20
    assert all(seen == cars["fcfs"] for seen in cars.values())


@pytest.mark.sumo
@requires_sumo
def test_run_one_real_sumo_seq2seq_is_safe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T48 AC3: a tiny trained model drives 20 two-way cars safely and is named in run.json."""
    # Imported here: the other tests of this file run without PyTorch.
    from aim.seq2seq import Seq2SeqConfig, TrainConfig, save_seq2seq_model, train_seq2seq

    monkeypatch.chdir(tmp_path)
    dataset = build_dataset(24, n_cars_range=(2, 6), two_way=True)
    model = train_seq2seq(dataset, Seq2SeqConfig(hidden_size=16), TrainConfig(epochs=2))
    save_seq2seq_model("models/v1", model)

    result = runner.run_one(
        "seq2seq",
        seed=0,
        arrival_rate=0.2,
        crossing_time=2.0,
        switch_time=1.0,
        n_cars=20,
        two_way=True,
        model_path="models/v1",
    )

    assert (result.collisions, result.teleports) == (0, 0)
    assert len(result.vehicle_log) == 20
    assert all(row.exit_time is not None for row in result.vehicle_log)
    assert {row.solver for row in result.decision_log} == {"seq2seq"}  # never the fallback
    run_path = Path("sumo_output") / "two_way-seq2seq-v1-r0.2-n20-ct2-st1-s0" / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    assert (run["method"], run["seq2seq_model_id"]) == ("seq2seq", "v1")
