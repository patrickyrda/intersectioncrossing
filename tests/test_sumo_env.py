"""Tests for aim.sumo_env constants, config, records and pure helpers (specs/sumo_env.md).

None of these tests needs SUMO or traci.
"""

import dataclasses
import importlib
import importlib.abc
import itertools
import math
import os
import random
import shutil
import sys
from pathlib import Path

import pytest

import aim.sumo_env as sumo_env
from aim.sumo_env import (
    ARRIVAL_STEP,
    DEFAULT_CROSSING_TIME,
    HOLD_DURATION,
    SPEED_MODE_V2I,
    STOP_MARGIN,
    StepInfo,
    SumoEnvConfig,
    SumoError,
    VehicleRecord,
    build_sumo_command,
    estimate_arrival_time,
    find_sumo,
)

CFG = Path("scenarios") / "crossing.sumocfg"
"""A valid ``sumocfg`` path (the file does not need to exist)."""

EXAMPLE_ARGS = {
    "sim_time": 0.5,
    "lane_position": 5.0,
    "lane_length": 195.0,
    "free_flow_speed": 10.0,
}
"""Inputs of car ``L1`` in the spec's worked example (expected arrival: 19.5 s)."""


def make_fake_binary(directory: Path, name: str) -> Path:
    """Create an empty executable file named like the SUMO binary ``name`` on this OS."""
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / (f"{name}.exe" if os.name == "nt" else name)
    binary.write_bytes(b"")
    binary.chmod(0o755)
    return binary


class TraciImportRecorder(importlib.abc.MetaPathFinder):
    """Meta-path finder that records, then refuses, every attempt to import ``traci``."""

    def __init__(self) -> None:
        """Start with no recorded import attempt."""
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        """Record and refuse ``traci`` imports; leave every other import to the next finders."""
        if fullname.partition(".")[0] == "traci":
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by the test")


# --- Constants, error and data structures ------------------------------------


def test_constants_error_and_frozen_dataclasses_match_spec() -> None:
    """AC1: constants, SumoError and the frozen dataclasses' fields and defaults match the spec."""
    assert SPEED_MODE_V2I == 23
    assert DEFAULT_CROSSING_TIME == 2.0
    assert STOP_MARGIN == 1.0
    assert HOLD_DURATION == 1e6
    assert ARRIVAL_STEP == 0.01
    assert issubclass(SumoError, RuntimeError)

    no_default = dataclasses.MISSING
    expected_fields = {
        SumoEnvConfig: [
            ("sumocfg", no_default),
            ("gui", False),
            ("step_length", None),
            ("control_zone_length", None),
            ("crossing_time", 2.0),
            ("stop_margin", 1.0),
            ("disable_right_of_way", True),
            ("seed", None),
            ("extra_args", ()),
        ],
        VehicleRecord: [
            (name, no_default)
            for name in (
                "id",
                "lane",
                "movement",
                "arrival_time",
                "crossing_time",
                "entry_time",
                "exit_time",
            )
        ],
        StepInfo: [
            (name, no_default)
            for name in ("time", "queue_lengths", "collisions", "teleports", "min_expected")
        ],
    }
    for cls, expected in expected_fields.items():
        assert [(f.name, f.default) for f in dataclasses.fields(cls)] == expected

    config = SumoEnvConfig(sumocfg="scenarios/crossing.sumocfg")
    assert isinstance(config.sumocfg, Path)
    assert config.sumocfg == CFG
    record = VehicleRecord("L1", "L", "straight", 19.5, 2.0, None, None)
    info = StepInfo(0.1, {"L": 1, "U": 0}, 0, 0, 3)
    for instance, field in ((config, "gui"), (record, "entry_time"), (info, "time")):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, field, 1.0)


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"sumocfg": ""}, "sumocfg"),
        ({"sumocfg": "   "}, "sumocfg"),
        ({"sumocfg": Path("")}, "sumocfg"),
        ({"sumocfg": None}, "sumocfg"),
        ({"gui": 1}, "gui"),
        ({"gui": "yes"}, "gui"),
        ({"gui": None}, "gui"),
        ({"step_length": 0.0}, "step_length"),
        ({"step_length": -0.1}, "step_length"),
        ({"step_length": math.nan}, "step_length"),
        ({"step_length": math.inf}, "step_length"),
        ({"step_length": True}, "step_length"),
        ({"control_zone_length": 0.0}, "control_zone_length"),
        ({"control_zone_length": -50.0}, "control_zone_length"),
        ({"control_zone_length": math.nan}, "control_zone_length"),
        ({"control_zone_length": math.inf}, "control_zone_length"),
        ({"crossing_time": 0.0}, "crossing_time"),
        ({"crossing_time": -2.0}, "crossing_time"),
        ({"crossing_time": math.nan}, "crossing_time"),
        ({"crossing_time": -math.inf}, "crossing_time"),
        ({"crossing_time": None}, "crossing_time"),
        ({"stop_margin": -0.5}, "stop_margin"),
        ({"stop_margin": math.nan}, "stop_margin"),
        ({"stop_margin": math.inf}, "stop_margin"),
        ({"disable_right_of_way": 0}, "disable_right_of_way"),
        ({"disable_right_of_way": "false"}, "disable_right_of_way"),
        ({"seed": 1.5}, "seed"),
        ({"seed": "42"}, "seed"),
        ({"seed": True}, "seed"),
        ({"extra_args": ["--quit-on-end"]}, "extra_args"),
        ({"extra_args": "--quit-on-end"}, "extra_args"),
        ({"extra_args": ("--seed", 42)}, "extra_args"),
    ],
)
def test_invalid_config_values_raise_value_error_naming_field(
    overrides: dict[str, object], field: str
) -> None:
    """AC2: every invalid SumoEnvConfig value raises ValueError naming the faulty field."""
    with pytest.raises(ValueError, match=field):
        SumoEnvConfig(**{"sumocfg": CFG, **overrides})  # type: ignore[arg-type]


def test_config_accepts_boundary_values_unchanged() -> None:
    """Edge case: zero stop_margin, seed 0 and every optional field set are accepted as given."""
    config = SumoEnvConfig(
        sumocfg=CFG,
        gui=True,
        step_length=0.05,
        control_zone_length=50.0,
        crossing_time=1.5,
        stop_margin=0.0,
        disable_right_of_way=False,
        seed=0,
        extra_args=("--quit-on-end",),
    )
    expected = (CFG, True, 0.05, 50.0, 1.5, 0.0, False, 0, ("--quit-on-end",))
    assert dataclasses.astuple(config) == expected


# --- find_sumo and build_sumo_command ----------------------------------------


@pytest.mark.parametrize(
    ("gui", "name", "other"), [(False, "sumo", "sumo-gui"), (True, "sumo-gui", "sumo")]
)
def test_find_sumo_searches_path_then_sumo_home_bin_else_raises(
    gui: bool, name: str, other: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC3: find_sumo looks up the right name on PATH, then in $SUMO_HOME/bin, else raises."""
    on_path = {name: str(tmp_path / "on_path" / name)}
    looked_up: list[str] = []

    def fake_which(cmd: str, *args: object, **kwargs: object) -> str | None:
        """Record the looked-up name and answer from the fake PATH."""
        looked_up.append(cmd)
        return on_path.get(cmd)

    monkeypatch.setattr(shutil, "which", fake_which)
    sumo_home = tmp_path / "sumo_home"
    in_sumo_home = make_fake_binary(sumo_home / "bin", name)
    make_fake_binary(sumo_home / "bin", other)
    monkeypatch.setenv("SUMO_HOME", str(sumo_home))

    assert find_sumo(gui=gui) == Path(on_path[name])  # PATH comes first
    assert looked_up == [name]
    on_path.clear()
    assert find_sumo(gui=gui) == in_sumo_home  # then $SUMO_HOME/bin

    in_sumo_home.unlink()  # only the other binary is left in $SUMO_HOME/bin
    with pytest.raises(FileNotFoundError) as missing_in_home:
        find_sumo(gui=gui)
    monkeypatch.delenv("SUMO_HOME")
    with pytest.raises(FileNotFoundError) as home_unset:
        find_sumo(gui=gui)
    for message in (str(missing_in_home.value), str(home_unset.value)):
        assert all(part in message for part in (repr(name), "PATH", "SUMO_HOME")), message


@pytest.mark.parametrize(
    ("options", "tail"),
    [
        ({}, []),
        ({"step_length": 0.1}, ["--step-length", "0.1"]),
        ({"seed": 0}, ["--seed", "0"]),
        ({"extra_args": ("--quit-on-end",)}, ["--quit-on-end"]),
        (
            {"gui": True, "step_length": 0.05, "seed": 42, "extra_args": ("--start", "-v")},
            ["--step-length", "0.05", "--seed", "42", "--start", "-v"],
        ),
    ],
)
def test_build_sumo_command_layout_and_binary_resolution(
    options: dict[str, object], tail: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC4: fixed head, --step-length/--seed only if set, extra_args last, else find_sumo binary."""
    config = SumoEnvConfig(sumocfg=CFG, **options)  # type: ignore[arg-type]
    rest = ["-c", str(CFG), "--no-step-log", *tail]
    binary = Path("opt") / "sumo" / "bin" / "sumo"
    assert build_sumo_command(config, binary) == [str(binary), *rest]
    assert build_sumo_command(config, "sumo") == ["sumo", *rest]

    requested: list[bool] = []

    def fake_find_sumo(gui: bool = False) -> Path:
        """Record the requested gui flag and return a fake executable path."""
        requested.append(gui)
        return Path("found") / ("sumo-gui" if gui else "sumo")

    monkeypatch.setattr(sumo_env, "find_sumo", fake_find_sumo)
    command = build_sumo_command(config)
    assert requested == [config.gui]
    assert command == [str(Path("found") / ("sumo-gui" if config.gui else "sumo")), *rest]


# --- estimate_arrival_time ---------------------------------------------------


def test_estimate_arrival_time_worked_example_and_bounds() -> None:
    """AC5: worked example, never before sim_time, at least prev + ARRIVAL_STEP along a lane."""
    assert estimate_arrival_time(**EXAMPLE_ARGS) == 19.5
    clamped = estimate_arrival_time(1.5, 20.0, 195.0, 10.0, prev_arrival_time=19.5)  # raw 19.0
    assert clamped == pytest.approx(19.51)
    assert clamped == 19.5 + ARRIVAL_STEP
    later = estimate_arrival_time(1.1, 5.0, 195.0, 10.0, prev_arrival_time=19.5)  # raw 20.1
    assert later == pytest.approx(20.1)
    assert estimate_arrival_time(3.0, 197.0, 195.0, 10.0) == 3.0  # past the lane end

    rng = random.Random(15)
    for _ in range(300):
        lane_length = rng.uniform(1.0, 300.0)
        sim_time = rng.uniform(0.0, 100.0)
        lane_position = rng.uniform(0.0, 1.2 * lane_length)  # sometimes past the lane end
        prev = rng.choice([None, rng.uniform(0.0, 150.0)])
        arrival = estimate_arrival_time(
            sim_time, lane_position, lane_length, rng.uniform(0.5, 20.0), prev
        )
        assert arrival >= sim_time
        if prev is not None:
            assert arrival >= prev + ARRIVAL_STEP

    arrivals: list[float] = []
    for _ in range(10):  # one lane, cars seen front to back, all with the same raw estimate
        previous = arrivals[-1] if arrivals else None
        arrivals.append(estimate_arrival_time(2.0, 100.0, 195.0, 10.0, previous))
    assert all(behind > ahead for ahead, behind in itertools.pairwise(arrivals))


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("sim_time", -0.1),
        ("sim_time", math.nan),
        ("sim_time", math.inf),
        ("lane_position", -1.0),
        ("lane_position", math.nan),
        ("lane_position", math.inf),
        ("lane_length", 0.0),
        ("lane_length", -195.0),
        ("lane_length", math.nan),
        ("lane_length", math.inf),
        ("free_flow_speed", 0.0),
        ("free_flow_speed", -10.0),
        ("free_flow_speed", math.nan),
        ("free_flow_speed", -math.inf),
        ("prev_arrival_time", -0.01),
        ("prev_arrival_time", math.nan),
        ("prev_arrival_time", math.inf),
    ],
)
def test_estimate_arrival_time_invalid_input_raises_value_error_naming_it(
    param: str, value: float
) -> None:
    """AC5 (errors): a non-finite or out-of-range input raises ValueError naming the parameter."""
    with pytest.raises(ValueError, match=param):
        estimate_arrival_time(**{**EXAMPLE_ARGS, param: value})


# --- Import without traci ----------------------------------------------------


def test_importing_sumo_env_does_not_import_traci(monkeypatch: pytest.MonkeyPatch) -> None:
    """AC6: a fresh import of aim.sumo_env never tries to import traci."""
    recorder = TraciImportRecorder()
    traci_modules = [name for name in sys.modules if name.partition(".")[0] == "traci"]
    for name in traci_modules:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    monkeypatch.delitem(sys.modules, "aim.sumo_env")
    monkeypatch.delattr("aim.sumo_env")  # restored with sys.modules after the test

    fresh = importlib.import_module("aim.sumo_env")

    assert fresh is not sumo_env
    assert recorder.attempts == []
