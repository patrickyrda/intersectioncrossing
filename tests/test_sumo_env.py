"""Tests for aim.sumo_env (specs/sumo_env.md).

Constants, config, records, pure helpers and ``SumoEnv`` with a mocked TraCI need neither
SUMO nor traci; the ``@pytest.mark.sumo`` tests run ``SumoEnv`` on real SUMO scenarios.
"""

import dataclasses
import functools
import importlib
import importlib.abc
import importlib.util
import itertools
import math
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import aim.sumo_env as sumo_env
from aim import model
from aim.generator import generate_batch
from aim.model import STAGE1_LANES, Vehicle
from aim.sumo_env import (
    ARRIVAL_STEP,
    DEFAULT_CROSSING_TIME,
    HOLD_DURATION,
    SPEED_MODE_V2I,
    STOP_MARGIN,
    StepInfo,
    SumoEnv,
    SumoEnvConfig,
    SumoError,
    VehicleRecord,
    build_sumo_command,
    estimate_arrival_time,
    find_sumo,
)
from aim.sumo_network import (
    EXIT_EDGES,
    INCOMING_EDGES,
    MAX_SPEED,
    STEP_LENGTH,
    NetworkConfig,
    VehicleTypeConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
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


def test_sumo_env_reads_stage1_lanes_from_model() -> None:
    """T24 AC1: sumo_env uses the model's STAGE1_LANES and LANES."""
    assert sumo_env.LANES is model.LANES
    assert sumo_env.STAGE1_LANES is model.STAGE1_LANES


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
            ("two_way", False),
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
    info = StepInfo(0.1, dict.fromkeys(STAGE1_LANES, 0), 0, 0, 3)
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
    """Edge case: zero stop_margin, seed 0 and every optional field but two_way set are kept."""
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
    expected = (CFG, True, 0.05, 50.0, 1.5, 0.0, False, 0, ("--quit-on-end",), False)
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


def test_estimate_arrival_time_adds_the_braking_time_of_a_turn() -> None:
    """T34 AC1: a turn adds its braking time, unless the car is already slower than it."""
    turning = estimate_arrival_time(**EXAMPLE_ARGS, turn_speed=6.0, decel=4.5)
    assert turning == pytest.approx(19.678, abs=5e-4)
    assert estimate_arrival_time(**EXAMPLE_ARGS, turn_speed=12.0, decel=4.5) == 19.5
    with pytest.raises(ValueError, match="decel"):
        estimate_arrival_time(**EXAMPLE_ARGS, turn_speed=6.0)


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


# --- SumoEnv with a mocked TraCI ---------------------------------------------

LANE_LENGTH = 195.0
"""Length (m) of every incoming lane of the mocked network (worked example)."""

LANE_MAX_SPEED = 10.0
"""Speed limit (m/s) of every incoming lane of the mocked network (worked example)."""

ARRIVALS = {"L1": 19.5, "L2": 19.51, "U1": 20.1, "U2": 20.75, "L3": 21.5, "U3": 41.0}
"""Frozen arrival estimates (s) of the cars of ``worked_example_frames()``."""

CONTROL_CALLS = ("vehicle.setStop", "vehicle.resume", "vehicle.setSpeed")
"""TraCI commands sent by hold_vehicle, release_vehicle and set_vehicle_speed."""


class FakeTraCIException(Exception):
    """Stand-in for ``traci.exceptions.TraCIException``."""


class FakeFatalTraCIError(Exception):
    """Stand-in for ``traci.exceptions.FatalTraCIError``."""


@dataclasses.dataclass
class Frame:
    """State of the mocked simulation after one ``simulationStep()``.

    ``vehicles`` maps a vehicle ID to ``(road ID, lane position in m)``; ``halting`` maps a
    lane label to the halted cars on its incoming lane.
    """

    time: float
    vehicles: dict[str, tuple[str, float]] = dataclasses.field(default_factory=dict)
    stopped: frozenset[str] = frozenset()
    halting: dict[str, int] = dataclasses.field(default_factory=dict)
    collisions: int = 0
    teleports: int = 0
    min_expected: int = 1


class FakeDomain:
    """A TraCI domain (``lane``, ``vehicle`` or ``simulation``) of a ``FakeConnection``."""

    def __init__(self, conn: "FakeConnection", name: str) -> None:
        """Bind the domain ``name`` to ``conn``."""
        self._conn = conn
        self._name = name

    def __getattr__(self, method: str) -> Callable[..., object]:
        """Return the TraCI function ``method`` of this domain, answered by the connection."""
        return functools.partial(self._conn.call, f"{self._name}.{method}")


class FakeConnection:
    """Mocked TraCI connection: replays one frame per ``simulationStep()`` and logs calls.

    ``failures`` maps a call name (``"vehicle.setStop"``), or a call name and its first
    argument (``"vehicle.setStop:L2"``), to the exception that call raises.
    """

    def __init__(
        self,
        frames: list[Frame],
        max_speeds: dict[str, float] | None = None,
        lengths: dict[str, float] | None = None,
    ) -> None:
        """Start before the first frame; cars default to 13.89 m/s and 5 m."""
        self.frames = frames
        self.index = -1
        self.max_speeds = max_speeds or {}
        self.lengths = lengths or {}
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.failures: dict[str, Exception] = {}
        self.crashed = False
        self.close_calls = 0
        self.lane = FakeDomain(self, "lane")
        self.vehicle = FakeDomain(self, "vehicle")
        self.simulation = FakeDomain(self, "simulation")

    def call(self, name: str, *args: object, **kwargs: object) -> object:
        """Log a call, raise the failure armed for it, else answer it like SUMO would."""
        self.calls.append((name, args, kwargs))
        for key in (name, f"{name}:{args[0]}" if args else name):
            if key in self.failures:
                self.crashed |= isinstance(self.failures[key], FakeFatalTraCIError)
                raise self.failures[key]
        handler = getattr(self, "on_" + name.replace(".", "_"), None)
        if handler is not None:
            return handler(*args, **kwargs)
        if name.startswith("vehicle.set") or name == "vehicle.resume":
            self.state(str(args[0]))  # a command: accepted for any car of the frame
            return None
        raise AttributeError(f"the fake TraCI does not implement {name}")

    def controls(self, since: int = 0) -> list[tuple[str, tuple[object, ...], dict[str, object]]]:
        """Return the control commands (CONTROL_CALLS) logged from call number ``since`` on."""
        return [call for call in self.calls[since:] if call[0] in CONTROL_CALLS]

    @property
    def frame(self) -> Frame:
        """The current frame (an empty one at time 0 before the first step)."""
        return self.frames[self.index] if self.index >= 0 else Frame(time=0.0)

    def state(self, veh_id: str) -> tuple[str, float]:
        """Return ``(road ID, lane position)`` of a car; an unknown car raises like TraCI."""
        if veh_id not in self.frame.vehicles:
            raise FakeTraCIException(f"Vehicle '{veh_id}' is not known")
        return self.frame.vehicles[veh_id]

    def simulationStep(self) -> None:
        """TraCI ``simulationStep``: move to the next frame."""
        self.call("simulationStep")

    def close(self) -> None:
        """TraCI ``close``: fails with FatalTraCIError once SUMO has crashed."""
        self.call("close")

    def on_simulationStep(self) -> None:
        """Move to the next frame."""
        self.index += 1

    def on_close(self) -> None:
        """Count the close; fail like TraCI if SUMO is already gone."""
        self.close_calls += 1
        if self.crashed:
            raise FakeFatalTraCIError("Connection already closed.")

    def on_lane_getLength(self, lane_id: str) -> float:
        """Every incoming lane is LANE_LENGTH long."""
        return LANE_LENGTH

    def on_lane_getMaxSpeed(self, lane_id: str) -> float:
        """Every incoming lane is limited to LANE_MAX_SPEED."""
        return LANE_MAX_SPEED

    def on_lane_getLastStepVehicleIDs(self, lane_id: str) -> tuple[str, ...]:
        """Cars on the lane from back to front (increasing position), as SUMO lists them."""
        vehicles = self.frame.vehicles.items()
        on_lane = [(pos, veh) for veh, (road, pos) in vehicles if f"{road}_0" == lane_id]
        return tuple(veh for _, veh in sorted(on_lane))

    def on_lane_getLastStepHaltingNumber(self, lane_id: str) -> int:
        """Halted cars of the frame on that incoming lane."""
        lane = next(label for label, edge in INCOMING_EDGES.items() if f"{edge}_0" == lane_id)
        return self.frame.halting.get(lane, 0)

    def on_vehicle_getRoadID(self, veh_id: str) -> str:
        """Road of the car in the current frame."""
        return self.state(veh_id)[0]

    def on_vehicle_getLanePosition(self, veh_id: str) -> float:
        """Lane position of the car in the current frame."""
        return self.state(veh_id)[1]

    def on_vehicle_getMaxSpeed(self, veh_id: str) -> float:
        """Maximum speed of the car (13.89 m/s unless set in ``max_speeds``)."""
        return self.max_speeds.get(veh_id, 13.89)

    def on_vehicle_getLength(self, veh_id: str) -> float:
        """Length of the car (5 m unless set in ``lengths``)."""
        return self.lengths.get(veh_id, 5.0)

    def on_vehicle_isStopped(self, veh_id: str) -> bool:
        """Whether the car is stopped in the current frame."""
        self.state(veh_id)
        return veh_id in self.frame.stopped

    def on_simulation_getTime(self) -> float:
        """Time of the current frame."""
        return self.frame.time

    def on_simulation_getCollisions(self) -> list[object]:
        """One placeholder collision object per collision of the frame."""
        return [object() for _ in range(self.frame.collisions)]

    def on_simulation_getStartingTeleportNumber(self) -> int:
        """Teleports started during the frame."""
        return self.frame.teleports

    def on_simulation_getMinExpectedNumber(self) -> int:
        """Vehicles still expected in the network."""
        return self.frame.min_expected


class FakeTraci:
    """Mocked ``traci`` module: ``start()`` registers the FakeConnection under its label."""

    def __init__(self, conn: FakeConnection) -> None:
        """Wrap ``conn``; nothing is started yet."""
        self.conn = conn
        self.exceptions = SimpleNamespace(
            TraCIException=FakeTraCIException, FatalTraCIError=FakeFatalTraCIError
        )
        self.start_calls: list[tuple[list[str], str]] = []
        self.start_error: Exception | None = None
        self.labels: set[str] = set()

    def start(self, cmd: list[str], label: str = "default", **kwargs: object) -> None:
        """Record the command and label; raise ``start_error`` if one is armed."""
        self.start_calls.append((list(cmd), label))
        if self.start_error is not None:
            raise self.start_error
        self.labels.add(label)

    def getConnection(self, label: str = "default") -> FakeConnection:
        """Return the connection started under ``label``; an unknown label raises like TraCI."""
        if label not in self.labels:
            raise FakeTraCIException(f"connection '{label}' is not known")
        return self.conn


def make_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frames: list[Frame],
    max_speeds: dict[str, float] | None = None,
    lengths: dict[str, float] | None = None,
    **options: object,
) -> tuple[SumoEnv, FakeTraci]:
    """Install a mocked traci replaying ``frames``; return an unstarted SumoEnv and the fake."""
    sumocfg = tmp_path / "crossing.sumocfg"
    sumocfg.write_text("<configuration/>\n", encoding="utf-8")
    fake = FakeTraci(FakeConnection(frames, max_speeds, lengths))
    monkeypatch.setitem(sys.modules, "traci", fake)
    monkeypatch.setattr(sumo_env, "find_sumo", lambda gui=False: Path("sumo"))
    return SumoEnv(SumoEnvConfig(sumocfg=sumocfg, **options)), fake  # type: ignore[arg-type]


def worked_example_frames() -> list[Frame]:
    """Worked example of the spec, plus two cars seen together on U and cars lost on the way.

    U3 is slower (5 m/s) and U1 shorter (4 m); L2 leaves the network from inside J; L3, U2
    and U3 leave it without ever entering J.
    """
    return [
        Frame(0.5, {"L1": ("L_in", 5.0)}, min_expected=6),
        Frame(1.1, {"L1": ("L_in", 11.0), "U1": ("U_in", 5.0)}, min_expected=6),
        Frame(
            1.5,
            {"L1": ("L_in", 25.0), "L2": ("L_in", 20.0), "U1": ("U_in", 9.0)},
            min_expected=6,
        ),
        Frame(
            2.0,
            {
                **{"L1": ("L_in", 30.0), "L2": ("L_in", 25.0), "L3": ("L_in", 0.0)},
                **{"U1": ("U_in", 14.0), "U2": ("U_in", 7.5), "U3": ("U_in", 0.0)},
            },
            min_expected=6,
        ),
        Frame(
            22.0,
            {
                **{"L1": ("L_in", 194.0), "L2": ("L_in", 186.5), "L3": ("L_in", 179.0)},
                **{"U1": ("U_in", 150.0), "U2": ("U_in", 145.0), "U3": ("U_in", 100.0)},
            },
            stopped=frozenset({"L1"}),
            halting={"L": 2},
            min_expected=6,
        ),
        Frame(
            23.0,
            {
                **{"L1": (":J_0", 0.5), "L2": ("L_in", 190.0), "L3": ("L_in", 183.0)},
                **{"U1": ("U_out", 2.0), "U2": ("U_in", 150.0), "U3": ("U_in", 110.0)},
            },
            collisions=1,
            min_expected=6,
        ),
        Frame(
            24.3,
            {
                **{"L1": ("L_out", 4.0), "L2": (":J_0", 1.0), "L3": ("L_in", 186.0)},
                **{"U1": ("U_out", 4.5), "U2": ("U_in", 160.0), "U3": ("U_in", 120.0)},
            },
            halting={"U": 1},
            teleports=2,
            min_expected=6,
        ),
        Frame(
            24.4,
            {
                **{"L1": ("L_out", 5.2), "L3": ("L_in", 188.0)},
                **{"U1": ("U_out", 5.9), "U2": ("U_in", 161.0)},
            },
            min_expected=3,
        ),
        Frame(30.0, {}, min_expected=0),
    ]


def test_lifecycle_context_manager_and_start_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: with-block starts and always closes; start() errors: running, file, margin, TraCI."""
    env, fake = make_env(monkeypatch, tmp_path, worked_example_frames())
    sumocfg = tmp_path / "crossing.sumocfg"

    with pytest.raises(KeyError, match="boom"), env as entered:
        assert entered is env and env.is_running
        assert env.lane_lengths == dict.fromkeys(STAGE1_LANES, LANE_LENGTH)
        with pytest.raises(SumoError):
            env.start()  # already running
        raise KeyError("boom")  # not suppressed by __exit__
    assert not env.is_running
    assert fake.conn.close_calls == 1
    assert fake.start_calls[0][0] == ["sumo", "-c", str(sumocfg), "--no-step-log"]

    missing = SumoEnv(SumoEnvConfig(sumocfg=tmp_path / "missing.sumocfg"))
    with pytest.raises(FileNotFoundError):
        missing.start()
    assert not missing.is_running and len(fake.start_calls) == 1  # SUMO never launched

    for margin in (LANE_LENGTH, LANE_LENGTH + 10.0):
        too_long = SumoEnv(SumoEnvConfig(sumocfg=sumocfg, stop_margin=margin))
        closes = fake.conn.close_calls
        with pytest.raises(ValueError, match="stop_margin"):
            too_long.start()
        assert not too_long.is_running and fake.conn.close_calls == closes + 1

    fake.start_error = FakeFatalTraCIError("Could not connect.")
    with pytest.raises(SumoError) as start_failure:
        SumoEnv(SumoEnvConfig(sumocfg=sumocfg)).start()
    assert isinstance(start_failure.value.__cause__, FakeFatalTraCIError)
    fake.start_error = None

    fake.conn.failures["lane.getMaxSpeed"] = FakeTraCIException("lane 'L_in_0' is not known")
    closes = fake.conn.close_calls
    broken = SumoEnv(SumoEnvConfig(sumocfg=sumocfg))
    with pytest.raises(SumoError):
        broken.start()
    assert not broken.is_running and fake.conn.close_calls == closes + 1

    labels = [label for _, label in fake.start_calls]
    assert len(set(labels)) == len(labels)  # one unique TraCI label per instance


NOT_RUNNING_CALLS: dict[str, Callable[[SumoEnv], object]] = {
    "step": lambda env: env.step(),
    "is_done": lambda env: env.is_done(),
    "sim_time": lambda env: env.sim_time,
    "lane_lengths": lambda env: env.lane_lengths,
    "waiting_vehicles": lambda env: env.waiting_vehicles(),
    "junction_vehicles": lambda env: env.junction_vehicles(),
    "hold_vehicle": lambda env: env.hold_vehicle("L1"),
    "release_vehicle": lambda env: env.release_vehicle("L1"),
    "set_vehicle_speed": lambda env: env.set_vehicle_speed("L1", 5.0),
}
"""Every SumoEnv member that requires a running SUMO."""


@pytest.mark.parametrize("call", NOT_RUNNING_CALLS.values(), ids=NOT_RUNNING_CALLS.keys())
def test_calls_before_start_or_after_close_raise_sumo_error(
    call: Callable[[SumoEnv], object], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: members needing SUMO raise SumoError before start() and after close()."""
    env, fake = make_env(monkeypatch, tmp_path, worked_example_frames())
    with pytest.raises(SumoError):
        call(env)
    env.start()
    env.step()
    env.close()
    calls_before = len(fake.conn.calls)
    with pytest.raises(SumoError):
        call(env)
    assert len(fake.conn.calls) == calls_before  # nothing sent to the closed connection


def test_close_is_idempotent_and_cleans_up_after_fatal_error_in_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC1: close() twice is harmless; a FatalTraCIError in step() closes and raises SumoError."""
    env, fake = make_env(monkeypatch, tmp_path, worked_example_frames())
    env.close()  # never started: nothing to do
    assert fake.conn.close_calls == 0
    env.start()
    env.step()
    crash = FakeFatalTraCIError("Connection closed by SUMO.")
    fake.conn.failures["simulationStep"] = crash  # closing the dead connection fails too

    with pytest.raises(SumoError) as error:
        env.step()

    assert error.value.__cause__ is crash
    assert not env.is_running and fake.conn.close_calls == 1
    env.close()
    env.close()
    assert fake.conn.close_calls == 1
    assert [r.id for r in env.vehicle_records()] == ["L1"]
    assert env.queue_records() == [(0.5, lane, 0) for lane in STAGE1_LANES]
    env.start()  # a crashed environment can be started again, with fresh tracking state
    assert env.is_running and env.vehicle_records() == [] and env.queue_records() == []


@pytest.mark.parametrize(
    ("disable_right_of_way", "zone", "waiting_at_22", "waiting_at_23"),
    [
        (True, None, ["L1", "L2", "U1", "U2", "L3", "U3"], ["L2", "U2", "L3", "U3"]),
        (False, 50.0, ["L1", "L2", "U1", "U2", "L3"], ["L2", "U2", "L3"]),
    ],
    ids=["v2i_speed_mode_whole_lane", "sumo_right_of_way_50m_zone"],
)
def test_stepping_worked_example_tracks_arrivals_junction_queues_and_counters(
    disable_right_of_way: bool,
    zone: float | None,
    waiting_at_22: list[str],
    waiting_at_23: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """AC2: detection order, speed mode, frozen arrivals, zone filter, J entry/exit and logs."""
    env, fake = make_env(
        monkeypatch,
        tmp_path,
        worked_example_frames(),
        max_speeds={"U3": 5.0},
        lengths={"U1": 4.0},
        crossing_time=1.5,
        disable_right_of_way=disable_right_of_way,
        control_zone_length=zone,
    )
    infos: list[StepInfo] = []
    inside: list[list[str]] = []
    waiting: dict[float, list[Vehicle]] = {}
    with env:
        while not env.is_done():
            infos.append(env.step())
            inside.append(env.junction_vehicles())
            waiting[env.sim_time] = env.waiting_vehicles()
            if env.sim_time == 2.0:
                assert env.hold_vehicle("L1")
            elif env.sim_time == 22.0:
                env.release_vehicle("L1")  # L1 is stopped: resumed
    assert not env.is_running

    detected = ["L1", "U1", "L2", "L3", "U2", "U3"]  # front to back within each step
    modes = [args for name, args, _ in fake.conn.calls if name == "vehicle.setSpeedMode"]
    assert modes == ([(veh, SPEED_MODE_V2I) for veh in detected] if disable_right_of_way else [])
    hold = {"pos": LANE_LENGTH - STOP_MARGIN, "laneIndex": 0, "duration": HOLD_DURATION}
    assert fake.conn.controls() == [
        ("vehicle.setStop", ("L1", "L_in"), hold),
        ("vehicle.resume", ("L1",), {}),
        ("vehicle.setSpeed", ("L1", -1.0), {}),
    ]

    assert [v.id for v in waiting[0.5]] == (["L1"] if zone is None else [])
    assert [v.id for v in waiting[22.0]] == waiting_at_22  # sorted by (arrival_time, id)
    assert [v.id for v in waiting[23.0]] == waiting_at_23  # L1 has entered J
    assert infos[4].queue_lengths["L"] >= 1  # L1 held and stopped at 22.0
    for vehicles in waiting.values():  # arrival_time frozen at detection (L1: 19.5, not 22.1)
        for vehicle in vehicles:
            assert (vehicle.lane, vehicle.movement, vehicle.crossing_time) == (
                vehicle.id[0],
                "straight",
                1.5,
            )
            assert vehicle.arrival_time == pytest.approx(ARRIVALS[vehicle.id], abs=1e-9)

    records = env.vehicle_records()  # still readable after close()
    by_id = {r.id: r for r in records}
    assert by_id["L2"].arrival_time == pytest.approx(19.5 + ARRIVAL_STEP, abs=1e-9)  # clamped
    for lane_order in (("L1", "L2", "L3"), ("U1", "U2", "U3")):
        arrivals = [by_id[veh].arrival_time for veh in lane_order]
        assert all(behind > ahead for ahead, behind in itertools.pairwise(arrivals))
    fields = [(r.id, r.lane, r.movement, r.crossing_time) for r in records]
    entry_exit = [(r.entry_time, r.exit_time) for r in records]
    assert [(*f, *t) for f, t in zip(fields, entry_exit, strict=True)] == [
        ("L1", "L", "straight", 1.5, 23.0, 24.4),  # exits once 5.2 m >= 5 m into L_out
        ("L2", "L", "straight", 1.5, 24.3, 24.4),  # left the network from inside J
        ("U1", "U", "straight", 1.5, 23.0, 24.3),  # seen on U_out first; 4.5 m >= its 4 m
        ("U2", "U", "straight", 1.5, None, None),
        ("L3", "L", "straight", 1.5, None, None),
        ("U3", "U", "straight", 1.5, None, None),
    ]
    assert [r.arrival_time for r in records] == pytest.approx(
        [ARRIVALS[r.id] for r in records], abs=1e-9
    )
    assert inside == [[], [], [], [], [], ["L1", "U1"], ["L1", "L2"], [], []]

    times = [0.5, 1.1, 1.5, 2.0, 22.0, 23.0, 24.3, 24.4, 30.0]
    halting = [(0, 0)] * 4 + [(2, 0), (0, 0), (0, 1), (0, 0), (0, 0)]
    collisions = [0, 0, 0, 0, 0, 1, 0, 0, 0]
    teleports = [0, 0, 0, 0, 0, 0, 2, 0, 0]
    min_expected = [6] * 7 + [3, 0]
    assert infos == [
        StepInfo(t, dict(zip(STAGE1_LANES, counts, strict=True)), c, tp, m)
        for t, counts, c, tp, m in zip(
            times, halting, collisions, teleports, min_expected, strict=True
        )
    ]
    assert env.queue_records() == [
        (t, lane, n)
        for t, counts in zip(times, halting, strict=True)
        for lane, n in zip(STAGE1_LANES, counts, strict=True)
    ]
    assert (env.total_collisions, env.total_teleports) == (1, 2)


def test_env_reads_only_the_lanes_of_stage1_lanes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T24 AC4: with STAGE1_LANES = ("L",), lengths, queues, logs and cars cover only lane L."""
    monkeypatch.setattr(sumo_env, "STAGE1_LANES", ("L",))
    frames = worked_example_frames()[:5]  # L and U cars on both incoming lanes, 2 halted on L
    env, fake = make_env(monkeypatch, tmp_path, frames)

    with env:
        assert env.lane_lengths == {"L": LANE_LENGTH}
        queues = [env.step().queue_lengths for _ in frames]
        assert [v.id for v in env.waiting_vehicles()] == ["L1", "L2", "L3"]

    assert queues == [{"L": 0}] * 4 + [{"L": 2}]
    assert env.queue_records() == [(f.time, "L", f.halting.get("L", 0)) for f in frames]
    assert [r.id for r in env.vehicle_records()] == ["L1", "L2", "L3"]
    lane_ids = {args[0] for name, args, _ in fake.conn.calls if name.startswith("lane.")}
    assert lane_ids == {"L_in_0"}  # the U lane is never queried


def test_hold_release_and_set_speed_send_the_right_traci_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC3: hold is idempotent and refuses lost cars; release resumes or cancels; speed rules."""
    frames = [
        Frame(
            0.5,
            {
                **{"L1": ("L_in", 30.0), "L2": ("L_in", 5.0)},
                **{"U1": ("U_in", 150.0), "U2": ("U_in", 100.0)},
            },
        ),
        Frame(1.0, {"L1": ("L_in", 36.0), "L2": ("L_in", 10.0), "U1": (":J_1", 0.5)}),
        Frame(
            20.0,
            {"L1": (":J_0", 1.0), "L2": ("L_in", 192.5), "U1": ("U_out", 30.0)},
            stopped=frozenset({"L2"}),
        ),
    ]
    env, fake = make_env(monkeypatch, tmp_path, frames, stop_margin=2.5)
    conn = fake.conn
    hold = {"pos": LANE_LENGTH - 2.5, "laneIndex": 0, "duration": HOLD_DURATION}
    cancel = {**hold, "duration": 0.0}
    env.start()
    env.step()
    env.step()

    assert env.hold_vehicle("L1") is True
    assert env.hold_vehicle("L1") is True  # already held: no second stop
    assert env.hold_vehicle("ghost") is False  # never recorded
    assert env.hold_vehicle("U1") is False  # inside J
    assert env.hold_vehicle("U2") is False  # left the network
    conn.failures["vehicle.setStop:L2"] = FakeTraCIException("too close to stop")
    assert env.hold_vehicle("L2") is False  # SUMO refused the stop: not held
    del conn.failures["vehicle.setStop:L2"]
    assert env.hold_vehicle("L2") is True
    assert conn.controls() == [
        ("vehicle.setStop", ("L1", "L_in"), hold),
        ("vehicle.setStop", ("L2", "L_in"), hold),
        ("vehicle.setStop", ("L2", "L_in"), hold),
    ]

    mark = len(conn.calls)
    env.release_vehicle("L1")  # held, not stopped yet: the upcoming stop is cancelled
    env.release_vehicle("L1")  # no longer held: only the speed override is reset
    assert conn.controls(mark) == [
        ("vehicle.setStop", ("L1", "L_in"), cancel),
        ("vehicle.setSpeed", ("L1", -1.0), {}),
        ("vehicle.setSpeed", ("L1", -1.0), {}),
    ]

    env.step()  # L1 enters J, L2 is stopped at the stop line
    mark = len(conn.calls)
    env.release_vehicle("L2")  # held and stopped: resumed
    env.release_vehicle("L1")  # inside J: nothing to do
    env.release_vehicle("ghost")  # unknown: nothing to do
    assert conn.controls(mark) == [
        ("vehicle.resume", ("L2",), {}),
        ("vehicle.setSpeed", ("L2", -1.0), {}),
    ]
    conn.failures["vehicle.setSpeed:L2"] = FakeTraCIException("vehicle has just left")
    env.release_vehicle("L2")  # benign TraCIException ignored
    del conn.failures["vehicle.setSpeed:L2"]

    mark = len(conn.calls)
    for speed in (0.0, 7.5, -1.0):
        env.set_vehicle_speed("L2", speed)
    for bad in (-0.5, -2.0, -1e-9, math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError, match="speed"):
            env.set_vehicle_speed("L2", bad)  # type: ignore[arg-type]
    assert conn.controls(mark) == [("vehicle.setSpeed", ("L2", s), {}) for s in (0.0, 7.5, -1.0)]
    failure = FakeTraCIException("Vehicle 'L2' is not known")
    conn.failures["vehicle.setSpeed:L2"] = failure
    with pytest.raises(SumoError) as error:
        env.set_vehicle_speed("L2", 3.0)
    assert error.value.__cause__ is failure and env.is_running
    env.close()


# --- SumoEnv with SUMO installed ---------------------------------------------

TOLERANCE = 1e-6
"""Floating-point tolerance (s) of the time comparisons on SUMO runs."""

MAX_STEPS = 6000
"""Step budget of one SUMO run (600 s at the default 0.1 s step)."""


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


def build_scenario(out_dir: Path, vehicles: list[Vehicle]) -> Path:
    """Build a stage-1 scenario with sumo_network for ``vehicles``; return its .sumocfg."""
    net_path = build_network(out_dir)
    rou_path = write_routes(vehicles, out_dir / "crossing.rou.xml")
    return write_sumocfg(net_path, rou_path, out_dir / "crossing.sumocfg")


def step_until(env: SumoEnv, condition: Callable[[StepInfo], bool]) -> StepInfo:
    """Step ``env`` until ``condition(step_info)`` holds; fail after MAX_STEPS steps."""
    for _ in range(MAX_STEPS):
        info = env.step()
        if condition(info):
            return info
    raise AssertionError(f"condition not reached within {MAX_STEPS} steps")


def run_until_done(env: SumoEnv) -> None:
    """Step ``env`` until ``env.is_done()``; fail after MAX_STEPS steps."""
    for _ in range(MAX_STEPS):
        if env.is_done():
            return
        env.step()
    raise AssertionError(f"simulation not done within {MAX_STEPS} steps")


@pytest.mark.sumo
@requires_sumo
def test_sumo_run_until_done_records_every_vehicle_without_collisions(tmp_path: Path) -> None:
    """AC4: a full run with SUMO's right of way records every routed car with sane times."""
    cfg = build_scenario(tmp_path, generate_batch(8, seed=1))
    routes = ET.parse(tmp_path / "crossing.rou.xml").getroot()
    routed = {vehicle.attrib["id"] for vehicle in routes.iter("vehicle")}

    with SumoEnv(SumoEnvConfig(sumocfg=cfg, disable_right_of_way=False)) as env:
        run_until_done(env)

    assert env.is_running is False
    records = env.vehicle_records()
    assert sorted(r.id for r in records) == sorted(routed)
    for r in records:
        assert r.entry_time is not None and r.exit_time is not None, r
        assert 0.0 <= r.arrival_time <= r.entry_time + TOLERANCE, r
        assert r.entry_time < r.exit_time, r
    assert (env.total_collisions, env.total_teleports) == (0, 0)


@pytest.mark.sumo
@requires_sumo
def test_sumo_hold_stops_car_before_stop_line_and_release_lets_it_cross(tmp_path: Path) -> None:
    """AC5: a held car halts before the stop line; once released it enters and clears J."""
    cfg = build_scenario(tmp_path, [Vehicle("L1", "L", "straight", 0.0, 2.0)])

    with SumoEnv(SumoEnvConfig(sumocfg=cfg)) as env:
        step_until(env, lambda _: env.vehicle_records() != [])
        assert env.hold_vehicle("L1")
        step_until(env, lambda info: info.queue_lengths["L"] >= 1)
        for _ in range(50):  # 5 s waiting at the stop line
            info = env.step()
            assert info.queue_lengths["L"] >= 1
            assert [v.id for v in env.waiting_vehicles()] == ["L1"]
            assert env.junction_vehicles() == []
        released_at = env.sim_time
        env.release_vehicle("L1")
        run_until_done(env)

    (record,) = env.vehicle_records()
    assert record.entry_time is not None and record.exit_time is not None
    assert released_at < record.entry_time < record.exit_time


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize("lane", STAGE1_LANES)
def test_sumo_release_while_approaching_never_brakes_and_enters_on_time(
    lane: str, tmp_path: Path
) -> None:
    """AC6: held on detection, released 3 s before arrival: no braking, enters on time."""
    veh_id = f"{lane}1"
    cfg = build_scenario(tmp_path, [Vehicle(veh_id, lane, "straight", 0.0, 2.0)])
    fcd_path = tmp_path / "fcd.xml"  # SUMO's own trajectory output, to read the speeds
    config = SumoEnvConfig(sumocfg=cfg, extra_args=("--fcd-output", str(fcd_path)))

    with SumoEnv(config) as env:
        step_until(env, lambda _: env.vehicle_records() != [])
        assert env.hold_vehicle(veh_id)
        (detected,) = env.vehicle_records()
        step_until(env, lambda _: env.sim_time >= detected.arrival_time - 3.0)
        env.release_vehicle(veh_id)
        run_until_done(env)

    (record,) = env.vehicle_records()
    assert record.entry_time is not None
    assert record.arrival_time - TOLERANCE <= record.entry_time
    assert record.entry_time <= record.arrival_time + STEP_LENGTH + TOLERANCE
    v_free = min(MAX_SPEED, VehicleTypeConfig().max_speed)
    approach = f"{INCOMING_EDGES[lane]}_0"
    speeds = [
        float(state.attrib["speed"])
        for state in ET.parse(fcd_path).getroot().iter("vehicle")
        if state.attrib["id"] == veh_id and state.attrib["lane"] == approach
    ]
    assert speeds, "the car never appeared on its approach lane in the FCD output"
    assert min(speeds) >= 0.9 * v_free


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize("max_speed", [13.89, 19.44])
def test_sumo_two_way_cars_enter_on_time_and_clear_the_junction(
    max_speed: float, tmp_path: Path
) -> None:
    """T34 AC2: the 12 manoeuvres, released 3 s before arrival, enter and exit on time."""
    cars = [
        Vehicle(f"{lane}_{movement}", lane, movement, 20.0 * i, 2.0)
        for i, (lane, movement) in enumerate(EXIT_EDGES)
    ]
    net_path = build_network(tmp_path, NetworkConfig(max_speed=max_speed, two_way=True))
    vtype = VehicleTypeConfig(max_speed=max_speed)
    rou_path = write_routes(cars, tmp_path / "crossing.rou.xml", vtype, two_way=True)
    cfg = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")

    with SumoEnv(SumoEnvConfig(sumocfg=cfg, two_way=True)) as env:

        def hold_then_release(info: StepInfo) -> bool:
            """Hold every car until 3 s before its arrival; return whether all have left."""
            for car in env.waiting_vehicles():
                if info.time >= car.arrival_time - 3.0:
                    env.release_vehicle(car.id)
                else:
                    assert env.hold_vehicle(car.id)
            return info.min_expected == 0

        step_until(env, hold_then_release)

    records = env.vehicle_records()
    expected = [(car.id, car.lane, car.movement) for car in cars]
    assert [(r.id, r.lane, r.movement) for r in records] == expected
    for r in records:
        assert r.entry_time is not None and r.exit_time is not None, r
        assert r.arrival_time - TOLERANCE <= r.entry_time, r
        assert r.entry_time <= r.arrival_time + 0.2 + TOLERANCE, r
        assert r.exit_time - r.entry_time <= 3.0 + TOLERANCE, r
