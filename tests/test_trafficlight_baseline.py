"""Tests for aim.trafficlight_baseline: the fixed-time traffic-light baseline run.

Covers specs/baseline_lights.md. Unit tests drive ``run_baseline`` with a scripted fake
``SumoEnv`` (no SUMO or traci needed); the ``@pytest.mark.sumo`` tests build the
traffic-light scenario and run it in SUMO.
"""

import csv
import dataclasses
import importlib
import importlib.abc
import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import aim
import aim.trafficlight_baseline as trafficlight_baseline
from aim.controller import MAX_STEPS, VehicleLogRow, save_run_logs
from aim.generator import generate_batch
from aim.model import LANES, Vehicle
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, SumoError, VehicleRecord, find_sumo
from aim.sumo_network import (
    JUNCTION_ID,
    NetworkConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)
from aim.trafficlight_baseline import run_baseline

# --- Fake SumoEnv ------------------------------------------------------------

STEP_LENGTH = 0.5
"""Step (s) of the fake environment (a power of two, so every time stays exact)."""

CROSSING_TIME = 1.75
"""``crossing_time`` of every fake record (not the 2.0 s default, to trace where it comes from)."""


@dataclasses.dataclass(frozen=True)
class FakeCar:
    """One scripted car: detected, inside ``J`` from entry to exit, then gone at leave_time."""

    id: str
    arrival_time: float
    detect_time: float
    entry_time: float
    exit_time: float
    leave_time: float

    @property
    def lane(self) -> str:
        """Lane label: the first character of the id."""
        return self.id[0]


LIGHT_CARS: tuple[FakeCar, ...] = (
    # id, arrival_time, detect_time, entry_time, exit_time, leave_time (s).
    # Out of (arrival_time, id) order on purpose; L2 and U2 tie on arrival_time.
    FakeCar("U2", 5.0, 2.0, 8.0, 9.5, 11.0),
    FakeCar("L2", 5.0, 1.5, 5.5, 7.0, 8.5),
    FakeCar("L1", 3.0, 0.5, 4.0, 5.5, 7.0),
    FakeCar("U1", 2.0, 0.5, 2.0, 3.5, 5.0),
)
"""Four cars crossing under the light (U2 waits at the red light until 8.0 s)."""

STEPS_TO_DONE = 22
"""Steps until the last car of ``LIGHT_CARS`` leaves the network (``22 * 0.5 = 11.0`` s)."""


class FakeSumoEnv:
    """Scripted stand-in for a started ``SumoEnv``; records every step and control call."""

    def __init__(
        self,
        cars: tuple[FakeCar, ...] = LIGHT_CARS,
        *,
        running: bool = True,
        collisions: int = 0,
        teleports: int = 0,
    ) -> None:
        """Script ``cars`` from time 0; ``collisions`` and ``teleports`` are the env totals."""
        self._cars = cars
        self._time = 0.0
        self._running = running
        self._collisions = collisions
        self._teleports = teleports
        self._queue_log: list[tuple[float, str, int]] = []
        self.step_times: list[float] = []
        self.control_calls: list[str] = []

    def _require_running(self) -> None:
        """Raise ``SumoError`` like ``SumoEnv`` when SUMO is not running."""
        if not self._running:
            raise SumoError("FakeSumoEnv is not running")

    def _expected(self) -> int:
        """Number of cars still in the network or yet to come (SUMO's ``min_expected``)."""
        return sum(1 for car in self._cars if self._time < car.leave_time)

    @property
    def total_collisions(self) -> int:
        """Collision total of the environment."""
        return self._collisions

    @property
    def total_teleports(self) -> int:
        """Teleport total of the environment."""
        return self._teleports

    def is_done(self) -> bool:
        """Whether every car has left the network; ``SumoError`` if not running."""
        self._require_running()
        return self._expected() == 0

    def step(self) -> StepInfo:
        """Advance by ``STEP_LENGTH`` and log the cars waiting on each lane."""
        self._require_running()
        self._time += STEP_LENGTH
        self.step_times.append(self._time)
        queues = {
            lane: sum(
                1
                for car in self._cars
                if car.lane == lane and car.detect_time <= self._time < car.entry_time
            )
            for lane in LANES
        }
        self._queue_log.extend((self._time, lane, queues[lane]) for lane in LANES)
        return StepInfo(
            time=self._time,
            queue_lengths=queues,
            collisions=0,
            teleports=0,
            min_expected=self._expected(),
        )

    def vehicle_records(self) -> list[VehicleRecord]:
        """Records of the detected cars, in script order (deliberately not sorted)."""
        now = self._time
        return [
            VehicleRecord(
                id=car.id,
                lane=car.lane,
                movement="straight",
                arrival_time=car.arrival_time,
                crossing_time=CROSSING_TIME,
                entry_time=car.entry_time if now >= car.entry_time else None,
                exit_time=car.exit_time if now >= car.exit_time else None,
            )
            for car in self._cars
            if now >= car.detect_time
        ]

    def queue_records(self) -> list[tuple[float, str, int]]:
        """Copy of every ``(time, lane, queue_length)`` sample."""
        return list(self._queue_log)

    def hold_vehicle(self, veh_id: str) -> bool:
        """Record a hold (the baseline must never hold)."""
        self.control_calls.append(f"hold_vehicle({veh_id})")
        return True

    def release_vehicle(self, veh_id: str) -> None:
        """Record a release (the baseline must never release)."""
        self.control_calls.append(f"release_vehicle({veh_id})")

    def set_vehicle_speed(self, veh_id: str, speed: float) -> None:
        """Record a speed command (the baseline must never send one)."""
        self.control_calls.append(f"set_vehicle_speed({veh_id}, {speed})")

    def start(self) -> None:
        """Record a start (the caller owns the lifecycle)."""
        self.control_calls.append("start")
        self._running = True

    def close(self) -> None:
        """Record a close (the caller owns the lifecycle)."""
        self.control_calls.append("close")
        self._running = False


# --- run_baseline (fake SumoEnv) ---------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected_run_id"),
    [
        ({"seed": 3}, "traffic_lights-s3"),
        ({}, "traffic_lights-s0"),
        ({"seed": 3, "run_id": ""}, "traffic_lights-s3"),
        (
            {"seed": 3, "arrival_rate": 0.2, "run_id": "traffic_lights-r0.2-s3"},
            "traffic_lights-r0.2-s3",
        ),
    ],
)
def test_run_baseline_returns_traffic_lights_result_without_any_plan(
    kwargs: dict[str, object], expected_run_id: str
) -> None:
    """AC1: method and run_id, no decision/objective/switch/GA, no planned entry, sorted rows."""
    result = run_baseline(FakeSumoEnv(), **kwargs)  # type: ignore[arg-type]

    assert result.method == "traffic_lights"
    assert result.run_id == expected_run_id
    assert result.seed == kwargs.get("seed", 0)
    assert result.arrival_rate == kwargs.get("arrival_rate")
    assert result.decision_log == []
    assert result.objective is None
    assert result.switch_time is None
    assert result.ga_config is None
    assert all(row.planned_entry_time is None for row in result.vehicle_log)
    # Sorted by (arrival_time, id): U1 2.0, L1 3.0, then the tie at 5.0 broken by id.
    assert result.vehicle_log == [
        VehicleLogRow(expected_run_id, "U1", "U", "straight", 2.0, CROSSING_TIME, None, 2.0, 3.5),
        VehicleLogRow(expected_run_id, "L1", "L", "straight", 3.0, CROSSING_TIME, None, 4.0, 5.5),
        VehicleLogRow(expected_run_id, "L2", "L", "straight", 5.0, CROSSING_TIME, None, 5.5, 7.0),
        VehicleLogRow(expected_run_id, "U2", "U", "straight", 5.0, CROSSING_TIME, None, 8.0, 9.5),
    ]
    assert result.n_vehicles == 4
    assert result.crossing_time == CROSSING_TIME


@pytest.mark.parametrize(
    ("max_steps", "expected_steps"),
    [
        (1, 1),
        (5, 5),
        (STEPS_TO_DONE - 1, STEPS_TO_DONE - 1),
        (STEPS_TO_DONE, STEPS_TO_DONE),
        (STEPS_TO_DONE + 1, STEPS_TO_DONE),
        (MAX_STEPS, STEPS_TO_DONE),
    ],
)
def test_run_baseline_steps_until_done_or_max_steps_and_only_reads_env(
    max_steps: int, expected_steps: int
) -> None:
    """AC2: stops at is_done() or max_steps; totals and queues come from env; never controls."""
    env = FakeSumoEnv(collisions=2, teleports=1)

    result = run_baseline(env, max_steps=max_steps)  # type: ignore[arg-type]

    assert result.steps_run == expected_steps == len(env.step_times)
    assert result.duration_s == env.step_times[-1] == expected_steps * STEP_LENGTH
    assert env.is_done() is (expected_steps == STEPS_TO_DONE)
    assert (result.collisions, result.teleports) == (env.total_collisions, env.total_teleports)
    assert (result.collisions, result.teleports) == (2, 1)
    assert result.queue_log == env.queue_records()
    assert result.n_vehicles == len(env.vehicle_records())
    assert env.control_calls == []


def test_run_baseline_empty_run_invalid_max_steps_and_stopped_env() -> None:
    """AC3: 0 steps / 0 cars gives an empty result; bad max_steps and a stopped env raise."""
    empty_env = FakeSumoEnv(cars=())
    empty = run_baseline(empty_env)  # type: ignore[arg-type]
    assert (empty.steps_run, empty.duration_s, empty.n_vehicles) == (0, 0.0, 0)
    assert empty.crossing_time is None
    assert empty.vehicle_log == [] and empty.queue_log == []
    assert empty_env.step_times == [] and empty_env.control_calls == []

    # Below 1, and (as for ControllerConfig.max_steps) anything that is not an int.
    for bad in (0, -1, -100, 2.5, True):
        env = FakeSumoEnv()
        with pytest.raises(ValueError, match="max_steps"):
            run_baseline(env, max_steps=bad)  # type: ignore[arg-type]
        assert env.step_times == []

    stopped = FakeSumoEnv(running=False)
    with pytest.raises(SumoError):
        run_baseline(stopped)  # type: ignore[arg-type]
    assert stopped.step_times == [] and stopped.control_calls == []


def test_save_run_logs_writes_a_baseline_run_like_any_method(tmp_path: Path) -> None:
    """Extra: save_run_logs writes the baseline: empty plan cells, no decision, null fields."""
    result = run_baseline(
        FakeSumoEnv(),  # type: ignore[arg-type]
        seed=3,
        arrival_rate=0.2,
        run_id="traffic_lights-r0.2-s3",
    )

    paths = save_run_logs(result, tmp_path)

    assert {path.parent for path in paths.values()} == {tmp_path / "traffic_lights-r0.2-s3"}
    with paths["vehicles"].open(encoding="utf-8", newline="") as fh:
        vehicles = list(csv.DictReader(fh))
    assert [row["id"] for row in vehicles] == ["U1", "L1", "L2", "U2"]
    assert all(row["planned_entry_time"] == "" for row in vehicles)
    with paths["decisions"].open(encoding="utf-8", newline="") as fh:
        decisions = list(csv.reader(fh))
    assert decisions == [["run_id", "time", "n_cars", "solver", "code", "decision_time_s"]]
    with paths["queues"].open(encoding="utf-8", newline="") as fh:
        assert len(list(csv.reader(fh))) == 1 + len(LANES) * STEPS_TO_DONE
    run_data = json.loads(paths["run"].read_text(encoding="utf-8"))
    assert run_data["run_id"] == "traffic_lights-r0.2-s3"
    assert run_data["method"] == "traffic_lights"
    assert (run_data["seed"], run_data["arrival_rate"]) == (3, 0.2)
    assert (run_data["objective"], run_data["switch_time"], run_data["ga_config"]) == (
        None,
        None,
        None,
    )
    assert run_data["crossing_time"] == CROSSING_TIME


class TraciImportRecorder(importlib.abc.MetaPathFinder):
    """Meta-path finder that records, then refuses, every attempt to import ``traci``."""

    def __init__(self) -> None:
        """Start with no recorded import attempt."""
        self.attempts: list[str] = []

    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        """Record and refuse ``traci`` imports; defer everything else."""
        if fullname.partition(".")[0] == "traci":
            self.attempts.append(fullname)
            raise ImportError(f"import of {fullname!r} blocked by the test")


def test_importing_trafficlight_baseline_does_not_import_traci(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extra: a fresh import of the module, controller and sumo_env never imports traci."""
    recorder = TraciImportRecorder()
    for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [recorder, *sys.meta_path])
    for module in ("trafficlight_baseline", "controller", "sumo_env"):
        monkeypatch.delitem(sys.modules, f"aim.{module}", raising=False)
        monkeypatch.delattr(aim, module, raising=False)

    fresh = importlib.import_module("aim.trafficlight_baseline")

    assert fresh is not trafficlight_baseline
    assert recorder.attempts == []


# --- With SUMO ---------------------------------------------------------------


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


def build_light_scenario(out_dir: Path, vehicles: list[Vehicle]) -> Path:
    """Build the stage-1 scenario with SUMO's fixed-time light at J; return its .sumocfg."""
    net_path = build_network(out_dir, NetworkConfig(junction_type="traffic_light"))
    rou_path = write_routes(vehicles, out_dir / "crossing.rou.xml")
    return write_sumocfg(net_path, rou_path, out_dir / "crossing.sumocfg")


@pytest.mark.sumo
@requires_sumo
def test_sumo_light_network_has_static_program_with_yellow_after_each_green(
    tmp_path: Path,
) -> None:
    """AC4: J gets a static <tlLogic> in which every green phase is followed by a yellow one."""
    net_path = build_network(tmp_path, NetworkConfig(junction_type="traffic_light"))

    root = ET.parse(net_path).getroot()
    programs = [tl for tl in root.iter("tlLogic") if tl.get("id") == JUNCTION_ID]
    assert [tl.get("type") for tl in programs] == ["static"]
    states = [phase.get("state", "") for phase in programs[0].iter("phase")]
    greens = [i for i, state in enumerate(states) if "G" in state or "g" in state]
    assert greens, states
    for i in greens:
        assert "y" in states[(i + 1) % len(states)], states


@pytest.mark.sumo
@requires_sumo
def test_sumo_run_baseline_crosses_every_car_safely_and_saves_logs(tmp_path: Path) -> None:
    """AC5: 20 cars cross under the light without collision or teleport; 4 logs are saved."""
    vehicles = generate_batch(20, seed=3, arrival_rate=0.2)
    cfg_path = build_light_scenario(tmp_path / "scenario", vehicles)

    with SumoEnv(SumoEnvConfig(sumocfg=cfg_path, disable_right_of_way=False)) as env:
        result = run_baseline(env, seed=3, arrival_rate=0.2)

    assert (result.collisions, result.teleports) == (0, 0)
    assert sorted(row.id for row in result.vehicle_log) == sorted(v.id for v in vehicles)
    for row in result.vehicle_log:
        assert row.entry_time is not None and row.exit_time is not None, row

    paths = save_run_logs(result, tmp_path / "sumo_output")
    assert sorted(paths) == ["decisions", "queues", "run", "vehicles"]
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.values())
    run_data = json.loads(paths["run"].read_text(encoding="utf-8"))
    assert run_data["method"] == "traffic_lights"
