"""Tests for two intersections (specs/two_intersection_network.md, specs/sumo_env.md)."""

import importlib.util
import itertools
import json
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from aim.calibration import CALIBRATION_TWO_WAY_PATH
from aim.compatibility import vehicles_conflict
from aim.controller import ControllerConfig, run_controllers
from aim.model import Vehicle
from aim.runner import run_two_intersections
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, find_sumo
from aim.sumo_network import NetworkConfig, find_netconvert, write_sumocfg
from aim.two_intersection_network import (
    Trip,
    build_two_intersection_network,
    generate_trips,
    write_trips,
)


def test_worked_example_trips_and_route_file(tmp_path: Path) -> None:
    """Criterion 1: the six trips of the spec, written in departure order with their edges."""
    expected = [
        Trip("B_R1", 1.55, ("B_R_in", "B_R_out", "A_R_in", "A_U_out")),
        Trip("B_R2", 4.36, ("B_R_in", "B_U_out")),
        Trip("A_D1", 6.44, ("A_D_in", "A_R_out")),
        Trip("A_U1", 6.81, ("A_U_in", "A_R_out")),
        Trip("A_U2", 6.94, ("A_U_in", "A_U_out")),
        Trip("A_D2", 7.74, ("A_D_in", "A_L_out", "B_L_in", "B_U_out")),
    ]
    trips = generate_trips(6, seed=0)
    assert trips == expected

    path = write_trips(trips[::-1], tmp_path / "crossing.rou.xml")

    written = [
        Trip(car.attrib["id"], float(car.attrib["depart"]), tuple(route.attrib["edges"].split()))
        for car in ET.parse(path).getroot().findall("vehicle")
        for route in car.findall("route")
    ]
    assert written == expected


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda out: generate_trips(-1, seed=0), "n_cars"),
        (lambda out: generate_trips(5, seed=0, arrival_rate=0), "arrival_rate"),
        (
            lambda out: build_two_intersection_network(out, connecting_length=99.0),
            "connecting_length",
        ),
        (lambda out: build_two_intersection_network(out, NetworkConfig(two_way=False)), "two_way"),
    ],
)
def test_invalid_values_raise(tmp_path: Path, call: Callable[[Path], object], name: str) -> None:
    """Criterion 2: each invalid value raises ``ValueError`` naming the parameter."""
    with pytest.raises(ValueError, match=name):
        call(tmp_path)


def _sumo_available() -> bool:
    """Return whether sumo and netconvert are installed."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    return True


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
@pytest.mark.parametrize("connecting_length", [400.0, 100.0])
def test_sumo_runs_two_intersections(tmp_path: Path, connecting_length: float) -> None:
    """Criterion 3: 16 edges, 26 connections, and 60 cars that all leave without any warning."""
    net_path = build_two_intersection_network(tmp_path, connecting_length=connecting_length)
    net = ET.parse(net_path).getroot()
    assert len([e for e in net.findall("edge") if e.get("function") != "internal"]) == 16
    assert len([c for c in net.findall("connection") if c.attrib["from"][0] != ":"]) == 26

    rou_path = write_trips(generate_trips(60, seed=0), tmp_path / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")
    tripinfo_path = tmp_path / "tripinfo.xml"
    result = subprocess.run(
        [str(find_sumo()), "-c", str(cfg_path), "--tripinfo-output", str(tripinfo_path)],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )

    assert "warning" not in (result.stdout + result.stderr).lower()
    assert len(ET.parse(tripinfo_path).getroot().findall("tripinfo")) == 60


# --- SumoEnv on one half of the network (specs/sumo_env.md#two-intersections-stage-3) ---


def _env_config(
    out_dir: Path, connecting_length: float, trips: list[Trip] | None = None
) -> SumoEnvConfig:
    """Build ``trips`` (default: the worked example), driven by SUMO's own rules."""
    net_path = build_two_intersection_network(out_dir, connecting_length=connecting_length)
    trips = generate_trips(6, seed=0) if trips is None else trips
    rou_path = write_trips(trips, out_dir / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, out_dir / "crossing.sumocfg")
    return SumoEnvConfig(sumocfg=cfg_path, disable_right_of_way=False, two_way=True)


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_two_envs_record_the_worked_example(tmp_path: Path) -> None:
    """T54 criterion 1: A and B record their cars; B_R1 crosses both without really waiting."""
    config = _env_config(tmp_path, connecting_length=400.0)
    with SumoEnv(config, prefix="A_") as env_a, SumoEnv(config, prefix="B_", main=env_a) as env_b:
        while not env_a.is_done() and env_a.sim_time < 200.0:
            env_a.step()
            env_b.step()

    cars_a = {record.id: record for record in env_a.vehicle_records()}
    cars_b = {record.id: record for record in env_b.vehicle_records()}
    assert set(cars_a) == {"A_D1", "A_U1", "A_U2", "A_D2", "B_R1"}
    assert set(cars_b) == {"B_R1", "B_R2", "A_D2"}
    for record, movement in ((cars_b["B_R1"], "straight"), (cars_a["B_R1"], "left")):
        assert (record.lane, record.movement) == ("R", movement)
        assert record.entry_time is not None
        assert record.entry_time - record.arrival_time < 1.0


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_has_room_until_the_connecting_road_is_full(tmp_path: Path) -> None:
    """T54 criterion 2: 11 cars fit on 100 m towards B; a car that turns left at A always goes."""
    to_b = Vehicle("A_L1", "L", "straight", 10.0, 2.0)
    left = Vehicle("A_L2", "L", "left", 11.0, 2.0)
    with SumoEnv(_env_config(tmp_path, connecting_length=100.0), prefix="A_") as env:
        assert env.has_room(to_b, [to_b] * 10) is True
        assert env.has_room(to_b, [to_b] * 11) is False
        assert env.has_room(left, [to_b] * 11) is True
        assert env.has_room(left, [left] * 11) is True


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
@pytest.mark.parametrize(
    ("prefix", "route"),
    [
        ("A_", ("A_L_in", "A_L_out", "B_L_in", "B_L_out")),
        ("B_", ("B_R_in", "B_R_out", "A_R_in", "A_R_out")),
    ],
)
def test_has_room_counts_a_car_on_the_middle_point(
    tmp_path: Path, prefix: str, route: tuple[str, ...]
) -> None:
    """A car takes one of the 11 places of the 100 m road until its end, also exactly on ``M``."""
    config = _env_config(tmp_path, connecting_length=100.0, trips=[Trip("C1", 0.0, route)])
    car = Vehicle("next", route[0][2], "straight", 99.0, 2.0)
    has_room: dict[str, set[bool]] = {}  # where C1 is -> the answers with 10 released cars
    with SumoEnv(config, prefix=prefix) as env:
        while route[2] not in has_room and env.sim_time < 200.0:
            env.step()
            road = env._conn.vehicle.getRoadID("C1")
            has_room.setdefault(road.partition("_")[0] if road[0] == ":" else road, set()).add(
                env.has_room(car, [car] * 10)
            )
            if road == route[1]:
                env._conn.vehicle.setSpeed("C1", 0.5)  # slow enough to stop a step on M
    assert has_room[route[0]] == {True}
    assert has_room[route[1]] == has_room[":M"] == has_room[route[2]] == {False}


@pytest.mark.parametrize(
    ("prefix", "two_way", "name"), [("C_", True, "prefix"), ("A_", False, "two_way")]
)
def test_invalid_prefix_raises(prefix: str, two_way: bool, name: str) -> None:
    """T54 criterion 3: an unknown prefix, or a prefix on one-way roads, raises ``ValueError``."""
    with pytest.raises(ValueError, match=f"^{name} "):
        SumoEnv(SumoEnvConfig(sumocfg=Path("crossing.sumocfg"), two_way=two_way), prefix=prefix)


# --- Two controllers that take turns (specs/controller.md#run_controllers-taking-turns) ---


class _FakeEnv:
    """Road without cars: ``turns`` notes who steps, and only the steps of A move the time."""

    total_collisions = 0
    total_teleports = 0

    def __init__(self, name: str, turns: list[str]) -> None:
        self.name = name
        self.turns = turns

    def is_done(self) -> bool:
        return self.turns.count("A") == 3

    def step(self) -> StepInfo:
        self.turns.append(self.name)
        return StepInfo(self.turns.count("A") * 0.1, {}, 0, 0, 0)

    def waiting_vehicles(self) -> list[Vehicle]:
        return []

    junction_vehicles = vehicle_records = queue_records = waiting_vehicles


def test_two_controllers_take_turns() -> None:
    """T55 criterion 1: A and B step in turn, stop together, and keep the order of the list."""
    turns: list[str] = []
    runs = [(_FakeEnv(name, turns), ControllerConfig(run_id=name)) for name in ("A", "B")]

    results = run_controllers(runs)

    assert turns == ["A", "B", "A", "B", "A", "B"]
    assert [(result.run_id, result.steps_run) for result in results] == [("A", 3), ("B", 3)]


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_sumo_two_controllers_cross_every_car(tmp_path: Path) -> None:
    """T55 criterion 2: the 53 crossings end, and never two cars that conflict at A or at B."""
    net_path = build_two_intersection_network(tmp_path, connecting_length=400.0)
    trips = generate_trips(40, seed=0, arrival_rate=0.3)
    rou_path = write_trips(trips, tmp_path / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")
    together: list[tuple[float, Vehicle, Vehicle]] = []  # cars of two lanes in one junction

    class CheckedEnv(SumoEnv):
        """``SumoEnv`` that reads its junction after every step."""

        def step(self) -> StepInfo:
            info = super().step()
            cars = {
                r.id: Vehicle(r.id, r.lane, r.movement, r.arrival_time, r.crossing_time)
                for r in self.vehicle_records()
            }
            inside = [cars[veh_id] for veh_id in self.junction_vehicles()]
            for a, b in itertools.combinations(inside, 2):
                if a.lane != b.lane:
                    together.append((info.time, a, b))
            return info

    config = SumoEnvConfig(sumocfg=cfg_path, two_way=True)
    with CheckedEnv(config, "A_") as env_a, CheckedEnv(config, "B_", main=env_a) as env_b:
        results = run_controllers([(env_a, ControllerConfig()), (env_b, ControllerConfig())])

    assert together
    assert [(t, a.id, b.id) for t, a, b in together if vehicles_conflict(a, b)] == []
    log = [row for result in results for row in result.vehicle_log]
    assert len(log) == 53
    assert all(row.exit_time is not None for row in log)
    assert [(result.collisions, result.teleports) for result in results] == [(0, 0), (0, 0)]


# --- Holding cars when the connecting road is full (specs/controller.md#hold_when_full) ---


@pytest.mark.parametrize(
    ("room_from", "released"),
    [
        (1, [(1, "A_D1"), (1, "A_D2"), (1, "B_R1")]),
        (2, [(1, "A_U1"), (1, "B_R1"), (2, "A_D1")]),
    ],
)
def test_full_connecting_road_only_holds_its_own_lanes(
    room_from: int, released: list[tuple[int, str]]
) -> None:
    """T56 criterion 1: the example of the spec, with room, or full until the second step."""
    plan = [
        Vehicle("A_D1", "D", "right", 0.0, 2.0),  # to B
        Vehicle("A_D2", "D", "left", 0.1, 2.0),
        Vehicle("A_U1", "U", "straight", 0.2, 2.0),
        Vehicle("A_L1", "L", "straight", 0.3, 2.0),  # to B
        Vehicle("B_R1", "R", "right", 0.4, 2.0),
    ]
    calls: list[tuple[int, str]] = []

    class FiveCarsEnv(_FakeEnv):
        """The five cars of the plan wait at A; ``calls`` notes each release with its step."""

        def waiting_vehicles(self) -> list[Vehicle]:
            return plan

        def hold_vehicle(self, veh_id: str) -> bool:
            return True

        def has_room(self, vehicle: Vehicle, released: list[Vehicle]) -> bool:
            return len(self.turns) >= room_from or vehicle.id not in ("A_D1", "A_L1")

        def release_vehicle(self, veh_id: str) -> None:
            calls.append((len(self.turns), veh_id))

    config = ControllerConfig(hold_when_full=True, max_steps=2)
    result = run_controllers([(FiveCarsEnv("A", []), config)])[0]

    assert result.decision_log[0].code == "DDULR"
    assert calls == released


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_sumo_short_connecting_road_with_hold_when_full(tmp_path: Path) -> None:
    """T56 criterion 2: on a 100 m road, the 53 crossings end without two cars that conflict."""
    net_path = build_two_intersection_network(tmp_path, connecting_length=100.0)
    trips = generate_trips(40, seed=0, arrival_rate=0.3)
    rou_path = write_trips(trips, tmp_path / "crossing.rou.xml")
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")
    pairs: list[tuple[Vehicle, Vehicle]] = []  # cars of two lanes in one junction

    class CheckedEnv(SumoEnv):
        """``SumoEnv`` that reads its junction after every step."""

        def step(self) -> StepInfo:
            info = super().step()
            inside = [
                Vehicle(r.id, r.lane, r.movement, r.arrival_time, r.crossing_time)
                for r in self.vehicle_records()
                if r.id in self.junction_vehicles()
            ]
            pairs.extend((a, b) for a, b in itertools.combinations(inside, 2) if a.lane != b.lane)
            return info

    env_config = SumoEnvConfig(sumocfg=cfg_path, two_way=True)
    config = ControllerConfig(hold_when_full=True)
    with CheckedEnv(env_config, "A_") as env_a, CheckedEnv(env_config, "B_", main=env_a) as env_b:
        results = run_controllers([(env_a, config), (env_b, config)])

    assert pairs
    assert [(a.id, b.id) for a, b in pairs if vehicles_conflict(a, b)] == []
    log = [row for result in results for row in result.vehicle_log]
    assert len(log) == 53
    assert all(row.exit_time is not None for row in log)
    assert results[0].steps_run == results[1].steps_run
    assert [result.hold_when_full for result in results] == [True, True]
    assert [(result.collisions, result.teleports) for result in results] == [(0, 0), (0, 0)]


def test_invalid_hold_when_full_raises() -> None:
    """T56 criterion 3: a ``hold_when_full`` that is not a bool raises ``ValueError``."""
    with pytest.raises(ValueError, match="^hold_when_full "):
        ControllerConfig(hold_when_full="yes")


# --- Launching a run on two intersections (specs/run.md#two-intersections-stage-3) ---


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_sumo_run_two_intersections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T57 criterion 1: 20 cars make 12 + 13 crossings, safe, with one log folder for each."""
    monkeypatch.chdir(tmp_path)

    results = run_two_intersections(
        "fcfs", seed=0, arrival_rate=0.2, crossing_time=2.2, switch_time=1.8, n_cars=20
    )

    assert [result.n_vehicles for result in results] == [12, 13]
    assert [(result.collisions, result.teleports) for result in results] == [(0, 0), (0, 0)]
    run_id = "two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0"
    logs = {path.relative_to("sumo_output").as_posix() for path in Path("sumo_output").glob("*/*")}
    assert logs == {
        f"{run_id}-{name}/{file}"
        for name in ("A", "B")
        for file in ("vehicles.csv", "queues.csv", "decisions.csv", "run.json")
    }
    for name in ("A", "B"):
        run = json.loads(Path(f"sumo_output/{run_id}-{name}/run.json").read_text("utf-8"))
        assert (run["connecting_length"], run["hold_when_full"]) == (400.0, False)


def test_command_line_two_intersections(monkeypatch: pytest.MonkeyPatch) -> None:
    """T57 criterion 2: the options reach the run; ``--hold-when-full`` alone is an error."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_sumo.py"
    spec = importlib.util.spec_from_file_location("run_sumo", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    calls: list[dict[str, Any]] = []

    def fake_run(method: str, **kwargs: Any) -> list[SimpleNamespace]:
        """Note the arguments and return the results of A and B."""
        calls.append(kwargs)
        numbers = {"duration_s": 80.0, "steps_run": 800, "collisions": 0, "teleports": 0}
        return [SimpleNamespace(run_id=f"fake-{name}", **numbers) for name in ("A", "B")]

    # Reading another calibration file is a KeyError.
    files = {CALIBRATION_TWO_WAY_PATH: {"crossing_time": 2.2, "switch_time": 1.8}}
    monkeypatch.setattr(script, "run_two_intersections", fake_run)
    monkeypatch.setattr(script, "load_calibration", lambda asked: files[asked])

    argv = ["--method", "fcfs", "--connecting-length", "100", "--hold-when-full"]
    assert script.main([*argv, "--two-intersections"]) == 0
    assert (calls[0]["connecting_length"], calls[0]["hold_when_full"]) == (100, True)
    assert (calls[0]["crossing_time"], calls[0]["switch_time"]) == (2.2, 1.8)

    with pytest.raises(SystemExit) as error:
        script.main(["--method", "fcfs", "--hold-when-full"])
    assert error.value.code == 2
    assert len(calls) == 1


# --- One traffic light per intersection (specs/baseline_lights.md#two-intersections-stage-3) ---


@pytest.mark.sumo
@pytest.mark.skipif(not _sumo_available(), reason="SUMO (sumo and netconvert) is not installed")
def test_sumo_lights_at_two_intersections(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T58 criterion 1: all 12 + 13 crossings end safely, and the light of B is 2 s late."""
    monkeypatch.chdir(tmp_path)

    results = run_two_intersections(
        "traffic_lights", seed=0, arrival_rate=0.2, crossing_time=2.2, switch_time=1.8, n_cars=20
    )

    assert [result.n_vehicles for result in results] == [12, 13]
    assert all(row.exit_time is not None for result in results for row in result.vehicle_log)
    assert [(result.collisions, result.teleports) for result in results] == [(0, 0), (0, 0)]
    (net_path,) = Path("sumo").glob("runs/*/crossing.net.xml")
    lights = ET.parse(net_path).getroot().findall("tlLogic")
    offsets = {light.attrib["id"]: float(light.attrib["offset"]) for light in lights}
    assert offsets == {"A_J": 0.0, "B_J": 2.0}


def test_invalid_light_settings_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """T58 criterion 2: a negative offset, or a light that holds cars, raises ``ValueError``."""
    monkeypatch.chdir(tmp_path)
    demand = {"seed": 0, "arrival_rate": 0.2, "crossing_time": 2.2, "switch_time": 1.8}

    with pytest.raises(ValueError, match="^light_offset "):
        build_two_intersection_network(tmp_path, light_offset=-1.0)
    with pytest.raises(ValueError, match="^hold_when_full "):
        run_two_intersections("traffic_lights", **demand, hold_when_full=True)
    assert list(tmp_path.iterdir()) == []  # nothing was built
