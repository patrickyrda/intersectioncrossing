"""Adversarial tests for aim.sumo_env (specs/sumo_env.md).

Written by the verifier for issue #31 (#constants-and-errors, #data-structures,
#helper-functions; none of those tests needs SUMO or traci) and for issue #32 (#sumoenv:
a mocked TraCI, plus ``@pytest.mark.sumo`` tests that need SUMO), then for issue #69
(two-way roads). Every expectation below comes from the spec.
"""

import dataclasses
import functools
import importlib.abc
import importlib.machinery
import importlib.util
import itertools
import math
import os
import random
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

import aim.sumo_env as sumo_env
from aim.model import LANES, STAGE1_LANES, Vehicle
from aim.sumo_env import (
    ARRIVAL_STEP,
    HOLD_DURATION,
    SPEED_MODE_V2I,
    StepInfo,
    SumoEnv,
    SumoEnvConfig,
    SumoError,
    build_sumo_command,
    estimate_arrival_time,
    find_sumo,
)
from aim.sumo_network import (
    EXIT_EDGES,
    INCOMING_EDGES,
    JUNCTION_ID,
    OUTGOING_EDGES,
    STEP_LENGTH,
    SimConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)

CFG = Path("scenarios") / "crossing.sumocfg"
"""A valid ``sumocfg`` path (the file does not need to exist)."""

TRACI_PROBE = '''
import importlib.abc
import sys

for name in [n for n in sys.modules if n.partition(".")[0] == "traci"]:
    del sys.modules[name]  # every traci import must reach the blocker below


class TraciBlocker(importlib.abc.MetaPathFinder):
    """Record, then refuse, every traci import, as if traci were not installed."""

    attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "traci":
            TraciBlocker.attempts.append(fullname)
            raise ImportError(f"{fullname} is not installed (blocked by the test)")
        return None


sys.meta_path.insert(0, TraciBlocker())

import aim.sumo_env as env

config = env.SumoEnvConfig(sumocfg="crossing.sumocfg", step_length=0.1, seed=3)
command = env.build_sumo_command(config, "sumo")
expected = ["sumo", "-c", "crossing.sumocfg", "--no-step-log", "--step-length", "0.1"]
assert command == expected + ["--seed", "3"], command
assert env.estimate_arrival_time(0.5, 5.0, 195.0, 10.0) == 19.5
assert TraciBlocker.attempts == [], f"traci imported: {TraciBlocker.attempts}"
'''
"""Program run in a fresh interpreter: import aim.sumo_env and call its helpers, traci blocked."""


def test_arrival_inside_prev_step_window_is_raised_to_prev_plus_step() -> None:
    """Risk: the lane clamp only fires when the raw estimate is <= prev_arrival_time.

    An implementation such as ``raw if raw > prev else prev + ARRIVAL_STEP`` lets a car whose
    raw estimate falls inside ``(prev, prev + ARRIVAL_STEP)`` end up less than ARRIVAL_STEP
    behind the car ahead, instead of the spec's ``max(raw, prev + ARRIVAL_STEP)``. Stronger
    than the author's tests: all their clamp cases have ``raw <= prev`` (or raw far above
    ``prev + ARRIVAL_STEP``), and their random draws almost never land in that 0.01 s window,
    so that implementation passes every one of them.
    """
    # Worked-example lane: L1 frozen at 19.5 s; L2's raw estimate is 2.005 + 175 / 10 = 19.505 s.
    second = estimate_arrival_time(2.005, 20.0, 195.0, 10.0, prev_arrival_time=19.5)
    assert second >= 19.5 + ARRIVAL_STEP
    assert second == pytest.approx(19.51)

    for seed in range(20):
        rng = random.Random(seed)
        lane_length = rng.uniform(20.0, 300.0)
        speed = rng.uniform(1.0, 20.0)
        prev = rng.uniform(0.0, 200.0)
        target = prev + rng.uniform(0.05, 0.95) * ARRIVAL_STEP  # inside the window
        travel = rng.uniform(0.0, 0.9) * min(target, lane_length / speed)
        sim_time = target - travel  # >= 0
        lane_position = lane_length - travel * speed  # in [0, lane_length]
        raw = sim_time + (lane_length - lane_position) / speed
        assert prev < raw < prev + ARRIVAL_STEP, seed  # the setup really is in the window

        arrival = estimate_arrival_time(sim_time, lane_position, lane_length, speed, prev)

        assert arrival >= prev + ARRIVAL_STEP, seed
        assert arrival == pytest.approx(prev + ARRIVAL_STEP, abs=1e-9), seed


def test_arrival_accepts_exact_zero_where_spec_allows_it() -> None:
    """Risk: an exact 0 rejected, or a previous car at 0.0 s ignored.

    The spec allows ``sim_time``, ``lane_position`` and ``prev_arrival_time`` to be ``>= 0``.
    A strict ``> 0`` check would reject a valid 0, and a falsy ``if prev_arrival_time:`` test
    would drop a previous car estimated at 0.0 s and return an equal (not strictly later)
    arrival. The author's tests never pass an exact 0, so both bugs would go unnoticed.
    """
    assert estimate_arrival_time(0.0, 0.0, 195.0, 10.0) == 19.5
    # At t = 0, a car at the stop line behind a car estimated at 0.0 s still comes later.
    behind = estimate_arrival_time(0.0, 195.0, 195.0, 10.0, prev_arrival_time=0.0)
    assert behind >= 0.0 + ARRIVAL_STEP
    assert behind == pytest.approx(ARRIVAL_STEP)


def test_build_sumo_command_with_explicit_binary_works_without_sumo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: SUMO looked up even when ``binary`` is given.

    An eager lookup makes the command impossible to build on a machine without SUMO, while
    the ticket requires everything to run without SUMO installed. Stronger than the author's
    test, which passes an explicit binary under the real environment: wherever SUMO is
    installed, an eager lookup succeeds there and goes unnoticed. Here SUMO is really absent
    (empty PATH, no SUMO_HOME), whatever way the code looks it up.
    """
    monkeypatch.setenv("PATH", str(tmp_path))  # an empty directory: nothing on PATH
    monkeypatch.delenv("SUMO_HOME", raising=False)
    for gui in (False, True):
        with pytest.raises(FileNotFoundError):
            find_sumo(gui=gui)  # SUMO really is absent
        config = SumoEnvConfig(sumocfg=CFG, gui=gui, seed=7)
        expected = ["my-sumo", "-c", str(CFG), "--no-step-log", "--seed", "7"]

        assert build_sumo_command(config, "my-sumo") == expected
        with pytest.raises(FileNotFoundError):
            build_sumo_command(config)  # binary None: resolved by find_sumo, which fails


def test_fresh_interpreter_imports_sumo_env_and_helpers_without_traci() -> None:
    """Risk: traci imported by ``import aim.sumo_env``, through any module in its import chain.

    That includes ``aim``, ``aim.sumo_network`` and ``aim.model``, and a pure helper importing
    traci lazily. Stronger than the author's test, which re-imports only ``aim.sumo_env``
    inside the test session, where those modules stay cached: a module-level traci import in
    one of them would go unnoticed. Here a fresh interpreter imports the whole chain with
    traci blocked, as if it were not installed, then calls the pure helpers.
    """
    src = Path(sumo_env.__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(src), env.get("PYTHONPATH")]))

    result = subprocess.run(
        [sys.executable, "-c", TRACI_PROBE],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr


# --- Issue #32: SumoEnv (specs/sumo_env.md#sumoenv) ---------------------------------------

LANE_OF_LANE_ID = {f"{edge}_0": lane for lane, edge in INCOMING_EDGES.items()}
"""Lane label of each incoming lane ID (``"L_in_0"`` -> ``"L"``)."""

VEHICLE_COMMANDS = ("vehicle.setSpeedMode", "vehicle.setStop", "vehicle.resume", "vehicle.setSpeed")
"""TraCI commands the mocked SUMO accepts for any car in the network."""


class FakeTraCIError(Exception):
    """Stand-in for ``traci.exceptions.TraCIException`` (the connection stays usable)."""


class FakeFatalError(Exception):
    """Stand-in for ``traci.exceptions.FatalTraCIError`` (SUMO is gone)."""


@dataclasses.dataclass
class SimFrame:
    """What the mocked SUMO reports after one ``simulationStep()``.

    ``cars`` maps a vehicle ID to ``(road ID, lane position in m)``; ``halting`` maps a lane
    label to the halted cars of its incoming lane.
    """

    time: float
    cars: dict[str, tuple[str, float]] = dataclasses.field(default_factory=dict)
    halting: dict[str, int] = dataclasses.field(default_factory=dict)
    collisions: int = 0
    teleports: int = 0
    min_expected: int = 1


class MockDomain:
    """One TraCI domain (``lane``, ``vehicle`` or ``simulation``) of a ``MockConnection``."""

    def __init__(self, conn: "MockConnection", name: str) -> None:
        """Bind the domain ``name`` to ``conn``."""
        self._conn = conn
        self._name = name

    def __getattr__(self, method: str) -> Callable[..., object]:
        """Return the TraCI function ``method`` of this domain, answered by the connection."""
        return functools.partial(self._conn.call, f"{self._name}.{method}")


class MockConnection:
    """Mocked TraCI connection: replays one ``SimFrame`` per step and logs every call.

    Lanes default to 195 m and 10 m/s, cars to 13.89 m/s and 5 m. ``failures`` maps a call
    name (e.g. ``"vehicle.setStop"``) to the exception that call raises.
    """

    def __init__(
        self,
        frames: list[SimFrame],
        lane_lengths: dict[str, float] | None = None,
        lane_speeds: dict[str, float] | None = None,
        car_speeds: dict[str, float] | None = None,
        car_lengths: dict[str, float] | None = None,
    ) -> None:
        """Start before the first frame."""
        self.frames = frames
        self.index = -1
        self.lane_lengths = lane_lengths or dict.fromkeys(STAGE1_LANES, 195.0)
        self.lane_speeds = lane_speeds or dict.fromkeys(STAGE1_LANES, 10.0)
        self.car_speeds = car_speeds or {}
        self.car_lengths = car_lengths or {}
        self.calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
        self.failures: dict[str, Exception] = {}
        self.lane = MockDomain(self, "lane")
        self.vehicle = MockDomain(self, "vehicle")
        self.simulation = MockDomain(self, "simulation")

    @property
    def frame(self) -> SimFrame:
        """The current frame (an empty one at time 0 before the first step)."""
        return self.frames[self.index] if self.index >= 0 else SimFrame(0.0)

    def simulationStep(self) -> None:
        """TraCI ``simulationStep``: move to the next frame."""
        self.call("simulationStep")

    def close(self) -> None:
        """TraCI ``close``."""
        self.call("close")

    def call(self, name: str, *args: object, **kwargs: object) -> object:
        """Log a call, raise the failure armed for it, else answer it like SUMO would."""
        self.calls.append((name, args, kwargs))
        if name in self.failures:
            raise self.failures[name]
        if name == "simulationStep":
            self.index += 1
            return None
        if name == "close":
            return None
        frame = self.frame
        if name.startswith("lane."):
            lane = LANE_OF_LANE_ID[str(args[0])]
            if name == "lane.getLength":
                return self.lane_lengths[lane]
            if name == "lane.getMaxSpeed":
                return self.lane_speeds[lane]
            if name == "lane.getLastStepHaltingNumber":
                return frame.halting.get(lane, 0)
            if name == "lane.getLastStepVehicleIDs":  # back to front, as SUMO lists them
                edge = INCOMING_EDGES[lane]
                on_lane = sorted(
                    (pos, veh) for veh, (road, pos) in frame.cars.items() if road == edge
                )
                return tuple(veh for _, veh in on_lane)
            raise AssertionError(f"the mocked TraCI does not implement {name}")
        simulation = {
            "simulation.getTime": lambda: frame.time,
            "simulation.getCollisions": lambda: [object()] * frame.collisions,
            "simulation.getStartingTeleportNumber": lambda: frame.teleports,
            "simulation.getMinExpectedNumber": lambda: frame.min_expected,
        }
        if name in simulation:
            return simulation[name]()
        veh_id = str(args[0])
        if veh_id not in frame.cars:
            raise FakeTraCIError(f"Vehicle '{veh_id}' is not known")
        road, pos = frame.cars[veh_id]
        vehicle = {
            "vehicle.getRoadID": road,
            "vehicle.getLanePosition": pos,
            "vehicle.getMaxSpeed": self.car_speeds.get(veh_id, 13.89),
            "vehicle.getLength": self.car_lengths.get(veh_id, 5.0),
            "vehicle.isStopped": False,
        }
        if name in vehicle:
            return vehicle[name]
        if name in VEHICLE_COMMANDS:
            return None
        raise AssertionError(f"the mocked TraCI does not implement {name}")


class MockTraci:
    """Mocked ``traci`` module: ``start()`` registers the connection under its label."""

    def __init__(self, conn: MockConnection) -> None:
        """Serve ``conn`` to every started label."""
        self.conn = conn
        self.exceptions = SimpleNamespace(
            TraCIException=FakeTraCIError, FatalTraCIError=FakeFatalError
        )
        self.labels: set[str] = set()

    def start(self, cmd: list[str], label: str = "default", **kwargs: object) -> None:
        """'Launch SUMO': register ``label``."""
        self.labels.add(label)

    def getConnection(self, label: str = "default") -> MockConnection:
        """Return the connection of ``label``; an unknown label raises like TraCI."""
        if label not in self.labels:
            raise FakeTraCIError(f"connection '{label}' is not known")
        return self.conn


def mock_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, conn: MockConnection, **options: object
) -> SumoEnv:
    """Install a mocked traci serving ``conn``; return an unstarted ``SumoEnv``."""
    sumocfg = tmp_path / "crossing.sumocfg"
    sumocfg.write_text("<configuration/>\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "traci", MockTraci(conn))
    monkeypatch.setattr(sumo_env, "find_sumo", lambda gui=False: Path("sumo"))
    return SumoEnv(SumoEnvConfig(sumocfg=sumocfg, **options))  # type: ignore[arg-type]


def random_connection(rng: random.Random) -> MockConnection:
    """A random mocked run of 30 steps on lanes of different lengths and speed limits.

    Up to 3 new cars per lane appear in one step, behind the last car of the lane, with
    speeds below and above the limit and different lengths. Cars never overtake on their
    incoming lane. They enter ``J`` through an internal lane or straight onto the outgoing
    edge, reach the outgoing edge sometimes exactly one car length in, and some leave the
    network early: from the incoming lane, from inside ``J``, or before clearing ``J``.
    """
    lane_lengths = {lane: rng.choice((80.0, 150.5, 195.0, 260.0)) for lane in STAGE1_LANES}
    lane_speeds = {lane: rng.choice((8.0, 10.0, 13.89, 16.5)) for lane in STAGE1_LANES}
    car_speeds: dict[str, float] = {}
    car_lengths: dict[str, float] = {}
    approach: dict[str, list[str]] = {lane: [] for lane in STAGE1_LANES}  # front first
    positions: dict[str, float] = {}  # cars on their incoming lane
    beyond: dict[str, tuple[str, float]] = {}  # cars inside J or on their outgoing edge
    frames: list[SimFrame] = []
    time = 0.0
    for _ in range(30):
        time = round(time + rng.choice((0.1, 0.5, 1.0, 3.0)), 6)
        for lane in STAGE1_LANES:
            length, outgoing = lane_lengths[lane], OUTGOING_EDGES[lane]
            for veh in [veh for veh in beyond if veh[0] == lane]:
                road, pos = beyond[veh]
                draw = rng.random()
                if draw < 0.15:
                    del beyond[veh]  # leaves the network, from J or from the outgoing edge
                elif road.startswith(":") and draw < 0.6:  # J -> outgoing edge
                    beyond[veh] = (outgoing, rng.choice((0.0, 0.5, 1.0, 1.5)) * car_lengths[veh])
                elif not road.startswith(":"):
                    ahead_pos = rng.choice((car_lengths[veh], pos + rng.uniform(0.0, 15.0)))
                    beyond[veh] = (outgoing, max(pos, ahead_pos))
            ahead = math.inf  # new position of the closest car in front still on the lane
            for veh in list(approach[lane]):
                if rng.random() < 0.05:  # leaves the network from its incoming lane
                    approach[lane].remove(veh)
                    del positions[veh]
                    continue
                moved = positions[veh] + rng.choice((0.0, rng.uniform(0.0, 40.0)))
                if ahead == math.inf and moved > length:  # enters J
                    approach[lane].remove(veh)
                    del positions[veh]
                    if rng.random() < 0.7:
                        beyond[veh] = (f":{JUNCTION_ID}_{rng.randint(0, 3)}", rng.uniform(0, 9))
                    else:  # seen straight on the outgoing edge
                        beyond[veh] = (outgoing, rng.uniform(0.0, 2.0) * car_lengths[veh])
                    continue
                positions[veh] = max(positions[veh], min(moved, ahead - 1.0, length))
                ahead = positions[veh]
            for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):  # new cars behind the last one
                room = positions[approach[lane][-1]] - 1.0 if approach[lane] else length
                if room < 0.0:
                    break
                veh = f"{lane}{len(car_speeds) + 1}"
                positions[veh] = rng.uniform(0.0, room)
                approach[lane].append(veh)
                car_speeds[veh] = rng.choice((5.0, 13.89, 30.0, rng.uniform(2.0, 20.0)))
                car_lengths[veh] = rng.choice((4.0, 4.5, 5.0, 7.5))
        cars = {veh: (INCOMING_EDGES[veh[0]], pos) for veh, pos in positions.items()}
        cars.update(beyond)
        frames.append(
            SimFrame(
                time,
                cars,
                halting={lane: rng.randint(0, 3) for lane in STAGE1_LANES},
                collisions=rng.choice((0, 0, 0, 1, 2)),
                teleports=rng.choice((0, 0, 0, 1)),
                min_expected=rng.randint(0, 4),
            )
        )
    return MockConnection(frames, lane_lengths, lane_speeds, car_speeds, car_lengths)


@dataclasses.dataclass
class ExpectedCar:
    """What the spec says ``SumoEnv`` must have recorded for one car."""

    lane: str
    arrival_time: float
    entry_time: float | None = None
    exit_time: float | None = None


class SpecOracle:
    """The spec's tracking rules (#stepping-and-tracking, #reading-vehicles), written apart."""

    def __init__(self, conn: MockConnection, zone: float | None) -> None:
        """Track the cars of ``conn``'s frames, with ``zone`` as ``control_zone_length``."""
        self.conn = conn
        self.zone = zone
        self.cars: dict[str, ExpectedCar] = {}
        self.detection_order: list[str] = []
        self.last_arrival: dict[str, float] = {}

    def update(self, frame: SimFrame) -> None:
        """Apply detection (step 4), then junction entry and exit (step 5), for ``frame``."""
        conn = self.conn
        for lane in STAGE1_LANES:
            cars = frame.cars.items()
            on_lane = [(pos, veh) for veh, (road, pos) in cars if road == INCOMING_EDGES[lane]]
            for pos, veh in sorted(on_lane, reverse=True):  # front to back
                if veh in self.cars:
                    continue
                v_free = min(conn.lane_speeds[lane], conn.car_speeds[veh])
                arrival = frame.time + max(0.0, conn.lane_lengths[lane] - pos) / v_free
                if lane in self.last_arrival:
                    arrival = max(arrival, self.last_arrival[lane] + ARRIVAL_STEP)
                self.last_arrival[lane] = arrival
                self.cars[veh] = ExpectedCar(lane, arrival)
                self.detection_order.append(veh)
        for veh, car in self.cars.items():
            if veh not in frame.cars:  # gone from the network: it has cleared J if it was in
                if car.entry_time is not None and car.exit_time is None:
                    car.exit_time = frame.time
                continue
            road, pos = frame.cars[veh]
            outgoing = OUTGOING_EDGES[car.lane]
            if car.entry_time is None and (road.startswith(f":{JUNCTION_ID}_") or road == outgoing):
                car.entry_time = frame.time
            if car.exit_time is None and road == outgoing and pos >= conn.car_lengths[veh]:
                car.exit_time = frame.time

    def waiting(self, frame: SimFrame) -> list[str]:
        """IDs that ``waiting_vehicles()`` must return after ``frame``, in order."""
        rows = []
        for veh, (road, pos) in frame.cars.items():
            car = self.cars[veh]
            if road != INCOMING_EDGES[car.lane] or car.entry_time is not None:
                continue
            if self.zone is not None and self.conn.lane_lengths[car.lane] - pos > self.zone:
                continue
            rows.append((car.arrival_time, veh))
        return [veh for _, veh in sorted(rows)]

    def junction(self) -> list[str]:
        """IDs that ``junction_vehicles()`` must return."""
        inside = [v for v, car in self.cars.items() if car.entry_time is not None]
        return sorted(v for v in inside if self.cars[v].exit_time is None)


@pytest.mark.parametrize("seed", range(20))
def test_random_runs_match_the_spec_step_by_step(
    seed: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: wrong tracking when the two lanes differ or several cars change in one step.

    Stronger than the author's single hand-made run, whose fake gives both lanes 195 m and
    10 m/s: there, mixing up ``lane_length[lane]`` or ``lane_max_speed[lane]`` between lanes
    in the arrival estimate, the control zone or the stop position goes unnoticed. Here lanes
    differ, up to 3 new cars per lane appear in one step with speeds below and above the
    limit (front-to-back order and the clamp then decide arrivals), cars enter straight onto
    the outgoing edge, exit exactly at ``pos == veh_length``, or leave the network before,
    inside or after ``J``. At every step ``StepInfo``, ``waiting_vehicles()``,
    ``junction_vehicles()`` and the ``setStop`` of a random hold must match an oracle written
    from the spec; at the end the records, queue log, counters and speed modes must too.
    Domain rule checked directly: front to back on each lane, arrivals strictly increase (no
    overtaking). ``lane_lengths`` and ``queue_records()`` must be copies: the test changes
    what they return.
    """
    rng = random.Random(seed)
    conn = random_connection(rng)
    zone = rng.choice((None, 30.0, 75.5))
    crossing_time = rng.choice((1.0, 2.0, 3.5))
    stop_margin = rng.choice((0.0, 1.0, 2.5))
    disable_right_of_way = rng.random() < 0.5
    env = mock_env(
        monkeypatch,
        tmp_path,
        conn,
        control_zone_length=zone,
        crossing_time=crossing_time,
        stop_margin=stop_margin,
        disable_right_of_way=disable_right_of_way,
    )
    oracle = SpecOracle(conn, zone)
    held: set[str] = set()

    with env:
        lane_lengths = env.lane_lengths
        assert lane_lengths == conn.lane_lengths
        # a copy: the env keeps its own lengths
        lane_lengths.update(dict.fromkeys(STAGE1_LANES, 1.0))
        for frame in conn.frames:
            info = env.step()
            oracle.update(frame)
            queues = {lane: frame.halting[lane] for lane in STAGE1_LANES}
            counts = (frame.collisions, frame.teleports, frame.min_expected)
            assert info == StepInfo(frame.time, queues, *counts)
            waiting = env.waiting_vehicles()
            assert [v.id for v in waiting] == oracle.waiting(frame), (seed, frame.time)
            for vehicle in waiting:
                car = oracle.cars[vehicle.id]
                expected = (car.lane, "straight", crossing_time)
                assert (vehicle.lane, vehicle.movement, vehicle.crossing_time) == expected
                assert vehicle.arrival_time == pytest.approx(car.arrival_time, abs=1e-9)
            assert env.junction_vehicles() == oracle.junction(), (seed, frame.time)
            arrivals = {record.id: record.arrival_time for record in env.vehicle_records()}
            for lane in STAGE1_LANES:
                cars = frame.cars.items()
                on_lane = [(pos, v) for v, (road, pos) in cars if road == INCOMING_EDGES[lane]]
                front_to_back = [arrivals[v] for _, v in sorted(on_lane, reverse=True)]
                for ahead, behind in itertools.pairwise(front_to_back):  # no overtaking
                    assert behind >= ahead + ARRIVAL_STEP - 1e-9, (seed, frame.time, lane)
                if on_lane and rng.random() < 0.3:  # hold one car of this lane
                    veh = rng.choice(on_lane)[1]
                    mark = len(conn.calls)
                    assert env.hold_vehicle(veh) is True
                    stops = [call for call in conn.calls[mark:] if call[0] == "vehicle.setStop"]
                    stop_pos = conn.lane_lengths[lane] - stop_margin
                    hold = {"pos": stop_pos, "laneIndex": 0, "duration": HOLD_DURATION}
                    expected_stops = [("vehicle.setStop", (veh, INCOMING_EDGES[lane]), hold)]
                    assert stops == ([] if veh in held else expected_stops), (seed, veh)
                    held.add(veh)
            env.queue_records().clear()  # a copy: the env keeps its own log

    records = env.vehicle_records()  # still readable after close()
    order = sorted((car.arrival_time, veh) for veh, car in oracle.cars.items())
    assert [record.id for record in records] == [veh for _, veh in order]
    for record in records:
        car = oracle.cars[record.id]
        expected = (car.lane, "straight", crossing_time, car.entry_time, car.exit_time)
        actual = (record.lane, record.movement, record.crossing_time)
        assert (*actual, record.entry_time, record.exit_time) == expected, (seed, record)
        assert record.arrival_time == pytest.approx(car.arrival_time, abs=1e-9)
    samples = [(f.time, lane, f.halting[lane]) for f in conn.frames for lane in STAGE1_LANES]
    assert env.queue_records() == samples
    totals = (sum(f.collisions for f in conn.frames), sum(f.teleports for f in conn.frames))
    assert (env.total_collisions, env.total_teleports) == totals
    modes = [args for name, args, _ in conn.calls if name == "vehicle.setSpeedMode"]
    detected = [(veh, SPEED_MODE_V2I) for veh in oracle.detection_order]
    assert modes == (detected if disable_right_of_way else [])


def test_restart_resets_held_set_counters_and_lane_clamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: ``start()`` after ``close()`` keeps tracking state from the previous run.

    Spec ``start()`` step 6 resets the vehicle records, the held set, the queue history and
    both cumulative counters; the author's restart check covers only the records and the
    queue history. A held set kept from the first run makes ``hold_vehicle`` of a re-used ID
    return ``True`` without any ``setStop``: the car is not held at all. Kept counters mix the
    safety KPIs of two runs. A lane clamp kept from the first run pushes the first car of the
    new run past its free-flow estimate (15.51 s instead of 10.0 s here), so its waiting time
    ``entry_time - arrival_time`` would come out negative.
    """
    conn = MockConnection([SimFrame(1.0, {"L1": ("L_in", 50.0)}, collisions=2, teleports=1)])
    env = mock_env(monkeypatch, tmp_path, conn)  # lanes 195 m long, limited to 10 m/s
    env.start()
    env.step()
    assert env.vehicle_records()[0].arrival_time == pytest.approx(1.0 + 145.0 / 10.0)
    assert env.hold_vehicle("L1") is True
    assert (env.total_collisions, env.total_teleports) == (2, 1)
    env.close()

    conn.frames, conn.index = [SimFrame(0.5, {"L1": ("L_in", 100.0)})], -1  # same IDs again
    env.start()
    assert (env.total_collisions, env.total_teleports) == (0, 0)
    env.step()
    (record,) = env.vehicle_records()
    assert record.arrival_time == pytest.approx(0.5 + 95.0 / 10.0)  # not 15.5 + ARRIVAL_STEP
    mark = len(conn.calls)
    assert env.hold_vehicle("L1") is True
    assert [call[0] for call in conn.calls[mark:]].count("vehicle.setStop") == 1  # held again
    env.close()


CRASHING_MEMBERS: dict[str, tuple[str, Callable[[SumoEnv], object]]] = {
    "sim_time": ("simulation.getTime", lambda env: env.sim_time),
    "is_done": ("simulation.getMinExpectedNumber", lambda env: env.is_done()),
    "waiting_vehicles": ("lane.getLastStepVehicleIDs", lambda env: env.waiting_vehicles()),
    "hold_vehicle": ("vehicle.setStop", lambda env: env.hold_vehicle("L1")),
    "release_vehicle": ("vehicle.setSpeed", lambda env: env.release_vehicle("L1")),
    "set_vehicle_speed": ("vehicle.setSpeed", lambda env: env.set_vehicle_speed("L1", 3.0)),
}
"""SumoEnv member -> (TraCI call it makes on a car on its approach, how to call the member)."""


@pytest.mark.parametrize(
    ("traci_call", "member"), CRASHING_MEMBERS.values(), ids=CRASHING_MEMBERS.keys()
)
def test_sumo_crash_outside_step_is_raised_as_sumo_error(
    traci_call: str,
    member: Callable[[SumoEnv], object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Risk: a SUMO crash outside ``step()`` leaks traci's own ``FatalTraCIError`` or is lost.

    ``SumoError`` is raised "for any SUMO/TraCI failure (crash, unexpected disconnect, ...), so
    callers never import traci.exceptions". The author's tests crash SUMO only inside
    ``step()``. ``hold_vehicle`` and ``release_vehicle`` catch ``TraCIException`` on purpose
    (refused stop, car just gone): a crash must not be swallowed there as a refusal
    (``False``) or as a benign error.
    """
    conn = MockConnection([SimFrame(1.0, {"L1": ("L_in", 100.0)})])
    env = mock_env(monkeypatch, tmp_path, conn)
    env.start()
    env.step()
    conn.failures[traci_call] = FakeFatalError("Connection closed by SUMO.")

    with pytest.raises(SumoError):
        member(env)
    env.close()


TOOLS_TRACI = '''
"""Fake traci package that exists only in $SUMO_HOME/tools (written by a verifier test)."""
from types import SimpleNamespace


class TraCIException(Exception):
    pass


class FatalTraCIError(Exception):
    pass


exceptions = SimpleNamespace(TraCIException=TraCIException, FatalTraCIError=FatalTraCIError)
started = []
_connections = {}


class _Lane:
    def getLength(self, lane_id):
        return 120.0

    def getMaxSpeed(self, lane_id):
        return 10.0


class _Connection:
    lane = _Lane()

    def close(self):
        pass


def start(cmd, label="default", **kwargs):
    started.append(label)
    _connections[label] = _Connection()


def getConnection(label="default"):
    if label not in _connections:
        raise TraCIException(label)
    return _connections[label]
'''
"""Source of the fake traci package written into ``$SUMO_HOME/tools/traci``."""


def _on_sys_path(directory: str) -> bool:
    """Return whether ``directory`` is on ``sys.path`` (compared as normalized paths)."""
    target = os.path.normcase(os.path.abspath(directory))
    entries = [entry for entry in sys.path if isinstance(entry, str) and entry]
    return any(os.path.normcase(os.path.abspath(entry)) == target for entry in entries)


class TraciOnlyInTools(importlib.abc.MetaPathFinder):
    """Import hook: traci is not installed; it exists only in ``tools`` (once that is set).

    Importing ``traci`` fails until ``tools`` is set and on ``sys.path``; it then loads from
    ``tools`` only, whatever else is installed.
    """

    def __init__(self) -> None:
        """Start with no ``tools`` directory: traci cannot be imported at all."""
        self.tools: str | None = None

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        """Refuse traci, or find it in ``tools`` only; leave every other module alone."""
        if fullname.partition(".")[0] != "traci":
            return None
        if self.tools is None or not _on_sys_path(self.tools):
            raise ImportError(f"No module named {fullname!r}")  # what Python itself says
        search = [self.tools] if fullname == "traci" else path
        return importlib.machinery.PathFinder.find_spec(fullname, search)  # type: ignore[arg-type]


@pytest.fixture
def forget_traci() -> Iterator[None]:
    """Drop every cached traci module during the test; put the cache back afterwards."""
    saved = {name: mod for name, mod in sys.modules.items() if name.partition(".")[0] == "traci"}
    for name in saved:
        del sys.modules[name]
    yield
    for name in [name for name in sys.modules if name.partition(".")[0] == "traci"]:
        del sys.modules[name]
    sys.modules.update(saved)


def test_start_finds_traci_in_sumo_home_tools_or_raises_an_install_hint(
    forget_traci: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: ``start()`` cannot use traci from ``$SUMO_HOME/tools``, or fails without a hint.

    Spec ``start()`` step 3: import traci lazily, adding ``$SUMO_HOME/tools`` to ``sys.path``
    if needed, and raise ``ImportError`` with an install hint if it is still unavailable.
    That is how a teammate with SUMO but without the PyPI package runs the project. No author
    test covers this step: their mocked traci is always importable.
    """
    sumocfg = tmp_path / "crossing.sumocfg"
    sumocfg.write_text("<configuration/>\n", encoding="utf-8")
    monkeypatch.setattr(sumo_env, "find_sumo", lambda gui=False: Path("sumo"))
    finder = TraciOnlyInTools()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    monkeypatch.setattr(sys, "path", list(sys.path))  # start() may append to it
    env = SumoEnv(SumoEnvConfig(sumocfg=sumocfg))

    monkeypatch.setenv("SUMO_HOME", str(tmp_path / "sumo_without_tools"))
    with pytest.raises(ImportError) as missing:
        env.start()
    message = str(missing.value)
    assert "traci" in message and "install" in message.lower(), message
    assert not env.is_running

    tools = tmp_path / "sumo" / "tools"
    (tools / "traci").mkdir(parents=True)
    (tools / "traci" / "__init__.py").write_text(TOOLS_TRACI, encoding="utf-8")
    monkeypatch.setenv("SUMO_HOME", str(tools.parent))
    finder.tools = str(tools)
    env.start()
    try:
        assert env.is_running
        assert env.lane_lengths == dict.fromkeys(STAGE1_LANES, 120.0)
        assert sys.modules["traci"].started  # SUMO launched by the traci of $SUMO_HOME/tools
    finally:
        env.close()


class TwoWayConnection(MockConnection):
    """A ``MockConnection`` of a two-way network, one car per manoeuvre.

    The car of ``(lane, movement)`` is called ``"<lane>_<movement>"``. Its manoeuvre has its
    own speed limit inside ``J`` (``turn_speeds``) and the car its own ``decels``.
    """

    def __init__(self, frames: list[SimFrame]) -> None:
        """Lanes of 195 m and 10 m/s; every turn speed and deceleration is different."""
        super().__init__(frames, dict.fromkeys(LANES, 195.0), dict.fromkeys(LANES, 10.0))
        self.turn_speeds = {pair: 3.0 + 0.5 * i for i, pair in enumerate(EXIT_EDGES)}
        self.decels = {f"{lane}_{m}": 2.0 + 0.3 * i for i, (lane, m) in enumerate(EXIT_EDGES)}

    def call(self, name: str, *args: object, **kwargs: object) -> object:
        """Answer the three calls of a two-way run, and the speed of the lanes inside ``J``."""
        arg = str(args[0]) if args else ""
        if name == "lane.getLinks":
            lane = LANE_OF_LANE_ID[arg]
            exits = {m: edge for (label, m), edge in EXIT_EDGES.items() if label == lane}
            return tuple(
                (f"{edge}_0", True, True, True, f":{JUNCTION_ID}_{lane}{m}_0", "M", m[0], 9.0)
                for m, edge in exits.items()
            )
        if name == "lane.getMaxSpeed" and arg.startswith(":"):
            internal = {f":{JUNCTION_ID}_{lane}{m}_0": (lane, m) for lane, m in EXIT_EDGES}
            return self.turn_speeds[internal[arg]]
        if name == "vehicle.getRoute":
            lane, _, movement = arg.partition("_")
            return (INCOMING_EDGES[lane], EXIT_EDGES[(lane, movement)])
        if name == "vehicle.getDecel":
            return self.decels[arg]
        return super().call(name, *args, **kwargs)


def test_two_way_waiting_vehicles_give_the_optimizer_every_lane_and_movement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Risk: the optimizer gets wrong or missing cars although ``vehicle_records()`` is right.

    The SUMO test of the ticket checks only the records. It still passes if
    ``waiting_vehicles()`` calls every car ``"straight"``, or leaves out lanes ``R`` and ``D``
    (they are then never held): the controller would release conflicting cars together. It
    also uses one ``decel``, so a hardcoded 4.5 goes unnoticed. Here, for the 12 manoeuvres,
    lane, movement and arrival time must follow the spec in ``waiting_vehicles()``, and the
    car stays in ``junction_vehicles()`` until its rear bumper is on its own exit edge.
    """
    cars = {f"{lane}_{movement}": (lane, movement) for lane, movement in EXIT_EDGES}
    positions = dict(zip(cars, (150.0, 149.5, 80.0) * len(LANES), strict=True))
    exits = {veh: EXIT_EDGES[pair] for veh, pair in cars.items()}
    halting = {"L": 0, "R": 1, "U": 2, "D": 3}
    frames = [
        SimFrame(1.0, {v: (INCOMING_EDGES[cars[v][0]], positions[v]) for v in cars}, halting),
        SimFrame(2.0, {v: (f":{JUNCTION_ID}_{i}", 1.0) for i, v in enumerate(cars)}),
        SimFrame(3.0, {v: (edge, 4.9) for v, edge in exits.items()}),
        SimFrame(4.0, {v: (edge, 5.0) for v, edge in exits.items()}),
    ]
    conn = TwoWayConnection(frames)
    arrivals: dict[str, float] = {}
    for lane in LANES:
        previous = -math.inf
        for veh in [v for v in cars if cars[v][0] == lane]:  # front to back
            lost = (10.0 - conn.turn_speeds[cars[veh]]) ** 2 / (2 * conn.decels[veh] * 10.0)
            raw = 1.0 + (195.0 - positions[veh]) / 10.0 + lost
            arrivals[veh] = previous = max(raw, previous + ARRIVAL_STEP)

    with mock_env(monkeypatch, tmp_path, conn, two_way=True) as env:
        assert env.step().queue_lengths == halting
        waiting = {v.id: v for v in env.waiting_vehicles()}
        assert {veh: (v.lane, v.movement) for veh, v in waiting.items()} == cars
        assert {veh: v.arrival_time for veh, v in waiting.items()} == pytest.approx(arrivals)
        inside = []
        for _ in frames[1:]:
            env.step()
            inside.append(env.junction_vehicles())
    assert inside == [sorted(cars), sorted(cars), []]


def _sumo_installed() -> bool:
    """Whether sumo, netconvert and traci (PyPI or ``$SUMO_HOME/tools``) are all available."""
    try:
        find_sumo()
        find_netconvert()
    except FileNotFoundError:
        return False
    sumo_home = os.environ.get("SUMO_HOME", "")
    in_tools = bool(sumo_home) and (Path(sumo_home) / "tools" / "traci").is_dir()
    return in_tools or importlib.util.find_spec("traci") is not None


needs_sumo = pytest.mark.skipif(not _sumo_installed(), reason="SUMO or traci is not installed")


def sumo_scenario(out_dir: Path, vehicles: list[Vehicle], sim: SimConfig | None = None) -> Path:
    """Build a stage-1 scenario for ``vehicles`` with sumo_network; return its ``.sumocfg``."""
    net = build_network(out_dir)
    routes = write_routes(vehicles, out_dir / "crossing.rou.xml")
    return write_sumocfg(net, routes, out_dir / "crossing.sumocfg", sim)


@pytest.mark.sumo
@needs_sumo
def test_sumo_real_collisions_and_teleports_reach_the_counters(tmp_path: Path) -> None:
    """Risk: the safety counters stay at 0 whatever SUMO reports.

    AC4 asserts ``total_collisions == 0`` and ``total_teleports == 0``, which counters that
    never see SUMO's events also pass; the author checks the counting only with a mocked
    TraCI. Here SUMO really produces both: two cars in the default V2I speed mode (right of
    way disabled, nobody held) reach ``J`` together and collide; a car queued behind a held
    car waits longer than ``time_to_teleport`` and teleports.
    """
    pair = [Vehicle("L1", "L", "straight", 0.0, 2.0), Vehicle("U1", "U", "straight", 0.0, 2.0)]
    with SumoEnv(SumoEnvConfig(sumocfg=sumo_scenario(tmp_path / "crash", pair))) as env:
        infos = [env.step() for _ in range(200)]  # 20 s: both reach J at about 13.8 s
    assert env.total_collisions >= 1
    assert env.total_collisions == sum(info.collisions for info in infos)

    queue = [Vehicle("L1", "L", "straight", 0.0, 2.0), Vehicle("L2", "L", "straight", 1.0, 2.0)]
    cfg = sumo_scenario(tmp_path / "jam", queue, SimConfig(time_to_teleport=3.0))
    with SumoEnv(SumoEnvConfig(sumocfg=cfg)) as env:
        infos = [env.step()]  # L1 departs at 0 s: seen after the first step
        assert env.hold_vehicle("L1")
        infos += [env.step() for _ in range(300)]  # L2 stuck behind the held L1 for > 3 s
    assert env.total_teleports >= 1
    assert env.total_teleports == sum(info.teleports for info in infos)


@pytest.mark.sumo
@needs_sumo
def test_sumo_hold_too_close_to_brake_returns_false_and_car_crosses_on_time(
    tmp_path: Path,
) -> None:
    """Risk: SUMO's real refusal of a stop is not handled as the spec says.

    Spec ``hold_vehicle`` step 5: if SUMO raises ``TraCIException`` ("e.g. the car is
    already too close to brake cleanly before stop_pos"), return ``False``; the controller
    then commits the car. The author tests this only with a fake exception. Here the hold
    comes 0.5 s before arrival (about 7 m at 13.89 m/s, while braking needs about 21 m):
    SUMO refuses, the car must not be marked held (a second call is refused again), and it
    must cross without stopping.
    """
    cfg = sumo_scenario(tmp_path, [Vehicle("U1", "U", "straight", 0.0, 2.0)])
    with SumoEnv(SumoEnvConfig(sumocfg=cfg)) as env:
        env.step()
        (detected,) = env.vehicle_records()
        while env.sim_time < detected.arrival_time - 0.5:
            env.step()
        assert env.hold_vehicle("U1") is False
        assert env.hold_vehicle("U1") is False  # the refused stop did not mark it held
        assert env.is_running
        for _ in range(600):
            if env.is_done():
                break
            env.step()
        assert env.is_done()
    (record,) = env.vehicle_records()
    assert record.entry_time is not None and record.exit_time is not None
    assert record.entry_time <= record.arrival_time + STEP_LENGTH + 1e-6  # no stop on the way
