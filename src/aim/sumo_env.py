"""SUMO environment through TraCI: constants, errors, records, pure helpers and ``SumoEnv``.

See ``specs/sumo_env.md``. This is the only module of ``aim`` allowed to talk to
SUMO, and it never imports ``traci`` at import time: ``traci`` is imported lazily by
``SumoEnv.start()``, so everything else works without SUMO or ``traci`` installed.
"""

import importlib
import logging
import math
import numbers
import os
import shutil
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Self

from aim.model import LANES, MOVEMENTS, STAGE1_LANES, Vehicle
from aim.sumo_network import EXIT_EDGES, INCOMING_EDGES, JUNCTION_ID
from aim.two_intersection_network import CONNECTIONS, PREFIXES

__all__ = [
    "ARRIVAL_STEP",
    "CAR_SPACE",
    "DEFAULT_CROSSING_TIME",
    "EXIT_EDGES",
    "HOLD_DURATION",
    "INCOMING_EDGES",
    "JUNCTION_ID",
    "SPEED_MODE_V2I",
    "STOP_MARGIN",
    "StepInfo",
    "SumoEnv",
    "SumoEnvConfig",
    "SumoError",
    "VehicleRecord",
    "build_sumo_command",
    "estimate_arrival_time",
    "find_sumo",
]

logger = logging.getLogger(__name__)

SPEED_MODE_V2I: int = 23
"""TraCI speed mode (``0b10111``) of controlled cars: keeps the safe car-following
speed, maximum acceleration, maximum deceleration and red-light checks, and disables
bit 3 (``8``, SUMO's static junction right-of-way) so the V2I controller owns priority
at ``J``."""

DEFAULT_CROSSING_TIME: float = 2.0
"""Default ``Vehicle.crossing_time`` (s) of detected cars; placeholder until calibrated."""

STOP_MARGIN: float = 1.0
"""Distance (m) before the end of an incoming lane where held cars stop."""

HOLD_DURATION: float = 1e6
"""Stop duration (s) passed to ``setStop`` until ``release_vehicle`` cancels or resumes it."""

ARRIVAL_STEP: float = 0.01
"""Minimum gap (s) between the arrival estimates of consecutive cars of a lane."""

CAR_SPACE: float = 7.5
"""Road (m) taken by a stopped car: 5 m plus a 2.5 m gap (two intersections only)."""


class SumoError(RuntimeError):
    """Any SUMO/TraCI failure: crash, unexpected disconnect or invalid lifecycle call.

    Callers catch this error and never need to import ``traci.exceptions``.
    """


def _is_real(value: object) -> bool:
    """Return whether ``value`` is a real number (a ``bool`` is not)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _validate_positive(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``> 0``."""
    if not _is_real(value) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _validate_non_negative(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``>= 0``."""
    if not _is_real(value) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_bool(name: str, value: bool) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is a ``bool``."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")


@dataclass(frozen=True)
class SumoEnvConfig:
    """How to launch SUMO and control the crossing.

    Attributes:
        sumocfg: Path to the ``.sumocfg`` file; a non-empty ``str`` is converted to ``Path``.
        gui: Launch ``sumo-gui`` instead of ``sumo``.
        step_length: Simulation step (s) overriding the ``.sumocfg`` one; ``None`` keeps it.
        control_zone_length: Distance (m) upstream of the stop line within which
            ``waiting_vehicles()`` returns cars; ``None`` means the whole incoming lane.
        crossing_time: ``Vehicle.crossing_time`` (s) given to every detected car.
        stop_margin: Distance (m) before the end of an incoming lane where held cars stop.
        disable_right_of_way: Give ``SPEED_MODE_V2I`` to every detected car; ``False`` for
            the uncontrolled and traffic-light baselines.
        seed: SUMO random seed passed with ``--seed``; ``None`` passes no seed.
        extra_args: Extra command-line arguments appended to the SUMO command.
        two_way: ``True`` for a two-way network (4 lanes, turns), ``False`` for the
            stage-1 one-way network; must be the value the network was built with.
    """

    sumocfg: Path
    gui: bool = False
    step_length: float | None = None
    control_zone_length: float | None = None
    crossing_time: float = DEFAULT_CROSSING_TIME
    stop_margin: float = STOP_MARGIN
    disable_right_of_way: bool = True
    seed: int | None = None
    extra_args: tuple[str, ...] = ()
    two_way: bool = False

    def __post_init__(self) -> None:
        """Convert a ``str`` sumocfg to ``Path``; raise ``ValueError`` naming an invalid field."""
        sumocfg = Path(self.sumocfg) if isinstance(self.sumocfg, str) else self.sumocfg
        # Path("") becomes Path("."), so "." and blank names count as empty paths.
        if not isinstance(sumocfg, Path) or str(sumocfg).strip() in ("", "."):
            raise ValueError(f"sumocfg must be a non-empty path, got {self.sumocfg!r}")
        object.__setattr__(self, "sumocfg", sumocfg)
        _validate_bool("gui", self.gui)
        if self.step_length is not None:
            _validate_positive("step_length", self.step_length)
        if self.control_zone_length is not None:
            _validate_positive("control_zone_length", self.control_zone_length)
        _validate_positive("crossing_time", self.crossing_time)
        _validate_non_negative("stop_margin", self.stop_margin)
        _validate_bool("disable_right_of_way", self.disable_right_of_way)
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, numbers.Integral)
        ):
            raise ValueError(f"seed must be None or an int, got {self.seed!r}")
        if not isinstance(self.extra_args, tuple) or not all(
            isinstance(arg, str) for arg in self.extra_args
        ):
            raise ValueError(f"extra_args must be a tuple of str, got {self.extra_args!r}")
        _validate_bool("two_way", self.two_way)


@dataclass(frozen=True)
class VehicleRecord:
    """Raw per-vehicle observation logged for the KPIs (specs/kpis.md).

    Attributes:
        id: SUMO vehicle ID.
        lane: Lane label, from ``LANES`` (two-way) or ``STAGE1_LANES`` (one-way).
        movement: One of ``MOVEMENTS``, read from the car's route; always
            ``"straight"`` on a one-way network.
        arrival_time: Frozen free-flow junction arrival estimate (s).
        crossing_time: Crossing time given to the optimizer (s).
        entry_time: Simulation time (s) when the car entered junction ``J``; ``None`` if
            it has not entered yet.
        exit_time: Simulation time (s) when the car's rear bumper cleared junction ``J``;
            ``None`` if it has not exited yet.
    """

    id: str
    lane: str
    movement: str
    arrival_time: float
    crossing_time: float
    entry_time: float | None
    exit_time: float | None


@dataclass(frozen=True)
class StepInfo:
    """What one call to ``SumoEnv.step()`` observed.

    Attributes:
        time: Simulation time after the step (s).
        queue_lengths: Halted cars (speed ``< 0.1`` m/s) per lane label of the run; for the
            lane coming from the other intersection, those of the whole connecting road.
        collisions: Collision events during this step.
        teleports: Cars that started teleporting during this step.
        min_expected: SUMO's minimum expected number of vehicles (``0`` means all
            vehicles have left the network).
    """

    time: float
    queue_lengths: dict[str, int]
    collisions: int
    teleports: int
    min_expected: int


def find_sumo(gui: bool = False) -> Path:
    """Locate the SUMO executable: ``sumo-gui`` if ``gui`` else ``sumo``.

    Looks it up on ``PATH`` (``shutil.which``), then in ``$SUMO_HOME/bin``.

    Args:
        gui: Look for ``sumo-gui`` instead of ``sumo``.

    Returns:
        Path of the executable.

    Raises:
        FileNotFoundError: If the executable is neither on ``PATH`` nor in
            ``$SUMO_HOME/bin``.
    """
    name = "sumo-gui" if gui else "sumo"
    found = shutil.which(name)
    if found is not None:
        return Path(found)
    sumo_home = os.environ.get("SUMO_HOME", "")
    if sumo_home:
        bin_dir = Path(sumo_home) / "bin"
        suffixes = (".exe", "") if os.name == "nt" else ("",)
        for suffix in suffixes:
            candidate = bin_dir / f"{name}{suffix}"
            if candidate.is_file():
                return candidate
        searched = f"$SUMO_HOME/bin ({bin_dir})"
    else:
        searched = "$SUMO_HOME/bin (SUMO_HOME is not set)"
    raise FileNotFoundError(
        f"SUMO executable {name!r} not found on PATH or in {searched}. Install SUMO, then "
        "add its bin directory to PATH or set SUMO_HOME to the SUMO installation directory."
    )


def build_sumo_command(config: SumoEnvConfig, binary: str | Path | None = None) -> list[str]:
    """Build the command line that launches SUMO for ``config``.

    Args:
        config: SUMO environment configuration.
        binary: SUMO executable; found with ``find_sumo(config.gui)`` if ``None``.

    Returns:
        ``[binary, "-c", sumocfg, "--no-step-log"]``, then ``--step-length`` and
        ``--seed`` (each only when set in ``config``), then ``config.extra_args``.

    Raises:
        FileNotFoundError: If ``binary`` is ``None`` and SUMO cannot be found.
    """
    executable = find_sumo(config.gui) if binary is None else binary
    command = [str(executable), "-c", str(config.sumocfg), "--no-step-log"]
    if config.step_length is not None:
        command += ["--step-length", str(config.step_length)]
    if config.seed is not None:
        command += ["--seed", str(config.seed)]
    command.extend(config.extra_args)
    return command


def estimate_arrival_time(
    sim_time: float,
    lane_position: float,
    lane_length: float,
    free_flow_speed: float,
    prev_arrival_time: float | None = None,
    turn_speed: float | None = None,
    decel: float | None = None,
) -> float:
    """Estimate when a car reaches the junction in free flow.

    Args:
        sim_time: Current simulation time (s); finite and ``>= 0``.
        lane_position: Position (m) of the car along its incoming lane; finite and
            ``>= 0`` (a car past the lane end has no distance left).
        lane_length: Length (m) of the incoming lane; finite and ``> 0``.
        free_flow_speed: Free-flow speed (m/s) of the car; finite and ``> 0``.
        prev_arrival_time: Arrival estimate (s) of the previous car of the same lane,
            if any; finite and ``>= 0``.
        turn_speed: Speed limit (m/s) of the car's manoeuvre inside the junction, if
            known; finite and ``> 0``.
        decel: Deceleration (m/s^2) of the car; finite and ``> 0``, required with
            ``turn_speed``.

    Returns:
        ``sim_time + max(0, lane_length - lane_position) / free_flow_speed`` (s), plus
        the time lost braking when ``turn_speed`` is below ``free_flow_speed``, raised
        to at least ``prev_arrival_time + ARRIVAL_STEP`` when ``prev_arrival_time`` is
        given, so arrival times are strictly increasing along a lane (no overtaking).

    Raises:
        ValueError: If an input is non-finite or out of range (the message names it).
    """
    _validate_non_negative("sim_time", sim_time)
    _validate_non_negative("lane_position", lane_position)
    _validate_positive("lane_length", lane_length)
    _validate_positive("free_flow_speed", free_flow_speed)
    if prev_arrival_time is not None:
        _validate_non_negative("prev_arrival_time", prev_arrival_time)
    if turn_speed is not None:
        _validate_positive("turn_speed", turn_speed)
    if turn_speed is not None or decel is not None:
        _validate_positive("decel", decel)  # also refuses a turn_speed without decel
    remaining = max(0.0, lane_length - lane_position)
    raw = sim_time + remaining / free_flow_speed
    if turn_speed is not None:
        # Without the min, a car slower than the turn would get a delay without braking.
        junction_speed = min(free_flow_speed, turn_speed)
        raw += (free_flow_speed - junction_speed) ** 2 / (2 * decel * free_flow_speed)
    if prev_arrival_time is None:
        return float(raw)
    return float(max(raw, prev_arrival_time + ARRIVAL_STEP))


# --- SumoEnv: TraCI wrapper -------------------------------------------------------

_TRACI_HINT = (
    "traci is not available: install it with `python -m pip install traci` (it is listed "
    "in requirements.txt), or set SUMO_HOME to the SUMO installation directory so that "
    "$SUMO_HOME/tools can be used."
)


class _NotRaised(Exception):
    """Placeholder for the TraCI error classes of a ``SumoEnv`` that never started."""


def _lane_id(edge: str) -> str:
    """Return the SUMO ID of the single lane of ``edge`` (``<edge_id>_0``)."""
    return f"{edge}_0"


def _import_traci() -> ModuleType:
    """Import ``traci`` lazily, adding ``$SUMO_HOME/tools`` to ``sys.path`` if needed.

    Returns:
        The ``traci`` module.

    Raises:
        ImportError: If ``traci`` is neither installed nor found in ``$SUMO_HOME/tools``
            (the message tells how to install it).
    """
    try:
        return importlib.import_module("traci")
    except ImportError as exc:
        error = exc
    sumo_home = os.environ.get("SUMO_HOME", "")
    tools = str(Path(sumo_home) / "tools") if sumo_home else ""
    if tools and tools not in sys.path:
        sys.path.append(tools)
        try:
            return importlib.import_module("traci")
        except ImportError as exc:
            error = exc
    raise ImportError(_TRACI_HINT) from error


def _discard_connection(traci: Any, label: str | None, conn: Any) -> None:
    """Close the TraCI connection of a failed start, if there is one, ignoring TraCI errors.

    Does nothing if ``label`` is ``None``: the connection belongs to ``main``, which closes it.
    """
    if label is None:
        return
    errors = (traci.exceptions.TraCIException, traci.exceptions.FatalTraCIError)
    try:
        if conn is None:
            conn = traci.getConnection(label)  # raises if traci.start registered nothing
        conn.close()
    except errors as exc:
        logger.debug("ignored TraCI error while closing a failed SUMO start: %s", exc)


@dataclass
class _TrackedVehicle:
    """Mutable tracking state of one detected car, frozen into a ``VehicleRecord`` on demand."""

    id: str
    lane: str
    movement: str
    arrival_time: float
    crossing_time: float
    length: float
    entry_time: float | None = None
    exit_time: float | None = None

    def to_record(self) -> VehicleRecord:
        """Return the frozen ``VehicleRecord`` of this car."""
        return VehicleRecord(
            id=self.id,
            lane=self.lane,
            movement=self.movement,
            arrival_time=self.arrival_time,
            crossing_time=self.crossing_time,
            entry_time=self.entry_time,
            exit_time=self.exit_time,
        )


class SumoEnv:
    """A SUMO simulation of the crossing, driven through TraCI.

    It covers the 4 lanes and the turns of a two-way network when ``config.two_way`` is
    ``True``, else the 2 lanes of the stage-1 one-way network, straight only.

    Use it as a context manager (``with SumoEnv(config) as env:``): ``start()`` is called
    on entry and ``close()`` always on exit, without suppressing exceptions. Every
    SUMO/TraCI failure is raised as ``SumoError``, so callers never import ``traci``.

    With two intersections, there is one environment per intersection and both share one
    simulation. ``main`` launches, steps and closes SUMO, so it must step first:
    ``with SumoEnv(config, "A_") as env_a, SumoEnv(config, "B_", main=env_a) as env_b:``.
    """

    def __init__(
        self, config: SumoEnvConfig, prefix: str = "", main: "SumoEnv | None" = None
    ) -> None:
        """Create a stopped environment for ``config``; SUMO is launched by ``start()``.

        Args:
            config: How to launch SUMO and control the crossing.
            prefix: ``"A_"`` or ``"B_"`` to read only that half of the two-intersection
                network; ``""`` for a network with one intersection.
            main: The environment whose simulation is used; ``None`` launches a new one.

        Raises:
            ValueError: If ``prefix`` is neither ``""`` nor in ``PREFIXES``, or if it is set
                and ``config.two_way`` is ``False`` (the message names the parameter).
        """
        if prefix not in ("", *PREFIXES):
            raise ValueError(f"prefix must be '' or one of {PREFIXES}, got {prefix!r}")
        if prefix and not config.two_way:
            raise ValueError(f"two_way must be True with the prefix {prefix!r}, got False")
        self._config = config
        self._prefix = prefix
        self._main = main
        self._lanes = LANES if config.two_way else STAGE1_LANES
        self._incoming_edges = {lane: prefix + edge for lane, edge in INCOMING_EDGES.items()}
        self._exit_edges = {pair: prefix + edge for pair, edge in EXIT_EDGES.items()}
        self._conn: Any = None
        self._traci_error: type[Exception] = _NotRaised
        self._fatal_error: type[Exception] = _NotRaised
        self._lane_lengths: dict[str, float] = {}
        self._lane_max_speeds: dict[str, float] = {}
        self._turn_speeds: dict[tuple[str, str], float] = {}
        # (lane, edge, distance from the start of the edge to the junction), front to back.
        self._watched_edges: list[tuple[str, str, float]] = []
        # The three lanes towards the other intersection: exit lane, lane inside M, next lane.
        self._connection_lanes: list[str] = []
        self._max_cars_on_connection = 0
        self._vehicles: dict[str, _TrackedVehicle] = {}
        self._last_arrival: dict[str, float] = {}
        self._held: set[str] = set()
        self._queue_log: list[tuple[float, str, int]] = []
        self._total_collisions = 0
        self._total_teleports = 0

    def __enter__(self) -> Self:
        """Start SUMO and return this environment."""
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close SUMO; an exception raised in the ``with`` block keeps propagating."""
        self.close()

    # --- Lifecycle -----------------------------------------------------------------

    def start(self) -> None:
        """Launch SUMO, connect to it through TraCI and reset the tracking state.

        With ``main``, nothing is launched: the connection of ``main`` is used, and only
        ``main`` closes it, even if this start fails.

        Raises:
            SumoError: If SUMO is already running, ``main`` is not running, a TraCI error
                occurs during startup, or ``config.two_way`` is set for a network that is
                not two-way (the connection is closed first).
            FileNotFoundError: If ``config.sumocfg`` is not a file or SUMO cannot be found.
            ImportError: If ``traci`` cannot be imported.
            ValueError: If ``config.stop_margin`` is not shorter than every incoming lane
                (SUMO is closed first; the message names ``stop_margin``).
        """
        if self.is_running:
            raise SumoError("SUMO is already running: call close() before start()")
        if self._main is not None and not self._main.is_running:
            raise SumoError("main is not running: call its start() first")
        sumocfg = self._config.sumocfg
        if not sumocfg.is_file():
            raise FileNotFoundError(f"sumocfg file not found: {sumocfg}")
        traci = _import_traci()
        traci_error = traci.exceptions.TraCIException
        fatal_error = traci.exceptions.FatalTraCIError
        command = build_sumo_command(self._config)
        label = f"aim-sumo-env-{uuid.uuid4().hex}" if self._main is None else None
        conn: Any = None
        lane_lengths: dict[str, float] = {}
        lane_max_speeds: dict[str, float] = {}
        turn_speeds: dict[tuple[str, str], float] = {}
        watched_edges: list[tuple[str, str, float]] = []
        connection_lanes: list[str] = []
        max_cars_on_connection = 0
        try:
            if self._main is None:
                traci.start(command, label=label)
                conn = traci.getConnection(label)
            else:
                conn = self._main._conn
            for lane in self._lanes:
                lane_id = _lane_id(self._incoming_edges[lane])
                lane_lengths[lane] = float(conn.lane.getLength(lane_id))
                lane_max_speeds[lane] = float(conn.lane.getMaxSpeed(lane_id))
                watched_edges.append((lane, self._incoming_edges[lane], lane_lengths[lane]))
            if self._prefix:
                # The connecting road: one direction leaves this intersection, one reaches it.
                for exit_edge, next_edge in CONNECTIONS.items():
                    length = float(conn.lane.getLength(_lane_id(exit_edge)))
                    length += float(conn.lane.getLength(_lane_id(next_edge)))
                    if exit_edge.startswith(self._prefix):
                        max_cars_on_connection = int(length / CAR_SPACE)
                        lane_in_m = conn.lane.getLinks(_lane_id(exit_edge))[0][4]
                        connection_lanes = [_lane_id(exit_edge), lane_in_m, _lane_id(next_edge)]
                    else:
                        lane = next_edge[2]  # e.g. "R" in "A_R_in"
                        watched_edges.append((lane, exit_edge, length))
            if self._config.two_way:
                for (lane, movement), exit_edge in self._exit_edges.items():
                    for link in conn.lane.getLinks(_lane_id(self._incoming_edges[lane])):
                        # link[0] is the exit lane, link[4] the lane inside the junction.
                        if link[0] == _lane_id(exit_edge):
                            turn_speed = float(conn.lane.getMaxSpeed(link[4]))
                            turn_speeds[(lane, movement)] = turn_speed
        except (traci_error, fatal_error) as exc:
            _discard_connection(traci, label, conn)
            raise SumoError(f"could not start SUMO with {command}: {exc}") from exc
        for lane, length in lane_lengths.items():
            if self._config.stop_margin >= length:
                _discard_connection(traci, label, conn)
                raise ValueError(
                    f"stop_margin ({self._config.stop_margin} m) must be shorter than the "
                    f"incoming lane of {lane!r} ({length} m)"
                )
        if self._config.two_way and turn_speeds.keys() != EXIT_EDGES.keys():
            _discard_connection(traci, label, conn)
            missing = sorted(EXIT_EDGES.keys() - turn_speeds.keys())
            raise SumoError(f"the network is not two-way: no connection for {missing}")
        self._conn = conn
        self._traci_error = traci_error
        self._fatal_error = fatal_error
        self._lane_lengths = lane_lengths
        self._lane_max_speeds = lane_max_speeds
        self._turn_speeds = turn_speeds
        self._watched_edges = watched_edges
        self._connection_lanes = connection_lanes
        self._max_cars_on_connection = max_cars_on_connection
        self._vehicles = {}
        self._last_arrival = {}
        self._held = set()
        self._queue_log = []
        self._total_collisions = 0
        self._total_teleports = 0

    def close(self) -> None:
        """Close the TraCI connection and stop SUMO; does nothing if not running.

        A ``FatalTraCIError`` (SUMO already terminated) is ignored and the environment is
        always marked stopped. Vehicle records and queue samples stay readable. With
        ``main``, the environment is only marked stopped: ``main`` closes SUMO.
        """
        conn = self._conn
        if conn is None:
            return
        try:
            if self._main is None:
                conn.close()
        except self._fatal_error as exc:
            logger.debug("SUMO had already terminated when closing TraCI: %s", exc)
        finally:
            self._conn = None

    @property
    def is_running(self) -> bool:
        """Whether SUMO is running (between ``start()`` and ``close()``)."""
        return self._conn is not None

    @property
    def sim_time(self) -> float:
        """Current simulation time (s); raises ``SumoError`` if not running."""
        conn = self._require_running()
        with self._traci_errors("reading the simulation time"):
            return float(conn.simulation.getTime())

    @property
    def lane_lengths(self) -> dict[str, float]:
        """Copy of the incoming lane lengths (m) per lane label; ``SumoError`` if not running."""
        self._require_running()
        return dict(self._lane_lengths)

    @property
    def total_collisions(self) -> int:
        """Collision events counted over all steps since ``start()``."""
        return self._total_collisions

    @property
    def total_teleports(self) -> int:
        """Teleports started over all steps since ``start()``."""
        return self._total_teleports

    def _require_running(self) -> Any:
        """Return the TraCI connection, or raise ``SumoError`` if SUMO is not running."""
        if self._conn is None:
            raise SumoError("SumoEnv is not running: call start() first")
        return self._conn

    @contextmanager
    def _traci_errors(self, action: str) -> Iterator[None]:
        """Re-raise TraCI errors of the block as ``SumoError``, closing first if SUMO died."""
        try:
            yield
        except self._fatal_error as exc:
            self.close()
            raise SumoError(f"SUMO terminated unexpectedly while {action}: {exc}") from exc
        except self._traci_error as exc:
            raise SumoError(f"TraCI error while {action}: {exc}") from exc

    def _stop_pos(self, lane: str) -> float:
        """Position (m) on the incoming lane of ``lane`` where held cars stop."""
        return self._lane_lengths[lane] - self._config.stop_margin

    # --- Stepping and tracking -----------------------------------------------------

    def step(self) -> StepInfo:
        """Advance SUMO by one step, then update vehicle tracking, queues and counters.

        With ``main``, SUMO does not move: call ``main.step()`` first, then this one, so that
        both read the same moment.

        Returns:
            What SUMO reported after the step.

        Raises:
            SumoError: If SUMO is not running, crashed or closed during the step (the
                environment is closed, the error chained to the TraCI one), a TraCI
                call failed, or a new car's route matches no movement of its lane.
        """
        conn = self._require_running()
        with self._traci_errors("stepping the simulation"):
            if self._main is None:
                conn.simulationStep()
            now = float(conn.simulation.getTime())
            self._detect_new_vehicles(conn, now)
            self._track_junction(conn, now)
            queue_lengths = dict.fromkeys(self._lanes, 0)
            for lane, edge, _ in self._watched_edges:
                queue_lengths[lane] += int(conn.lane.getLastStepHaltingNumber(_lane_id(edge)))
            collisions = len(conn.simulation.getCollisions())
            teleports = int(conn.simulation.getStartingTeleportNumber())
            min_expected = int(conn.simulation.getMinExpectedNumber())
        self._queue_log.extend((now, lane, queue_lengths[lane]) for lane in self._lanes)
        self._total_collisions += collisions
        self._total_teleports += teleports
        return StepInfo(
            time=now,
            queue_lengths=queue_lengths,
            collisions=collisions,
            teleports=teleports,
            min_expected=min_expected,
        )

    def _detect_new_vehicles(self, conn: Any, now: float) -> None:
        """Record the cars seen for the first time on a watched edge, front to back.

        The watched edges are the incoming ones and, with two intersections, the edge that
        leads from the other intersection to one of them.
        """
        for lane, edge, distance in self._watched_edges:
            for veh_id in reversed(conn.lane.getLastStepVehicleIDs(_lane_id(edge))):
                if veh_id in self._vehicles:
                    continue
                pos = float(conn.vehicle.getLanePosition(veh_id))
                veh_max_speed = float(conn.vehicle.getMaxSpeed(veh_id))
                veh_length = float(conn.vehicle.getLength(veh_id))
                movement, turn_speed, decel = "straight", None, None
                if self._config.two_way:
                    route = conn.vehicle.getRoute(veh_id)
                    steps = list(pairwise(route))  # each edge with the one that follows it
                    incoming = self._incoming_edges[lane]
                    matches = [
                        m for m in MOVEMENTS if (incoming, self._exit_edges[(lane, m)]) in steps
                    ]
                    if not matches:
                        raise SumoError(
                            f"route {route} of vehicle {veh_id!r} matches no movement "
                            f"of lane {lane!r}"
                        )
                    movement = matches[0]
                    turn_speed = self._turn_speeds[(lane, movement)]
                    decel = float(conn.vehicle.getDecel(veh_id))
                v_free = min(self._lane_max_speeds[lane], veh_max_speed)
                arrival_time = estimate_arrival_time(
                    now,
                    pos,
                    distance,
                    v_free,
                    self._last_arrival.get(lane),
                    turn_speed,
                    decel,
                )
                self._last_arrival[lane] = arrival_time
                self._vehicles[veh_id] = _TrackedVehicle(
                    id=veh_id,
                    lane=lane,
                    movement=movement,
                    arrival_time=arrival_time,
                    crossing_time=self._config.crossing_time,
                    length=veh_length,
                )
                if self._config.disable_right_of_way:
                    conn.vehicle.setSpeedMode(veh_id, SPEED_MODE_V2I)

    def _track_junction(self, conn: Any, now: float) -> None:
        """Set the entry and exit times of the cars that reached or cleared junction ``J``."""
        junction_prefix = f":{self._prefix}{JUNCTION_ID}_"
        for vehicle in self._vehicles.values():
            if vehicle.entry_time is not None and vehicle.exit_time is not None:
                continue
            try:
                road_id = conn.vehicle.getRoadID(vehicle.id)
            except self._traci_error:
                # The car has left the network: if it was inside J, it has cleared it.
                if vehicle.entry_time is not None and vehicle.exit_time is None:
                    vehicle.exit_time = now
                continue
            exit_edge = self._exit_edges[(vehicle.lane, vehicle.movement)]
            if vehicle.entry_time is None and (
                road_id.startswith(junction_prefix) or road_id == exit_edge
            ):
                vehicle.entry_time = now
                self._held.discard(vehicle.id)
            if (
                vehicle.exit_time is None
                and road_id == exit_edge
                and float(conn.vehicle.getLanePosition(vehicle.id)) >= vehicle.length
            ):
                vehicle.exit_time = now

    def is_done(self) -> bool:
        """Whether every vehicle has left the network; raises ``SumoError`` if not running."""
        conn = self._require_running()
        with self._traci_errors("checking whether the simulation is done"):
            return int(conn.simulation.getMinExpectedNumber()) == 0

    # --- Reading vehicles ----------------------------------------------------------

    def waiting_vehicles(self) -> list[Vehicle]:
        """Cars on an incoming lane that have not entered ``J`` yet, as ``Vehicle`` objects.

        Only cars within ``config.control_zone_length`` of the stop line are returned when
        it is set. Each car keeps its ``movement``, frozen ``arrival_time`` and
        ``crossing_time``.

        Returns:
            The vehicles sorted by ``(arrival_time, id)``.

        Raises:
            SumoError: If SUMO is not running or a TraCI call fails.
        """
        conn = self._require_running()
        zone = self._config.control_zone_length
        vehicles: list[Vehicle] = []
        with self._traci_errors("reading the waiting vehicles"):
            for lane in self._lanes:
                lane_id = _lane_id(self._incoming_edges[lane])
                for veh_id in conn.lane.getLastStepVehicleIDs(lane_id):
                    tracked = self._vehicles.get(veh_id)
                    if tracked is None or tracked.entry_time is not None:
                        continue
                    if zone is not None:
                        remaining = self._lane_lengths[lane] - float(
                            conn.vehicle.getLanePosition(veh_id)
                        )
                        if remaining > zone:
                            continue
                    vehicles.append(
                        Vehicle(
                            id=veh_id,
                            lane=lane,
                            movement=tracked.movement,
                            arrival_time=tracked.arrival_time,
                            crossing_time=tracked.crossing_time,
                        )
                    )
        return sorted(vehicles, key=lambda v: (v.arrival_time, v.id))

    def junction_vehicles(self) -> list[str]:
        """Sorted IDs of the cars inside junction ``J``; raises ``SumoError`` if not running."""
        self._require_running()
        vehicles = self._vehicles.values()
        return sorted(v.id for v in vehicles if v.entry_time is not None and v.exit_time is None)

    def has_room(self, vehicle: Vehicle, released: list[Vehicle]) -> bool:
        """Whether ``vehicle`` can be released without overfilling the connecting road.

        Args:
            vehicle: Car of this intersection.
            released: Cars already released that have not left this intersection yet.

        Returns:
            ``True`` if ``vehicle`` does not go to the other intersection, or if the cars on
            its way there, plus those of ``released`` that take the same exit, are fewer than
            the cars that the connecting road can hold in that direction.

        Raises:
            SumoError: If SUMO is not running or a TraCI call fails.
        """
        conn = self._require_running()
        exit_edge = self._exit_edges[(vehicle.lane, vehicle.movement)]
        if exit_edge not in CONNECTIONS:
            return True
        n_cars = sum(self._exit_edges[(car.lane, car.movement)] == exit_edge for car in released)
        with self._traci_errors("counting the cars of the connecting road"):
            for lane_id in self._connection_lanes:
                n_cars += int(conn.lane.getLastStepVehicleNumber(lane_id))
        return n_cars < self._max_cars_on_connection

    # --- Controlling vehicles ------------------------------------------------------

    def hold_vehicle(self, veh_id: str) -> bool:
        """Make a car stop ``config.stop_margin`` before the end of its incoming lane.

        Args:
            veh_id: ID of a recorded car.

        Returns:
            ``True`` if the car is held (also when it already was), ``False`` if it is not
            recorded, not on its incoming lane, or SUMO refused the stop.

        Raises:
            SumoError: If SUMO is not running or terminated unexpectedly.
        """
        conn = self._require_running()
        if veh_id in self._held:
            return True
        tracked = self._vehicles.get(veh_id)
        if tracked is None:
            return False
        edge = self._incoming_edges[tracked.lane]
        with self._traci_errors(f"holding vehicle {veh_id!r}"):
            try:
                if conn.vehicle.getRoadID(veh_id) != edge:
                    return False
                conn.vehicle.setStop(
                    veh_id,
                    edge,
                    pos=self._stop_pos(tracked.lane),
                    laneIndex=0,
                    duration=HOLD_DURATION,
                )
            except self._traci_error as exc:
                logger.debug("could not hold vehicle %r: %s", veh_id, exc)
                return False
        self._held.add(veh_id)
        return True

    def release_vehicle(self, veh_id: str) -> None:
        """Let a car go: resume or cancel its hold, then give speed control back to SUMO.

        Args:
            veh_id: ID of the car; nothing is sent to SUMO if it is not recorded or no
                longer on its incoming lane.

        Raises:
            SumoError: If SUMO is not running or terminated unexpectedly.
        """
        conn = self._require_running()
        tracked = self._vehicles.get(veh_id)
        with self._traci_errors(f"releasing vehicle {veh_id!r}"):
            try:
                if tracked is None:
                    self._held.discard(veh_id)
                    return
                edge = self._incoming_edges[tracked.lane]
                if conn.vehicle.getRoadID(veh_id) != edge:
                    self._held.discard(veh_id)
                    return
                if veh_id in self._held:
                    if conn.vehicle.isStopped(veh_id):
                        conn.vehicle.resume(veh_id)
                    else:
                        conn.vehicle.setStop(
                            veh_id,
                            edge,
                            pos=self._stop_pos(tracked.lane),
                            laneIndex=0,
                            duration=0.0,
                        )
                    self._held.discard(veh_id)
                conn.vehicle.setSpeed(veh_id, -1.0)
            except self._traci_error as exc:
                self._held.discard(veh_id)
                logger.debug("ignored TraCI error while releasing vehicle %r: %s", veh_id, exc)

    def set_vehicle_speed(self, veh_id: str, speed: float) -> None:
        """Impose a car's speed (m/s); ``-1.0`` gives speed control back to SUMO.

        Args:
            veh_id: ID of the car.
            speed: Finite speed ``>= 0.0``, or ``-1.0``.

        Raises:
            SumoError: If SUMO is not running or the TraCI call fails.
            ValueError: If ``speed`` is not finite and ``>= 0.0`` or ``-1.0`` (the message
                names ``speed``).
        """
        conn = self._require_running()
        if not _is_real(speed) or not math.isfinite(speed) or (speed < 0.0 and speed != -1.0):
            raise ValueError(f"speed must be finite and >= 0.0, or -1.0, got {speed!r}")
        with self._traci_errors(f"setting the speed of vehicle {veh_id!r}"):
            conn.vehicle.setSpeed(veh_id, float(speed))

    # --- Raw KPI observations ------------------------------------------------------

    def vehicle_records(self) -> list[VehicleRecord]:
        """All recorded cars sorted by ``(arrival_time, id)``; also readable after ``close()``."""
        records = [vehicle.to_record() for vehicle in self._vehicles.values()]
        return sorted(records, key=lambda r: (r.arrival_time, r.id))

    def queue_records(self) -> list[tuple[float, str, int]]:
        """Copy of all ``(time, lane, queue_length)`` samples; also readable after ``close()``."""
        return list(self._queue_log)
