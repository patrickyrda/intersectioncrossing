"""SUMO environment through TraCI: constants, errors, records and pure helpers.

See ``specs/sumo_env.md``. This is the only module of ``aim`` allowed to talk to
SUMO, and it never imports ``traci`` at import time: everything defined here works
without SUMO or ``traci`` installed.
"""

import math
import numbers
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from aim.sumo_network import INCOMING_EDGES, JUNCTION_ID, OUTGOING_EDGES

__all__ = [
    "ARRIVAL_STEP",
    "DEFAULT_CROSSING_TIME",
    "HOLD_DURATION",
    "INCOMING_EDGES",
    "JUNCTION_ID",
    "OUTGOING_EDGES",
    "SPEED_MODE_V2I",
    "STOP_MARGIN",
    "StepInfo",
    "SumoEnvConfig",
    "SumoError",
    "VehicleRecord",
    "build_sumo_command",
    "estimate_arrival_time",
    "find_sumo",
]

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
    """How to launch SUMO and control the stage-1 crossing.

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


@dataclass(frozen=True)
class VehicleRecord:
    """Raw per-vehicle observation logged for the KPIs (specs/kpis.md).

    Attributes:
        id: SUMO vehicle ID.
        lane: Lane label from ``LANES`` (``"L"`` or ``"U"``).
        movement: ``"straight"`` at stage 1.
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
        queue_lengths: Halted cars (speed ``< 0.1`` m/s) per lane label (``"L"``, ``"U"``).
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

    Returns:
        ``sim_time + max(0, lane_length - lane_position) / free_flow_speed`` (s), raised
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
    remaining = max(0.0, lane_length - lane_position)
    raw = sim_time + remaining / free_flow_speed
    if prev_arrival_time is None:
        return float(raw)
    return float(max(raw, prev_arrival_time + ARRIVAL_STEP))
