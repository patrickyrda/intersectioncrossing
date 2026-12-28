"""SUMO XML builders and network compiler for the stage-1 one-way crossing.

See specs/sumo_network.md.
"""

import logging
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from aim.model import LANES, MOVEMENTS, STAGE1_LANES, Vehicle

logger = logging.getLogger(__name__)

JUNCTION_ID: str = "J"
"""SUMO node ID of the center intersection."""

INCOMING_EDGES: dict[str, str] = {"L": "L_in", "R": "R_in", "U": "U_in", "D": "D_in"}
"""Incoming SUMO edge ID for each lane label."""

OUTGOING_EDGES: dict[str, str] = {"L": "L_out", "R": "R_out", "U": "U_out", "D": "D_out"}
"""Outgoing SUMO edge ID for each lane label."""

EXIT_EDGES: dict[tuple[str, str], str] = {
    ("L", "straight"): "L_out",
    ("L", "left"): "D_out",
    ("L", "right"): "U_out",
    ("R", "straight"): "R_out",
    ("R", "left"): "U_out",
    ("R", "right"): "D_out",
    ("U", "straight"): "U_out",
    ("U", "left"): "L_out",
    ("U", "right"): "R_out",
    ("D", "straight"): "D_out",
    ("D", "left"): "R_out",
    ("D", "right"): "L_out",
}
"""Outgoing SUMO edge ID for each stage-2 ``(lane, movement)`` pair."""

ROUTE_IDS: dict[str, str] = {"L": "route_L", "U": "route_U"}
"""SUMO route ID for each stage-1 lane label."""

MANOEUVRE_ROUTE_IDS: dict[tuple[str, str], str] = {
    (lane, movement): f"route_{lane}_{movement}" for lane in LANES for movement in MOVEMENTS
}
"""SUMO route ID for each stage-2 ``(lane, movement)`` pair."""

JUNCTION_TYPES: tuple[str, ...] = ("priority", "right_before_left", "traffic_light")
"""Allowed SUMO node types for the center junction (``unregulated`` is disallowed)."""

COLLISION_ACTIONS: tuple[str, ...] = ("warn", "remove", "teleport", "none")
"""Allowed SUMO values for ``collision.action``."""

ROAD_LENGTH: float = 200.0
"""Default length (m) of each incoming and outgoing road arm."""

MAX_SPEED: float = 13.89
"""Default speed limit (m/s, 50 km/h) for edges and vehicles."""

STEP_LENGTH: float = 0.1
"""Default simulation step duration (s)."""

TIME_TO_TELEPORT: float = 300.0
"""Default halted duration (s) before SUMO teleports a vehicle (``-1`` disables)."""


def _validate_positive_finite(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``> 0``."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _validate_non_negative_finite(name: str, value: float) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is finite and ``>= 0``."""
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")


def _validate_non_empty_str(name: str, value: str) -> None:
    """Raise ``ValueError`` naming ``name`` unless ``value`` is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must not be empty, got {value!r}")


def _format_number(value: float) -> str:
    """Format a finite number as a plain decimal string without scientific notation."""
    if value == 0:
        return "0"
    text = format(Decimal(str(float(value))), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _write_xml(root: ET.Element, path: Path) -> None:
    """Indent and write ``root`` to ``path`` as UTF-8 with an XML declaration."""
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


@dataclass(frozen=True)
class NetworkConfig:
    """Geometry and junction configuration for the stage-1 SUMO network."""

    road_length: float = ROAD_LENGTH
    max_speed: float = MAX_SPEED
    junction_type: str = "priority"
    two_way: bool = False

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        _validate_positive_finite("road_length", self.road_length)
        _validate_positive_finite("max_speed", self.max_speed)
        if self.junction_type not in JUNCTION_TYPES:
            raise ValueError(
                f"junction_type must be one of {JUNCTION_TYPES}, got {self.junction_type!r}"
            )
        if not isinstance(self.two_way, bool):
            raise ValueError(f"two_way must be a bool, got {self.two_way!r}")


@dataclass(frozen=True)
class VehicleTypeConfig:
    """SUMO ``<vType>`` parameters for stage-1 vehicles."""

    id: str = "car"
    length: float = 5.0
    min_gap: float = 2.5
    accel: float = 2.6
    decel: float = 4.5
    max_speed: float = MAX_SPEED
    sigma: float = 0.0
    speed_dev: float = 0.0
    tau: float = 1.0
    v_class: str = "passenger"

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        _validate_non_empty_str("id", self.id)
        _validate_positive_finite("length", self.length)
        _validate_non_negative_finite("min_gap", self.min_gap)
        _validate_positive_finite("accel", self.accel)
        _validate_positive_finite("decel", self.decel)
        _validate_positive_finite("max_speed", self.max_speed)
        if (
            isinstance(self.sigma, bool)
            or not math.isfinite(self.sigma)
            or not 0.0 <= self.sigma <= 1.0
        ):
            raise ValueError(f"sigma must be finite and in [0, 1], got {self.sigma!r}")
        _validate_non_negative_finite("speed_dev", self.speed_dev)
        _validate_positive_finite("tau", self.tau)
        _validate_non_empty_str("v_class", self.v_class)


@dataclass(frozen=True)
class SimConfig:
    """Simulation timing and collision settings for a SUMO ``.sumocfg`` file."""

    step_length: float = STEP_LENGTH
    begin_time: float = 0.0
    end_time: float | None = None
    check_junction_collisions: bool = True
    collision_action: str = "warn"
    time_to_teleport: float = TIME_TO_TELEPORT

    def __post_init__(self) -> None:
        """Validate every field; raise ``ValueError`` naming the faulty field."""
        _validate_positive_finite("step_length", self.step_length)
        _validate_non_negative_finite("begin_time", self.begin_time)
        if self.end_time is not None and (
            isinstance(self.end_time, bool)
            or not math.isfinite(self.end_time)
            or self.end_time <= self.begin_time
        ):
            raise ValueError(
                f"end_time must be None or finite and > begin_time ({self.begin_time}), "
                f"got {self.end_time!r}"
            )
        if not isinstance(self.check_junction_collisions, bool):
            raise ValueError(
                f"check_junction_collisions must be a bool, got {self.check_junction_collisions!r}"
            )
        if self.collision_action not in COLLISION_ACTIONS:
            raise ValueError(
                f"collision_action must be one of {COLLISION_ACTIONS}, "
                f"got {self.collision_action!r}"
            )
        if (
            isinstance(self.time_to_teleport, bool)
            or not math.isfinite(self.time_to_teleport)
            or (self.time_to_teleport <= 0.0 and self.time_to_teleport != -1.0)
        ):
            raise ValueError(
                f"time_to_teleport must be finite and > 0 or -1, got {self.time_to_teleport!r}"
            )


def write_plain_xml(
    out_dir: str | Path,
    config: NetworkConfig | None = None,
    prefix: str = "crossing",
) -> tuple[Path, Path, Path]:
    """Write ``<prefix>.nod.xml``, ``.edg.xml`` and ``.con.xml`` for ``netconvert``.

    Args:
        out_dir: Target directory (created if missing).
        config: Network geometry and junction config; defaults to ``NetworkConfig()``.
        prefix: Base filename prefix; must be non-empty and contain no ``/`` or ``\\``.

    Returns:
        Tuple ``(nodes_path, edges_path, connections_path)``.

    Raises:
        ValueError: If ``prefix`` is empty or contains path separators.
    """
    if not prefix or "/" in prefix or "\\" in prefix:
        raise ValueError(f"prefix must be non-empty and contain no path separators, got {prefix!r}")

    cfg = NetworkConfig() if config is None else config
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    pos = _format_number(cfg.road_length)
    neg = _format_number(-cfg.road_length)
    speed = _format_number(cfg.max_speed)

    nodes_root = ET.Element("nodes")
    node_specs = (
        ("W", neg, "0", "dead_end"),
        ("E", pos, "0", "dead_end"),
        ("N", "0", pos, "dead_end"),
        ("S", "0", neg, "dead_end"),
        (JUNCTION_ID, "0", "0", cfg.junction_type),
    )
    for node_id, x_coord, y_coord, node_type in node_specs:
        ET.SubElement(nodes_root, "node", id=node_id, x=x_coord, y=y_coord, type=node_type)

    edges_root = ET.Element("edges")
    if cfg.two_way:
        edge_specs: tuple[tuple[str, str, str], ...] = (
            (INCOMING_EDGES["L"], "W", JUNCTION_ID),
            (OUTGOING_EDGES["L"], JUNCTION_ID, "E"),
            (INCOMING_EDGES["R"], "E", JUNCTION_ID),
            (OUTGOING_EDGES["R"], JUNCTION_ID, "W"),
            (INCOMING_EDGES["U"], "N", JUNCTION_ID),
            (OUTGOING_EDGES["U"], JUNCTION_ID, "S"),
            (INCOMING_EDGES["D"], "S", JUNCTION_ID),
            (OUTGOING_EDGES["D"], JUNCTION_ID, "N"),
        )
        spread_type = "right"
    else:
        edge_specs = (
            (INCOMING_EDGES["L"], "W", JUNCTION_ID),
            (OUTGOING_EDGES["L"], JUNCTION_ID, "E"),
            (INCOMING_EDGES["U"], "N", JUNCTION_ID),
            (OUTGOING_EDGES["U"], JUNCTION_ID, "S"),
        )
        spread_type = "center"
    for edge_id, from_node, to_node in edge_specs:
        ET.SubElement(
            edges_root,
            "edge",
            {
                "id": edge_id,
                "from": from_node,
                "to": to_node,
                "numLanes": "1",
                "speed": speed,
                "spreadType": spread_type,
            },
        )

    connections_root = ET.Element("connections")
    if cfg.two_way:
        for lane in LANES:
            for movement in MOVEMENTS:
                ET.SubElement(
                    connections_root,
                    "connection",
                    {
                        "from": INCOMING_EDGES[lane],
                        "to": EXIT_EDGES[(lane, movement)],
                        "fromLane": "0",
                        "toLane": "0",
                    },
                )
    else:
        for lane in STAGE1_LANES:
            ET.SubElement(
                connections_root,
                "connection",
                {
                    "from": INCOMING_EDGES[lane],
                    "to": OUTGOING_EDGES[lane],
                    "fromLane": "0",
                    "toLane": "0",
                },
            )

    nodes_path = out_path / f"{prefix}.nod.xml"
    edges_path = out_path / f"{prefix}.edg.xml"
    connections_path = out_path / f"{prefix}.con.xml"

    _write_xml(nodes_root, nodes_path)
    _write_xml(edges_root, edges_path)
    _write_xml(connections_root, connections_path)

    return nodes_path, edges_path, connections_path


def find_netconvert() -> Path:
    """Locate the SUMO ``netconvert`` executable.

    Looks on ``PATH`` first, then in ``$SUMO_HOME/bin``.

    Returns:
        Path to the ``netconvert`` executable.

    Raises:
        FileNotFoundError: If ``netconvert`` is neither on ``PATH`` nor in
            ``$SUMO_HOME/bin``.
    """
    found = shutil.which("netconvert")
    sumo_home = os.environ.get("SUMO_HOME")
    if found is None and sumo_home:
        found = shutil.which("netconvert", path=str(Path(sumo_home) / "bin"))
    if found is None:
        raise FileNotFoundError(
            "netconvert not found on PATH or in $SUMO_HOME/bin "
            f"(SUMO_HOME={sumo_home!r}); install Eclipse SUMO and add its bin "
            "directory to PATH, or set SUMO_HOME"
        )
    return Path(found)


def compile_network(
    nodes_path: Path, edges_path: Path, connections_path: Path, net_path: Path
) -> Path:
    """Compile the three plain XML files into ``net_path`` with ``netconvert``; return it.

    Raises:
        FileNotFoundError: If ``netconvert`` cannot be found.
        RuntimeError: If ``netconvert`` exits with a non-zero code (message includes stderr).
    """
    netconvert = find_netconvert()
    command = [
        str(netconvert),
        "--node-files",
        str(nodes_path),
        "--edge-files",
        str(edges_path),
        "--connection-files",
        str(connections_path),
        "--no-turnarounds",
        "--output-file",
        str(net_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"netconvert failed with exit code {result.returncode}:\n{result.stderr}"
        )
    if result.stderr:
        logger.debug("netconvert stderr:\n%s", result.stderr)
    return net_path


def build_network(
    out_dir: str | Path,
    config: NetworkConfig | None = None,
    prefix: str = "crossing",
    keep_plain_xml: bool = True,
) -> Path:
    """Write the plain XML files and compile them into ``<prefix>.net.xml`` with ``netconvert``.

    Args:
        out_dir: Target directory (created if missing).
        config: Network geometry and junction config; defaults to ``NetworkConfig()``.
        prefix: Base filename prefix; must be non-empty and contain no ``/`` or ``\\``.
        keep_plain_xml: If ``False``, delete the three plain XML files after compiling.

    Returns:
        Path of the compiled ``<out_dir>/<prefix>.net.xml``.

    Raises:
        ValueError: If ``prefix`` is invalid.
        FileNotFoundError: If ``netconvert`` cannot be found.
        RuntimeError: If ``netconvert`` exits with a non-zero code (message includes stderr).
    """
    nodes_path, edges_path, connections_path = write_plain_xml(out_dir, config, prefix)
    net_path = compile_network(
        nodes_path, edges_path, connections_path, Path(out_dir) / f"{prefix}.net.xml"
    )
    if not keep_plain_xml:
        for plain_path in (nodes_path, edges_path, connections_path):
            plain_path.unlink(missing_ok=True)
    return net_path


def _add_vtype(routes_root: ET.Element, vt: VehicleTypeConfig) -> None:
    """Add the ``<vType>`` element of ``vt`` to ``routes_root``."""
    ET.SubElement(
        routes_root,
        "vType",
        {
            "id": vt.id,
            "vClass": vt.v_class,
            "length": _format_number(vt.length),
            "minGap": _format_number(vt.min_gap),
            "accel": _format_number(vt.accel),
            "decel": _format_number(vt.decel),
            "maxSpeed": _format_number(vt.max_speed),
            "sigma": _format_number(vt.sigma),
            "speedDev": _format_number(vt.speed_dev),
            "tau": _format_number(vt.tau),
        },
    )


def write_routes(
    vehicles: list[Vehicle],
    path: str | Path,
    vtype: VehicleTypeConfig | None = None,
    two_way: bool = False,
) -> Path:
    """Write a SUMO ``.rou.xml`` file from a list of ``Vehicle`` objects.

    Vehicles are copied and sorted by ``(arrival_time, id)`` without modifying
    the caller's list.

    Args:
        vehicles: Vehicles to emit (may be empty).
        path: Destination ``.rou.xml`` path (parent directories created if needed).
        vtype: Vehicle type configuration; defaults to ``VehicleTypeConfig()``.
        two_way: If ``True``, emit the 12 stage-2 routes and accept all stage-2
            ``(lane, movement)`` pairs; otherwise emit the 2 stage-1 routes.

    Returns:
        Destination ``Path`` written on disk.

    Raises:
        ValueError: If ``two_way`` is not a ``bool``, if ``vehicles`` contains
            duplicate vehicle IDs, or if any vehicle has an invalid ``lane`` or
            ``movement`` for the selected stage.
    """
    if not isinstance(two_way, bool):
        raise ValueError(f"two_way must be a bool, got {two_way!r}")

    seen_ids: set[str] = set()
    for vehicle in vehicles:
        if vehicle.id in seen_ids:
            raise ValueError(f"vehicles contains duplicate id {vehicle.id!r}")
        seen_ids.add(vehicle.id)

    for vehicle in vehicles:
        if two_way:
            if vehicle.lane not in LANES:
                raise ValueError(
                    f"vehicle {vehicle.id!r} has unknown lane {vehicle.lane!r}; "
                    f"expected one of {LANES}"
                )
            if (vehicle.lane, vehicle.movement) not in MANOEUVRE_ROUTE_IDS:
                raise ValueError(
                    f"vehicle {vehicle.id!r} has invalid movement {vehicle.movement!r} "
                    f"for lane {vehicle.lane!r}; expected one of {MOVEMENTS}"
                )
        else:
            if vehicle.lane not in STAGE1_LANES:
                raise ValueError(
                    f"vehicle {vehicle.id!r} has unknown lane {vehicle.lane!r}; "
                    f"expected one of {STAGE1_LANES}"
                )
            if vehicle.movement != "straight":
                raise ValueError(
                    f"vehicle {vehicle.id!r} has unsupported movement {vehicle.movement!r} "
                    "for stage 1; expected 'straight'"
                )

    vt = VehicleTypeConfig() if vtype is None else vtype
    ordered = sorted(vehicles, key=lambda v: (v.arrival_time, v.id))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    routes_root = ET.Element("routes")
    _add_vtype(routes_root, vt)

    if two_way:
        for lane in LANES:
            for movement in MOVEMENTS:
                ET.SubElement(
                    routes_root,
                    "route",
                    {
                        "id": MANOEUVRE_ROUTE_IDS[(lane, movement)],
                        "edges": f"{INCOMING_EDGES[lane]} {EXIT_EDGES[(lane, movement)]}",
                    },
                )
    else:
        for lane in STAGE1_LANES:
            ET.SubElement(
                routes_root,
                "route",
                {
                    "id": ROUTE_IDS[lane],
                    "edges": f"{INCOMING_EDGES[lane]} {OUTGOING_EDGES[lane]}",
                },
            )

    for vehicle in ordered:
        route_id = (
            MANOEUVRE_ROUTE_IDS[(vehicle.lane, vehicle.movement)]
            if two_way
            else ROUTE_IDS[vehicle.lane]
        )
        ET.SubElement(
            routes_root,
            "vehicle",
            {
                "id": vehicle.id,
                "type": vt.id,
                "route": route_id,
                "depart": _format_number(vehicle.arrival_time),
                "departLane": "0",
                "departSpeed": "max",
                "departPos": "base",
            },
        )

    _write_xml(routes_root, out_path)
    return out_path


def write_sumocfg(
    net_file: str | Path,
    route_file: str | Path,
    path: str | Path,
    sim_config: SimConfig | None = None,
) -> Path:
    """Write a SUMO ``.sumocfg`` file referencing ``net_file`` and ``route_file``.

    Paths written in ``<input>`` are relative to ``Path(path).parent`` and use
    POSIX ``/`` separators.

    Args:
        net_file: Path to the compiled ``.net.xml`` file.
        route_file: Path to the ``.rou.xml`` file.
        path: Destination ``.sumocfg`` path (parent directories created if needed).
        sim_config: Simulation configuration; defaults to ``SimConfig()``.

    Returns:
        Destination ``Path`` written on disk.
    """
    cfg = SimConfig() if sim_config is None else sim_config
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    net_rel = Path(os.path.relpath(Path(net_file), start=out_path.parent)).as_posix()
    route_rel = Path(os.path.relpath(Path(route_file), start=out_path.parent)).as_posix()

    root = ET.Element("configuration")

    input_el = ET.SubElement(root, "input")
    ET.SubElement(input_el, "net-file", value=net_rel)
    ET.SubElement(input_el, "route-files", value=route_rel)

    time_el = ET.SubElement(root, "time")
    ET.SubElement(time_el, "begin", value=_format_number(cfg.begin_time))
    if cfg.end_time is not None:
        ET.SubElement(time_el, "end", value=_format_number(cfg.end_time))
    ET.SubElement(time_el, "step-length", value=_format_number(cfg.step_length))

    processing_el = ET.SubElement(root, "processing")
    ET.SubElement(
        processing_el,
        "collision.check-junctions",
        value="true" if cfg.check_junction_collisions else "false",
    )
    ET.SubElement(processing_el, "collision.action", value=cfg.collision_action)
    ET.SubElement(
        processing_el,
        "time-to-teleport",
        value=_format_number(cfg.time_to_teleport),
    )

    _write_xml(root, out_path)
    return out_path
