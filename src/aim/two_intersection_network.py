"""SUMO scenario with two adjacent intersections, A (west) and B (east), on two-way roads.

See specs/two_intersection_network.md.
"""

import math
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from aim.model import MOVEMENTS
from aim.sumo_network import (
    EXIT_EDGES,
    NetworkConfig,
    VehicleTypeConfig,
    _add_vtype,
    _format_number,
    _validate_positive_finite,
    _write_xml,
    compile_network,
    write_plain_xml,
)

PREFIXES: tuple[str, ...] = ("A_", "B_")
"""Prefix of every SUMO name of each intersection."""

CONNECTIONS: dict[str, str] = {"A_L_out": "B_L_in", "B_R_out": "A_R_in"}
"""The edge that follows each exit onto the connecting road."""

ENTRY_EDGES: tuple[str, ...] = ("A_L_in", "A_U_in", "A_D_in", "B_R_in", "B_U_in", "B_D_in")
"""The 6 outer roads where new cars enter."""

CONNECTING_LENGTH: float = 400.0
"""Default distance (m) between the centres of the two intersections."""

MIN_CONNECTING_LENGTH: float = 100.0
"""Smallest allowed distance (m): a car needs room to brake once it is past ``M``."""

LIGHT_OFFSET: float = 2.0
"""With traffic lights, how much later (s) B turns green than A."""


@dataclass(frozen=True)
class Trip:
    """The whole route of one car, which crosses one or two intersections."""

    id: str
    depart_time: float
    edges: tuple[str, ...]


def build_two_intersection_network(
    out_dir: str | Path,
    config: NetworkConfig | None = None,
    connecting_length: float = CONNECTING_LENGTH,
    light_offset: float = LIGHT_OFFSET,
) -> Path:
    """Glue two copies of the two-way intersection together and compile the network.

    Args:
        out_dir: Target directory (created if missing).
        config: Config of both intersections; defaults to ``NetworkConfig(two_way=True)``.
            Its ``road_length`` is the length of the 6 outer roads only.
        connecting_length: Distance (m) between the centres of the two intersections.
        light_offset: How much later (s) B turns green than A; only used with
            ``config.junction_type == "traffic_light"``.

    Returns:
        Path of the compiled ``<out_dir>/crossing.net.xml``.

    Raises:
        ValueError: If ``config.two_way`` is ``False``, ``connecting_length`` is not finite
            and ``>= MIN_CONNECTING_LENGTH``, or ``light_offset`` is not finite and ``>= 0``.
        FileNotFoundError: If ``netconvert`` cannot be found.
        RuntimeError: If ``netconvert`` fails.
    """
    cfg = NetworkConfig(two_way=True) if config is None else config
    if not cfg.two_way:
        raise ValueError("two_way must be True for two intersections, got False")
    if not math.isfinite(connecting_length) or connecting_length < MIN_CONNECTING_LENGTH:
        raise ValueError(
            f"connecting_length must be finite and >= {MIN_CONNECTING_LENGTH}, "
            f"got {connecting_length!r}"
        )
    if not math.isfinite(light_offset) or light_offset < 0:
        raise ValueError(f"light_offset must be finite and >= 0, got {light_offset!r}")

    nodes_path, edges_path, connections_path = write_plain_xml(out_dir, cfg)
    for path in (nodes_path, edges_path, connections_path):
        single = ET.parse(path).getroot()
        double = ET.Element(single.tag)
        for prefix, shift in zip(PREFIXES, (0.0, connecting_length), strict=True):
            for element in single:
                if prefix + element.get("id", "") in ("A_E", "B_W"):
                    continue  # replaced by the single node M, added below
                copy = ET.SubElement(double, element.tag, element.attrib)
                for key in ("id", "from", "to"):
                    if key in copy.attrib:
                        name = prefix + copy.attrib[key]
                        copy.set(key, "M" if name in ("A_E", "B_W") else name)
                if path == nodes_path:
                    copy.set("x", _format_number(float(copy.attrib["x"]) + shift))
        if path == nodes_path:
            middle = _format_number(connecting_length / 2)
            ET.SubElement(double, "node", id="M", x=middle, y="0", type="priority")
        if path == connections_path:
            for exit_edge, next_edge in CONNECTIONS.items():
                ET.SubElement(
                    double,
                    "connection",
                    {"from": exit_edge, "to": next_edge, "fromLane": "0", "toLane": "0"},
                )
        _write_xml(double, path)

    net_path = compile_network(
        nodes_path, edges_path, connections_path, Path(out_dir) / "crossing.net.xml"
    )
    if cfg.junction_type == "traffic_light":
        net = ET.parse(net_path).getroot()
        net.find("tlLogic[@id='B_J']").set("offset", _format_number(light_offset))
        _write_xml(net, net_path)
    return net_path


def generate_trips(n_cars: int, seed: int, arrival_rate: float = 0.2) -> list[Trip]:
    """Generate random cars entering the two-intersection network with Poisson arrivals.

    Each car gets a random entry road, then a random movement at each intersection it
    crosses (the three movements are equally likely).

    Args:
        n_cars: Number of cars that enter the network (``>= 0``).
        seed: Seed for the local ``random.Random`` generator.
        arrival_rate: Mean arrivals per second per entry road (finite and ``> 0``).

    Returns:
        Trips sorted by ``(depart_time, id)``.

    Raises:
        ValueError: If ``n_cars`` or ``arrival_rate`` is invalid.
    """
    if n_cars < 0:
        raise ValueError(f"n_cars must be >= 0, got {n_cars!r}")
    _validate_positive_finite("arrival_rate", arrival_rate)

    rng = random.Random(seed)
    t = 0.0
    last_depart: dict[str, float] = {}
    counts: dict[str, int] = {}
    trips: list[Trip] = []

    for _ in range(n_cars):
        t += rng.expovariate(arrival_rate * len(ENTRY_EDGES))
        entry = rng.choice(ENTRY_EDGES)

        edges: list[str] = []
        next_edge: str | None = entry
        while next_edge is not None:  # at most twice: there are no U-turns
            prefix, lane = next_edge[:2], next_edge[2]
            exit_edge = prefix + EXIT_EDGES[(lane, rng.choice(MOVEMENTS))]
            edges += [next_edge, exit_edge]
            next_edge = CONNECTIONS.get(exit_edge)

        depart = round(t, 2)
        if entry in last_depart and depart <= last_depart[entry]:
            depart = round(last_depart[entry] + 0.01, 2)
        last_depart[entry] = depart
        counts[entry] = counts.get(entry, 0) + 1
        trip_id = f"{entry.removesuffix('_in')}{counts[entry]}"
        trips.append(Trip(id=trip_id, depart_time=depart, edges=tuple(edges)))

    return sorted(trips, key=lambda trip: (trip.depart_time, trip.id))


def write_trips(
    trips: list[Trip], path: str | Path, vtype: VehicleTypeConfig | None = None
) -> Path:
    """Write a SUMO ``.rou.xml`` file with one ``<vehicle>`` and its ``<route>`` per trip.

    Args:
        trips: Trips to write (may be empty); the list is not modified.
        path: Destination ``.rou.xml`` path (parent directories created if needed).
        vtype: Vehicle type configuration; defaults to ``VehicleTypeConfig()``.

    Returns:
        Destination ``Path`` written on disk.
    """
    vt = VehicleTypeConfig() if vtype is None else vtype
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    routes_root = ET.Element("routes")
    _add_vtype(routes_root, vt)
    for trip in sorted(trips, key=lambda trip: (trip.depart_time, trip.id)):
        vehicle = ET.SubElement(
            routes_root,
            "vehicle",
            {
                "id": trip.id,
                "type": vt.id,
                "depart": _format_number(trip.depart_time),
                "departLane": "0",
                "departSpeed": "max",
                "departPos": "base",
            },
        )
        ET.SubElement(vehicle, "route", edges=" ".join(trip.edges))

    _write_xml(routes_root, out_path)
    return out_path
