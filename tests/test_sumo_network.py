"""Tests for aim.sumo_network XML builders and configs (specs/sumo_network.md)."""

import dataclasses
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from aim.generator import generate_batch
from aim.model import LANES, Vehicle
from aim.sumo_network import (
    COLLISION_ACTIONS,
    INCOMING_EDGES,
    JUNCTION_ID,
    JUNCTION_TYPES,
    MAX_SPEED,
    OUTGOING_EDGES,
    ROAD_LENGTH,
    ROUTE_IDS,
    STEP_LENGTH,
    TIME_TO_TELEPORT,
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    write_plain_xml,
    write_routes,
    write_sumocfg,
)

_SCI_NOTATION_RE = re.compile(r'"-?\d+(?:\.\d+)?[eE][+-]?\d+"')


def make_vehicle(
    id: str = "L1",
    lane: str = "L",
    arrival_time: float = 0.0,
    crossing_time: float = 2.0,
) -> Vehicle:
    """Build a stage-1 vehicle with valid defaults."""
    return Vehicle(
        id=id,
        lane=lane,
        movement="straight",
        arrival_time=arrival_time,
        crossing_time=crossing_time,
    )


def _cfg_value(root: ET.Element, xpath: str) -> str:
    """Return the ``value`` attribute of a required child element at ``xpath``."""
    el = root.find(xpath)
    assert el is not None, f"missing XML element {xpath!r}"
    return el.attrib["value"]


# --- Public constants and config defaults ------------------------------------


def test_public_constants_match_spec() -> None:
    assert JUNCTION_ID == "J"
    assert INCOMING_EDGES == {"L": "L_in", "U": "U_in"}
    assert OUTGOING_EDGES == {"L": "L_out", "U": "U_out"}
    assert ROUTE_IDS == {"L": "route_L", "U": "route_U"}
    assert JUNCTION_TYPES == ("priority", "right_before_left", "traffic_light")
    assert COLLISION_ACTIONS == ("warn", "remove", "teleport", "none")
    assert ROAD_LENGTH == 200.0
    assert MAX_SPEED == 13.89
    assert STEP_LENGTH == 0.1
    assert TIME_TO_TELEPORT == 300.0


def test_config_defaults_match_spec_and_are_frozen() -> None:
    net = NetworkConfig()
    assert net.road_length == ROAD_LENGTH
    assert net.max_speed == MAX_SPEED
    assert net.junction_type == "priority"

    vtype = VehicleTypeConfig()
    assert vtype.id == "car"
    assert vtype.length == 5.0
    assert vtype.min_gap == 2.5
    assert vtype.accel == 2.6
    assert vtype.decel == 4.5
    assert vtype.max_speed == MAX_SPEED
    assert vtype.sigma == 0.0
    assert vtype.speed_dev == 0.0
    assert vtype.tau == 1.0
    assert vtype.v_class == "passenger"

    sim = SimConfig()
    assert sim.step_length == STEP_LENGTH
    assert sim.begin_time == 0.0
    assert sim.end_time is None
    assert sim.check_junction_collisions is True
    assert sim.collision_action == "warn"
    assert sim.time_to_teleport == TIME_TO_TELEPORT

    with pytest.raises(dataclasses.FrozenInstanceError):
        net.road_length = 100.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        vtype.speed_dev = 0.1  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        sim.step_length = 0.5  # type: ignore[misc]


# --- Config validation -------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"road_length": 0.0}, "road_length"),
        ({"road_length": -50.0}, "road_length"),
        ({"road_length": float("nan")}, "road_length"),
        ({"road_length": float("inf")}, "road_length"),
        ({"max_speed": 0.0}, "max_speed"),
        ({"max_speed": -1.0}, "max_speed"),
        ({"max_speed": float("nan")}, "max_speed"),
        ({"max_speed": float("inf")}, "max_speed"),
        ({"max_speed": float("-inf")}, "max_speed"),
        ({"junction_type": "unregulated"}, "junction_type"),
        ({"junction_type": ""}, "junction_type"),
    ],
)
def test_network_config_invalid_values_raise(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        NetworkConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"id": ""}, "id"),
        ({"id": "   "}, "id"),
        ({"v_class": ""}, "v_class"),
        ({"v_class": "  "}, "v_class"),
        ({"length": 0.0}, "length"),
        ({"length": -2.0}, "length"),
        ({"length": float("inf")}, "length"),
        ({"min_gap": -0.1}, "min_gap"),
        ({"min_gap": float("nan")}, "min_gap"),
        ({"accel": 0.0}, "accel"),
        ({"accel": float("-inf")}, "accel"),
        ({"decel": 0.0}, "decel"),
        ({"decel": -4.5}, "decel"),
        ({"max_speed": 0.0}, "max_speed"),
        ({"max_speed": float("nan")}, "max_speed"),
        ({"sigma": -0.01}, "sigma"),
        ({"sigma": 1.01}, "sigma"),
        ({"sigma": float("nan")}, "sigma"),
        ({"speed_dev": -0.1}, "speed_dev"),
        ({"speed_dev": float("nan")}, "speed_dev"),
        ({"speed_dev": float("inf")}, "speed_dev"),
        ({"tau": 0.0}, "tau"),
        ({"tau": -1.0}, "tau"),
    ],
)
def test_vehicle_type_config_invalid_values_raise(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        VehicleTypeConfig(**kwargs)  # type: ignore[arg-type]


def test_vehicle_type_config_boundary_values_are_valid() -> None:
    cfg = VehicleTypeConfig(min_gap=0.0, sigma=1.0, speed_dev=0.3)
    assert cfg.min_gap == 0.0
    assert cfg.sigma == 1.0
    assert cfg.speed_dev == 0.3


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"step_length": 0.0}, "step_length"),
        ({"step_length": -0.1}, "step_length"),
        ({"step_length": float("nan")}, "step_length"),
        ({"begin_time": -1.0}, "begin_time"),
        ({"begin_time": float("inf")}, "begin_time"),
        ({"end_time": 0.0}, "end_time"),
        ({"begin_time": 10.0, "end_time": 10.0}, "end_time"),
        ({"begin_time": 10.0, "end_time": 5.0}, "end_time"),
        ({"end_time": float("nan")}, "end_time"),
        ({"end_time": float("inf")}, "end_time"),
        ({"check_junction_collisions": "true"}, "check_junction_collisions"),
        ({"collision_action": "ignore"}, "collision_action"),
        ({"time_to_teleport": 0.0}, "time_to_teleport"),
        ({"time_to_teleport": -0.5}, "time_to_teleport"),
        ({"time_to_teleport": -2.0}, "time_to_teleport"),
        ({"time_to_teleport": float("nan")}, "time_to_teleport"),
        ({"time_to_teleport": float("inf")}, "time_to_teleport"),
    ],
)
def test_sim_config_invalid_values_raise(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        SimConfig(**kwargs)  # type: ignore[arg-type]


def test_sim_config_time_to_teleport_minus_one_and_end_time_valid() -> None:
    cfg = SimConfig(begin_time=5.0, end_time=100.0, time_to_teleport=-1)
    assert cfg.time_to_teleport == -1
    assert cfg.end_time == 100.0


# --- write_plain_xml ---------------------------------------------------------


def test_write_plain_xml_worked_example_and_missing_dir(tmp_path: Path) -> None:
    out_dir = tmp_path / "nested" / "stage1"
    nod_path, edg_path, con_path = write_plain_xml(out_dir)

    assert nod_path == out_dir / "crossing.nod.xml"
    assert edg_path == out_dir / "crossing.edg.xml"
    assert con_path == out_dir / "crossing.con.xml"

    for xml_path in (nod_path, edg_path, con_path):
        raw = xml_path.read_text(encoding="utf-8")
        assert raw.startswith("<?xml version='1.0' encoding='utf-8'?>")
        assert not _SCI_NOTATION_RE.search(raw)

    nodes_root = ET.parse(nod_path).getroot()
    assert nodes_root.tag == "nodes"
    nodes = [dict(el.attrib) for el in nodes_root]
    assert nodes == [
        {"id": "W", "x": "-200", "y": "0", "type": "dead_end"},
        {"id": "E", "x": "200", "y": "0", "type": "dead_end"},
        {"id": "N", "x": "0", "y": "200", "type": "dead_end"},
        {"id": "S", "x": "0", "y": "-200", "type": "dead_end"},
        {"id": "J", "x": "0", "y": "0", "type": "priority"},
    ]

    edges_root = ET.parse(edg_path).getroot()
    assert edges_root.tag == "edges"
    edges = [dict(el.attrib) for el in edges_root]
    assert edges == [
        {
            "id": "L_in",
            "from": "W",
            "to": "J",
            "numLanes": "1",
            "speed": "13.89",
            "spreadType": "center",
        },
        {
            "id": "L_out",
            "from": "J",
            "to": "E",
            "numLanes": "1",
            "speed": "13.89",
            "spreadType": "center",
        },
        {
            "id": "U_in",
            "from": "N",
            "to": "J",
            "numLanes": "1",
            "speed": "13.89",
            "spreadType": "center",
        },
        {
            "id": "U_out",
            "from": "J",
            "to": "S",
            "numLanes": "1",
            "speed": "13.89",
            "spreadType": "center",
        },
    ]

    con_root = ET.parse(con_path).getroot()
    assert con_root.tag == "connections"
    connections = [dict(el.attrib) for el in con_root]
    assert connections == [
        {"from": "L_in", "to": "L_out", "fromLane": "0", "toLane": "0"},
        {"from": "U_in", "to": "U_out", "fromLane": "0", "toLane": "0"},
    ]
    pairs = {(c["from"], c["to"]) for c in connections}
    assert ("L_in", "U_out") not in pairs
    assert ("U_in", "L_out") not in pairs


def test_write_plain_xml_custom_config_and_plain_decimals(tmp_path: Path) -> None:
    cfg = NetworkConfig(road_length=1e-5, max_speed=10.5, junction_type="traffic_light")
    nod_path, edg_path, con_path = write_plain_xml(tmp_path, config=cfg, prefix="custom")

    assert nod_path.name == "custom.nod.xml"
    assert edg_path.name == "custom.edg.xml"
    assert con_path.name == "custom.con.xml"

    raw_nod = nod_path.read_text(encoding="utf-8")
    assert not _SCI_NOTATION_RE.search(raw_nod)

    nodes_root = ET.parse(nod_path).getroot()
    by_id = {el.attrib["id"]: el.attrib for el in nodes_root}
    assert by_id["W"]["x"] == "-0.00001"
    assert by_id["E"]["x"] == "0.00001"
    assert by_id["J"]["type"] == "traffic_light"

    edges_root = ET.parse(edg_path).getroot()
    assert all(el.attrib["speed"] == "10.5" for el in edges_root)


@pytest.mark.parametrize("prefix", ["", "a/b", "a\\b", "/crossing", "crossing\\"])
def test_write_plain_xml_invalid_prefix_raises(tmp_path: Path, prefix: str) -> None:
    with pytest.raises(ValueError, match="prefix"):
        write_plain_xml(tmp_path, prefix=prefix)


# --- write_routes ------------------------------------------------------------


def test_write_routes_worked_example(tmp_path: Path) -> None:
    vehicles = generate_batch(5, seed=1)
    assert [(v.id, v.arrival_time) for v in vehicles] == [
        ("L1", 0.36),
        ("U1", 1.1),
        ("U2", 4.67),
        ("L2", 7.31),
        ("L3", 7.56),
    ]

    out_path = tmp_path / "sub" / "crossing.rou.xml"
    returned = write_routes(vehicles, out_path)
    assert returned == out_path

    raw = out_path.read_text(encoding="utf-8")
    assert raw.startswith("<?xml version='1.0' encoding='utf-8'?>")
    assert not _SCI_NOTATION_RE.search(raw)

    root = ET.parse(out_path).getroot()
    assert root.tag == "routes"

    vtypes = root.findall("vType")
    assert len(vtypes) == 1
    assert dict(vtypes[0].attrib) == {
        "id": "car",
        "vClass": "passenger",
        "length": "5",
        "minGap": "2.5",
        "accel": "2.6",
        "decel": "4.5",
        "maxSpeed": "13.89",
        "sigma": "0",
        "speedDev": "0",
        "tau": "1",
    }

    routes = [dict(el.attrib) for el in root.findall("route")]
    assert routes == [
        {"id": ROUTE_IDS[lane], "edges": f"{INCOMING_EDGES[lane]} {OUTGOING_EDGES[lane]}"}
        for lane in LANES
    ]

    emitted = [dict(el.attrib) for el in root.findall("vehicle")]
    assert emitted == [
        {
            "id": "L1",
            "type": "car",
            "route": "route_L",
            "depart": "0.36",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
        {
            "id": "U1",
            "type": "car",
            "route": "route_U",
            "depart": "1.1",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
        {
            "id": "U2",
            "type": "car",
            "route": "route_U",
            "depart": "4.67",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
        {
            "id": "L2",
            "type": "car",
            "route": "route_L",
            "depart": "7.31",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
        {
            "id": "L3",
            "type": "car",
            "route": "route_L",
            "depart": "7.56",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
    ]


def test_write_routes_custom_speed_dev(tmp_path: Path) -> None:
    out_path = tmp_path / "crossing.rou.xml"
    vtype = VehicleTypeConfig(id="av", speed_dev=0.3)
    write_routes([make_vehicle("L1", "L", 1.0)], out_path, vtype=vtype)

    root = ET.parse(out_path).getroot()
    vtype_el = root.find("vType")
    assert vtype_el is not None
    assert vtype_el.attrib["id"] == "av"
    assert vtype_el.attrib["speedDev"] == "0.3"
    veh_el = root.find("vehicle")
    assert veh_el is not None
    assert veh_el.attrib["type"] == "av"


def test_write_routes_sorts_by_arrival_and_id_without_mutating_input(tmp_path: Path) -> None:
    vehicles = [
        make_vehicle("U2", "U", 4.0),
        make_vehicle("L2", "L", 1.0),
        make_vehicle("L1", "L", 1.0),
        make_vehicle("U1", "U", 0.5),
    ]
    snapshot = list(vehicles)
    out_path = tmp_path / "sorted.rou.xml"
    write_routes(vehicles, out_path)

    assert vehicles == snapshot
    assert all(a is b for a, b in zip(vehicles, snapshot, strict=True))

    root = ET.parse(out_path).getroot()
    emitted = [(el.attrib["id"], float(el.attrib["depart"])) for el in root.findall("vehicle")]
    assert emitted == [("U1", 0.5), ("L1", 1.0), ("L2", 1.0), ("U2", 4.0)]


def test_write_routes_empty_list(tmp_path: Path) -> None:
    out_path = tmp_path / "empty.rou.xml"
    write_routes([], out_path)

    root = ET.parse(out_path).getroot()
    assert len(root.findall("vType")) == 1
    assert [el.attrib["id"] for el in root.findall("route")] == ["route_L", "route_U"]
    assert root.findall("vehicle") == []


def test_write_routes_duplicate_id_raises(tmp_path: Path) -> None:
    vehicles = [make_vehicle("L1", "L", 0.0), make_vehicle("L1", "U", 1.0)]
    with pytest.raises(ValueError, match="vehicles"):
        write_routes(vehicles, tmp_path / "dup.rou.xml")


def test_write_routes_unknown_lane_raises(tmp_path: Path) -> None:
    bad_vehicle = SimpleNamespace(id="R1", lane="R", arrival_time=0.0)
    with pytest.raises(ValueError, match="lane"):
        write_routes([bad_vehicle], tmp_path / "bad.rou.xml")  # type: ignore[list-item]


# --- write_sumocfg -----------------------------------------------------------


def test_write_sumocfg_worked_example(tmp_path: Path) -> None:
    stage_dir = tmp_path / "sumo" / "stage1"
    net_path = stage_dir / "crossing.net.xml"
    rou_path = stage_dir / "crossing.rou.xml"
    cfg_path = stage_dir / "crossing.sumocfg"

    returned = write_sumocfg(net_path, rou_path, cfg_path)
    assert returned == cfg_path

    raw = cfg_path.read_text(encoding="utf-8")
    assert raw.startswith("<?xml version='1.0' encoding='utf-8'?>")
    assert "\\" not in raw
    assert not _SCI_NOTATION_RE.search(raw)

    root = ET.parse(cfg_path).getroot()
    assert root.tag == "configuration"
    assert _cfg_value(root, "input/net-file") == "crossing.net.xml"
    assert _cfg_value(root, "input/route-files") == "crossing.rou.xml"
    assert _cfg_value(root, "time/begin") == "0"
    assert root.find("time/end") is None
    assert _cfg_value(root, "time/step-length") == "0.1"
    assert _cfg_value(root, "processing/collision.check-junctions") == "true"
    assert _cfg_value(root, "processing/collision.action") == "warn"
    assert _cfg_value(root, "processing/time-to-teleport") == "300"


def test_write_sumocfg_nested_relative_posix_paths_and_custom_config(tmp_path: Path) -> None:
    net_path = tmp_path / "net" / "crossing.net.xml"
    rou_path = tmp_path / "routes" / "day1" / "crossing.rou.xml"
    cfg_path = tmp_path / "configs" / "run1" / "crossing.sumocfg"

    sim = SimConfig(
        step_length=0.05,
        begin_time=1.5,
        end_time=120.0,
        check_junction_collisions=False,
        collision_action="remove",
        time_to_teleport=-1,
    )
    write_sumocfg(net_path, rou_path, cfg_path, sim_config=sim)

    raw = cfg_path.read_text(encoding="utf-8")
    assert "\\" not in raw

    root = ET.parse(cfg_path).getroot()
    assert _cfg_value(root, "input/net-file") == "../../net/crossing.net.xml"
    assert _cfg_value(root, "input/route-files") == "../../routes/day1/crossing.rou.xml"
    assert _cfg_value(root, "time/begin") == "1.5"
    assert _cfg_value(root, "time/end") == "120"
    assert _cfg_value(root, "time/step-length") == "0.05"
    assert _cfg_value(root, "processing/collision.check-junctions") == "false"
    assert _cfg_value(root, "processing/collision.action") == "remove"
    assert _cfg_value(root, "processing/time-to-teleport") == "-1"
