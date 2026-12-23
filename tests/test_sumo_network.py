"""Tests for aim.sumo_network and scripts/build_sumo_network.py (specs/sumo_network.md)."""

import dataclasses
import importlib.util
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import aim.sumo_network as sumo_network
from aim import model
from aim.compatibility import COMPATIBLE_PAIRS
from aim.generator import generate_batch
from aim.model import LANES, MOVEMENTS, STAGE1_LANES, Vehicle
from aim.sumo_network import (
    COLLISION_ACTIONS,
    EXIT_EDGES,
    INCOMING_EDGES,
    JUNCTION_ID,
    JUNCTION_TYPES,
    MANOEUVRE_ROUTE_IDS,
    MAX_SPEED,
    OUTGOING_EDGES,
    ROAD_LENGTH,
    ROUTE_IDS,
    STEP_LENGTH,
    TIME_TO_TELEPORT,
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    build_network,
    find_netconvert,
    write_plain_xml,
    write_routes,
    write_sumocfg,
)

_SCI_NOTATION_RE = re.compile(r'"-?\d+(?:\.\d+)?[eE][+-]?\d+"')
_BUILD_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_sumo_network.py"
_FAKE_NETCONVERT = Path("fake-sumo") / "bin" / "netconvert"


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


def test_sumo_network_reads_stage1_lanes_from_model() -> None:
    """sumo_network reads LANES and STAGE1_LANES directly from aim.model."""
    assert sumo_network.LANES is model.LANES
    assert sumo_network.STAGE1_LANES is model.STAGE1_LANES


def test_public_constants_match_spec() -> None:
    assert JUNCTION_ID == "J"
    assert INCOMING_EDGES == {"L": "L_in", "R": "R_in", "U": "U_in", "D": "D_in"}
    assert OUTGOING_EDGES == {"L": "L_out", "R": "R_out", "U": "U_out", "D": "D_out"}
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
        for lane in STAGE1_LANES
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


def test_network_writers_emit_only_the_lanes_of_stage1_lanes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """T24 AC3: with STAGE1_LANES = ("U",), only the U connection and route_U are written."""
    monkeypatch.setattr(sumo_network, "STAGE1_LANES", ("U",))

    _, _, con_path = write_plain_xml(tmp_path)
    rou_path = write_routes([make_vehicle("U1", "U")], tmp_path / "crossing.rou.xml")

    connections = [(el.attrib["from"], el.attrib["to"]) for el in ET.parse(con_path).getroot()]
    assert connections == [("U_in", "U_out")]
    routes = ET.parse(rou_path).getroot().findall("route")
    assert [el.attrib["id"] for el in routes] == ["route_U"]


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


# --- Helpers for the compiler and build script -------------------------------


@dataclass
class FakeNetconvert:
    """Stand-in for ``subprocess.run``: records netconvert calls and writes the output file."""

    returncode: int = 0
    stderr: str = ""
    calls: list[list[str]] = field(default_factory=list)

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Record ``command``, write a placeholder ``--output-file`` on success, return result."""
        args = [str(arg) for arg in command]
        self.calls.append(args)
        if self.returncode == 0:
            Path(args[args.index("--output-file") + 1]).write_text("<net/>", encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, stdout="", stderr=self.stderr)


@pytest.fixture
def fake_netconvert(monkeypatch: pytest.MonkeyPatch) -> FakeNetconvert:
    """Replace netconvert lookup and execution so ``build_network`` runs without SUMO."""
    fake = FakeNetconvert()
    monkeypatch.setattr(sumo_network, "find_netconvert", lambda: _FAKE_NETCONVERT)
    monkeypatch.setattr(sumo_network.subprocess, "run", fake)
    return fake


def _load_build_script() -> ModuleType:
    """Import ``scripts/build_sumo_network.py`` as a module (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("build_sumo_network", _BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_which(found: dict[str | None, str], calls: list[tuple[str, str | None]]) -> Callable:
    """Return a ``shutil.which`` stub answering from ``found`` keyed by its ``path`` argument."""

    def which(cmd: str, mode: int = os.F_OK | os.X_OK, path: str | None = None) -> str | None:
        """Record the lookup and return the stubbed result for ``path``."""
        calls.append((cmd, path))
        return found.get(path)

    return which


def _plain_xml_paths(out_dir: Path, prefix: str = "crossing") -> list[Path]:
    """Return the three plain XML paths written by ``write_plain_xml``."""
    return [out_dir / f"{prefix}.{kind}.xml" for kind in ("nod", "edg", "con")]


# --- find_netconvert ---------------------------------------------------------


@pytest.mark.parametrize("on_path", [True, False], ids=["on_path", "sumo_home_fallback"])
def test_find_netconvert_on_path_then_sumo_home(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, on_path: bool
) -> None:
    """find_netconvert returns the PATH hit first, else falls back to $SUMO_HOME/bin."""
    sumo_home_bin = str(tmp_path / "bin")
    path_hit = str(Path("usr") / "bin" / "netconvert")
    home_hit = str(tmp_path / "bin" / "netconvert")
    found = {None: path_hit} if on_path else {sumo_home_bin: home_hit}
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    monkeypatch.setattr(sumo_network.shutil, "which", _fake_which(found, calls))

    result = find_netconvert()

    if on_path:
        assert result == Path(path_hit)
        assert calls == [("netconvert", None)]
    else:
        assert result == Path(home_hit)
        assert calls == [("netconvert", None), ("netconvert", sumo_home_bin)]


@pytest.mark.parametrize("sumo_home_set", [True, False], ids=["sumo_home_set", "no_sumo_home"])
def test_find_netconvert_missing_raises_file_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sumo_home_set: bool
) -> None:
    """find_netconvert raises FileNotFoundError naming netconvert when no lookup finds it."""
    if sumo_home_set:
        monkeypatch.setenv("SUMO_HOME", str(tmp_path))
    else:
        monkeypatch.delenv("SUMO_HOME", raising=False)
    monkeypatch.setattr(sumo_network.shutil, "which", _fake_which({}, []))

    with pytest.raises(FileNotFoundError, match="netconvert.*SUMO_HOME"):
        find_netconvert()


# --- build_network (mocked netconvert) ---------------------------------------


def test_build_network_writes_plain_xml_and_runs_netconvert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_netconvert: FakeNetconvert
) -> None:
    """build_network calls write_plain_xml, runs the spec netconvert command, returns <net>."""
    plain_calls: list[tuple[object, ...]] = []
    real_write_plain_xml = sumo_network.write_plain_xml

    def spy(*args: object) -> tuple[Path, Path, Path]:
        """Record the arguments and delegate to the real ``write_plain_xml``."""
        plain_calls.append(args)
        return real_write_plain_xml(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(sumo_network, "write_plain_xml", spy)
    out_dir = tmp_path / "nested" / "net"
    config = NetworkConfig(max_speed=10.0)

    net_path = build_network(str(out_dir), config, prefix="custom")

    assert plain_calls == [(str(out_dir), config, "custom")]
    nod, edg, con = _plain_xml_paths(out_dir, "custom")
    assert net_path == out_dir / "custom.net.xml"
    assert fake_netconvert.calls == [
        [
            str(_FAKE_NETCONVERT),
            "--node-files",
            str(nod),
            "--edge-files",
            str(edg),
            "--connection-files",
            str(con),
            "--no-turnarounds",
            "--output-file",
            str(net_path),
        ]
    ]
    edges_root = ET.parse(edg).getroot()
    assert all(el.attrib["speed"] == "10" for el in edges_root)


def test_build_network_nonzero_exit_raises_runtime_error_with_stderr(
    tmp_path: Path, fake_netconvert: FakeNetconvert
) -> None:
    """build_network raises RuntimeError including netconvert's stderr on a non-zero exit."""
    fake_netconvert.returncode = 1
    fake_netconvert.stderr = "Error: unknown node 'X' in edge 'L_in'"

    with pytest.raises(RuntimeError, match="unknown node 'X' in edge 'L_in'"):
        build_network(tmp_path)
    assert not (tmp_path / "crossing.net.xml").exists()


@pytest.mark.parametrize("keep_plain_xml", [True, False])
def test_build_network_keep_plain_xml(
    tmp_path: Path, fake_netconvert: FakeNetconvert, keep_plain_xml: bool
) -> None:
    """build_network keeps the plain XML files when asked, deletes them otherwise."""
    net_path = build_network(tmp_path, keep_plain_xml=keep_plain_xml)

    assert net_path.exists()
    assert [p.exists() for p in _plain_xml_paths(tmp_path)] == [keep_plain_xml] * 3


# --- scripts/build_sumo_network.py (mocked netconvert) -----------------------


def test_build_script_defaults_write_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_netconvert: FakeNetconvert
) -> None:
    """The build script uses the spec defaults and writes crossing.* into sumo/stage1."""
    script = _load_build_script()
    args = script.build_parser().parse_args([])
    assert vars(args) == {
        "two_way": False,
        "out_dir": None,
        "prefix": "crossing",
        "road_length": 200.0,
        "max_speed": 13.89,
        "junction_type": "priority",
        "n_cars": 20,
        "seed": 0,
        "arrival_rate": 0.2,
        "step_length": 0.1,
        "end_time": None,
    }

    monkeypatch.chdir(tmp_path)
    assert script.main([]) == 0

    out_dir = tmp_path / "sumo" / "stage1"
    for suffix in ("net.xml", "rou.xml", "sumocfg"):
        assert (out_dir / f"crossing.{suffix}").is_file()
    rou_root = ET.parse(out_dir / "crossing.rou.xml").getroot()
    expected = generate_batch(n_cars=20, seed=0, arrival_rate=0.2)
    assert [el.attrib["id"] for el in rou_root.findall("vehicle")] == [v.id for v in expected]
    vtype_el = rou_root.find("vType")
    assert vtype_el is not None and vtype_el.attrib["maxSpeed"] == "13.89"
    cfg_root = ET.parse(out_dir / "crossing.sumocfg").getroot()
    assert cfg_root.find("time/end") is None


def test_build_script_custom_args_reach_every_config(
    tmp_path: Path, fake_netconvert: FakeNetconvert
) -> None:
    """Every CLI argument reaches its target; --max-speed goes to the network and the vType."""
    out_dir = tmp_path / "scenario"
    argv = [
        "--out-dir",
        str(out_dir),
        "--prefix",
        "demo",
        "--road-length",
        "150",
        "--max-speed",
        "10",
        "--junction-type",
        "right_before_left",
        "--n-cars",
        "6",
        "--seed",
        "3",
        "--arrival-rate",
        "0.5",
        "--step-length",
        "0.05",
        "--end-time",
        "500",
    ]

    assert _load_build_script().main(argv) == 0

    for suffix in ("net.xml", "rou.xml", "sumocfg"):
        assert (out_dir / f"demo.{suffix}").is_file()
    nod, edg, _ = _plain_xml_paths(out_dir, "demo")
    nodes = {el.attrib["id"]: el.attrib for el in ET.parse(nod).getroot()}
    assert nodes["W"]["x"] == "-150"
    assert nodes[JUNCTION_ID]["type"] == "right_before_left"
    assert all(el.attrib["speed"] == "10" for el in ET.parse(edg).getroot())

    rou_root = ET.parse(out_dir / "demo.rou.xml").getroot()
    vtype_el = rou_root.find("vType")
    assert vtype_el is not None and vtype_el.attrib["maxSpeed"] == "10"
    expected = generate_batch(n_cars=6, seed=3, arrival_rate=0.5)
    emitted = [(el.attrib["id"], float(el.attrib["depart"])) for el in rou_root.findall("vehicle")]
    assert emitted == [(v.id, v.arrival_time) for v in expected]

    cfg_root = ET.parse(out_dir / "demo.sumocfg").getroot()
    assert _cfg_value(cfg_root, "input/net-file") == "demo.net.xml"
    assert _cfg_value(cfg_root, "input/route-files") == "demo.rou.xml"
    assert _cfg_value(cfg_root, "time/step-length") == "0.05"
    assert _cfg_value(cfg_root, "time/end") == "500"


@pytest.mark.parametrize(
    "argv",
    [["--max-speed", "0"], ["--junction-type", "unregulated"], ["--prefix", "a/b"]],
    ids=["zero_max_speed", "unregulated_junction", "prefix_with_separator"],
)
def test_build_script_invalid_argument_exits_with_usage_error(
    tmp_path: Path, fake_netconvert: FakeNetconvert, argv: list[str]
) -> None:
    """An invalid CLI value exits with code 2 before netconvert runs or any file is written."""
    out_dir = tmp_path / "scenario"
    with pytest.raises(SystemExit) as excinfo:
        _load_build_script().main(["--out-dir", str(out_dir), *argv])

    assert excinfo.value.code == 2
    assert fake_netconvert.calls == []
    assert not out_dir.exists()


# --- Integration tests with SUMO installed -----------------------------------


def _find_sumo() -> Path | None:
    """Return the ``sumo`` executable from PATH or $SUMO_HOME/bin, or ``None``."""
    found = shutil.which("sumo")
    sumo_home = os.environ.get("SUMO_HOME")
    if found is None and sumo_home:
        found = shutil.which("sumo", path=str(Path(sumo_home) / "bin"))
    return None if found is None else Path(found)


def _sumo_installed() -> bool:
    """Return True when both ``netconvert`` and ``sumo`` can be found."""
    try:
        find_netconvert()
    except FileNotFoundError:
        return False
    return _find_sumo() is not None


requires_sumo = pytest.mark.skipif(
    not _sumo_installed(),
    reason="Eclipse SUMO (netconvert and sumo) not found on PATH or in $SUMO_HOME/bin",
)


def _build_worked_example(out_dir: Path) -> Path:
    """Build the spec worked example (generate_batch(5, seed=1)); return its .sumocfg."""
    net_path = build_network(out_dir)
    rou_path = write_routes(generate_batch(5, seed=1), out_dir / "crossing.rou.xml")
    return write_sumocfg(net_path, rou_path, out_dir / "crossing.sumocfg")


def _build_with_script(out_dir: Path) -> Path:
    """Build the default scenario with scripts/build_sumo_network.py; return its .sumocfg."""
    assert _load_build_script().main(["--out-dir", str(out_dir)]) == 0
    return out_dir / "crossing.sumocfg"


@pytest.mark.sumo
@requires_sumo
def test_build_network_with_sumo_compiles_straight_only_network(tmp_path: Path) -> None:
    """The compiled .net.xml has the 4 edges, junction J and only the 2 straight connections."""
    net_path = build_network(tmp_path)

    assert net_path == tmp_path / "crossing.net.xml"
    root = ET.parse(net_path).getroot()
    edge_ids = {
        el.attrib["id"] for el in root.findall("edge") if el.attrib.get("function") != "internal"
    }
    assert edge_ids == {"L_in", "L_out", "U_in", "U_out"}
    assert JUNCTION_ID in {el.attrib["id"] for el in root.findall("junction")}
    connections = [
        (el.attrib["from"], el.attrib["to"])
        for el in root.findall("connection")
        if not el.attrib["from"].startswith(":")
    ]
    assert sorted(connections) == [("L_in", "L_out"), ("U_in", "U_out")]


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize(
    "build", [_build_worked_example, _build_with_script], ids=["worked_example", "build_script"]
)
def test_sumo_runs_scenario_without_route_or_connection_warnings(
    tmp_path: Path, build: Callable[[Path], Path]
) -> None:
    """sumo -c <cfg> --no-step-log exits 0 with no unsorted-route or connection warnings."""
    cfg_path = build(tmp_path)
    sumo = _find_sumo()
    assert sumo is not None

    result = subprocess.run(
        [str(sumo), "-c", str(cfg_path), "--no-step-log"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    bad_warnings = [
        line
        for line in output.splitlines()
        if "warning" in line.lower()
        and any(word in line.lower() for word in ("sort", "connection", "route"))
    ]
    assert bad_warnings == []


# --- Stage-2 two-way crossing tests ------------------------------------------


def test_stage2_constants_match_spec() -> None:
    """EXIT_EDGES and MANOEUVRE_ROUTE_IDS have the 12 spec entries in LANES x MOVEMENTS order."""
    expected_keys = [(lane, movement) for lane in LANES for movement in MOVEMENTS]
    assert list(EXIT_EDGES.keys()) == expected_keys
    assert EXIT_EDGES == {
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
    assert list(MANOEUVRE_ROUTE_IDS.keys()) == expected_keys
    assert MANOEUVRE_ROUTE_IDS == {
        (lane, movement): f"route_{lane}_{movement}" for lane in LANES for movement in MOVEMENTS
    }
    assert ROUTE_IDS == {"L": "route_L", "U": "route_U"}


def test_network_config_two_way_default_and_validation() -> None:
    """NetworkConfig().two_way is False; non-bool values raise ValueError naming two_way."""
    assert NetworkConfig().two_way is False
    assert NetworkConfig(two_way=True).two_way is True
    for bad in (1, "yes", None):
        with pytest.raises(ValueError, match="two_way"):
            NetworkConfig(two_way=bad)  # type: ignore[arg-type]


def test_write_plain_xml_stage2_worked_example(tmp_path: Path) -> None:
    """Stage-2 plain XML keeps Stage-1 nodes and writes 8 right-spread edges and 12 connections."""
    s1_nod, _, _ = write_plain_xml(tmp_path / "stage1")
    nod_path, edg_path, con_path = write_plain_xml(tmp_path / "stage2", NetworkConfig(two_way=True))

    assert nod_path.read_text(encoding="utf-8") == s1_nod.read_text(encoding="utf-8")

    edges = [dict(el.attrib) for el in ET.parse(edg_path).getroot()]
    expected_edges = [
        ("L_in", "W", "J"),
        ("L_out", "J", "E"),
        ("R_in", "E", "J"),
        ("R_out", "J", "W"),
        ("U_in", "N", "J"),
        ("U_out", "J", "S"),
        ("D_in", "S", "J"),
        ("D_out", "J", "N"),
    ]
    assert edges == [
        {
            "id": eid,
            "from": f_node,
            "to": t_node,
            "numLanes": "1",
            "speed": "13.89",
            "spreadType": "right",
        }
        for eid, f_node, t_node in expected_edges
    ]

    connections = [dict(el.attrib) for el in ET.parse(con_path).getroot()]
    assert connections == [
        {"from": "L_in", "to": "L_out", "fromLane": "0", "toLane": "0"},
        {"from": "L_in", "to": "D_out", "fromLane": "0", "toLane": "0"},
        {"from": "L_in", "to": "U_out", "fromLane": "0", "toLane": "0"},
        {"from": "R_in", "to": "R_out", "fromLane": "0", "toLane": "0"},
        {"from": "R_in", "to": "U_out", "fromLane": "0", "toLane": "0"},
        {"from": "R_in", "to": "D_out", "fromLane": "0", "toLane": "0"},
        {"from": "U_in", "to": "U_out", "fromLane": "0", "toLane": "0"},
        {"from": "U_in", "to": "L_out", "fromLane": "0", "toLane": "0"},
        {"from": "U_in", "to": "R_out", "fromLane": "0", "toLane": "0"},
        {"from": "D_in", "to": "D_out", "fromLane": "0", "toLane": "0"},
        {"from": "D_in", "to": "R_out", "fromLane": "0", "toLane": "0"},
        {"from": "D_in", "to": "L_out", "fromLane": "0", "toLane": "0"},
    ]
    pairs = {(c["from"], c["to"]) for c in connections}
    for uturn in (("L_in", "R_out"), ("R_in", "L_out"), ("U_in", "D_out"), ("D_in", "U_out")):
        assert uturn not in pairs


def test_write_routes_stage2_worked_example_empty_and_stage1_car(tmp_path: Path) -> None:
    """Stage-2 write_routes emits 12 routes, sorts vehicles, handles empty and Stage-1 cars."""
    vehicles = [
        Vehicle("L1", "L", "left", 0.5, 2.0),
        Vehicle("R1", "R", "right", 0.0, 2.0),
    ]
    snapshot = list(vehicles)
    out_path = tmp_path / "stage2.rou.xml"
    write_routes(vehicles, out_path, two_way=True)
    assert vehicles == snapshot

    root = ET.parse(out_path).getroot()
    expected_routes = [
        {
            "id": MANOEUVRE_ROUTE_IDS[(lane, movement)],
            "edges": f"{INCOMING_EDGES[lane]} {EXIT_EDGES[(lane, movement)]}",
        }
        for lane in LANES
        for movement in MOVEMENTS
    ]
    assert [dict(el.attrib) for el in root.findall("route")] == expected_routes
    assert [dict(el.attrib) for el in root.findall("vehicle")] == [
        {
            "id": "R1",
            "type": "car",
            "route": "route_R_right",
            "depart": "0",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
        {
            "id": "L1",
            "type": "car",
            "route": "route_L_left",
            "depart": "0.5",
            "departLane": "0",
            "departSpeed": "max",
            "departPos": "base",
        },
    ]

    empty_path = tmp_path / "empty_s2.rou.xml"
    write_routes([], empty_path, two_way=True)
    empty_root = ET.parse(empty_path).getroot()
    assert [dict(el.attrib) for el in empty_root.findall("route")] == expected_routes
    assert empty_root.findall("vehicle") == []

    s1_car_path = tmp_path / "s1_car_in_s2.rou.xml"
    write_routes([make_vehicle("L1", "L", 1.0)], s1_car_path, two_way=True)
    s1_root = ET.parse(s1_car_path).getroot()
    veh = s1_root.find("vehicle")
    assert veh is not None and veh.attrib["route"] == "route_L_straight"


def test_write_routes_stage1_and_stage2_validation_errors(tmp_path: Path) -> None:
    """write_routes validates two_way, duplicate IDs, then lane and movement in both modes."""
    for bad_two_way in (1, "yes", None):
        with pytest.raises(ValueError, match="two_way"):
            write_routes([], tmp_path / "bad_tw.rou.xml", two_way=bad_two_way)  # type: ignore[arg-type]

    # two_way=False: R straight -> lane; L left -> movement; duplicate ID -> vehicles.
    with pytest.raises(ValueError, match="lane"):
        write_routes([Vehicle("R1", "R", "straight", 0.0, 2.0)], tmp_path / "s1_lane.rou.xml")
    with pytest.raises(ValueError, match="movement"):
        write_routes([Vehicle("L1", "L", "left", 0.0, 2.0)], tmp_path / "s1_mov.rou.xml")

    # two_way=True: stand-in with lane "X" -> lane; ("L", "uturn") -> movement; dup ID -> vehicles.
    bad_lane = SimpleNamespace(id="X1", lane="X", movement="straight", arrival_time=0.0)
    with pytest.raises(ValueError, match="lane"):
        write_routes([bad_lane], tmp_path / "s2_lane.rou.xml", two_way=True)  # type: ignore[list-item]
    bad_mov = SimpleNamespace(id="L1", lane="L", movement="uturn", arrival_time=0.0)
    with pytest.raises(ValueError, match="movement"):
        write_routes([bad_mov], tmp_path / "s2_mov.rou.xml", two_way=True)  # type: ignore[list-item]
    dup_s2 = [Vehicle("R1", "R", "left", 0.0, 2.0), Vehicle("R1", "D", "right", 1.0, 2.0)]
    with pytest.raises(ValueError, match="vehicles"):
        write_routes(dup_s2, tmp_path / "s2_dup.rou.xml", two_way=True)


def test_build_script_two_way_default_and_custom_out_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_netconvert: FakeNetconvert
) -> None:
    """--two-way writes into sumo/stage2 by default (or --out-dir X) with 8 edges and 12 routes."""
    script = _load_build_script()
    monkeypatch.chdir(tmp_path)

    assert script.main(["--two-way"]) == 0
    out_dir = tmp_path / "sumo" / "stage2"
    for suffix in ("net.xml", "rou.xml", "sumocfg"):
        assert (out_dir / f"crossing.{suffix}").is_file()

    _, edg_path, con_path = _plain_xml_paths(out_dir)
    edges = list(ET.parse(edg_path).getroot())
    assert len(edges) == 8
    assert all(el.attrib["spreadType"] == "right" for el in edges)
    assert len(list(ET.parse(con_path).getroot())) == 12

    rou_root = ET.parse(out_dir / "crossing.rou.xml").getroot()
    assert len(rou_root.findall("route")) == 12
    expected = generate_batch(n_cars=20, seed=0, arrival_rate=0.2)
    emitted = [(el.attrib["id"], el.attrib["route"]) for el in rou_root.findall("vehicle")]
    assert emitted == [(v.id, f"route_{v.lane}_straight") for v in expected]

    custom_dir = tmp_path / "custom_stage2"
    assert script.main(["--two-way", "--out-dir", str(custom_dir)]) == 0
    for suffix in ("net.xml", "rou.xml", "sumocfg"):
        assert (custom_dir / f"crossing.{suffix}").is_file()


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize("junction_type", ["priority", "traffic_light"])
def test_build_network_stage2_with_sumo_compiles_and_foes_match_compatibility(
    tmp_path: Path, junction_type: str
) -> None:
    """Stage-2 .net.xml has 8 edges, 12 connections and foes matching COMPATIBLE_PAIRS."""
    net_path = build_network(tmp_path, NetworkConfig(junction_type=junction_type, two_way=True))
    root = ET.parse(net_path).getroot()

    edge_ids = {
        el.attrib["id"] for el in root.findall("edge") if el.attrib.get("function") != "internal"
    }
    assert edge_ids == {"L_in", "L_out", "R_in", "R_out", "U_in", "U_out", "D_in", "D_out"}

    junction = root.find(f"junction[@id='{JUNCTION_ID}']")
    assert junction is not None

    non_internal_conns = [
        el for el in root.findall("connection") if not el.attrib["from"].startswith(":")
    ]
    assert len(non_internal_conns) == 12

    edge_pair_to_manoeuvre = {
        (INCOMING_EDGES[lane], EXIT_EDGES[(lane, movement)]): (lane, movement)
        for lane in LANES
        for movement in MOVEMENTS
    }
    index_to_manoeuvre: dict[int, tuple[str, str]] = {}
    for conn in non_internal_conns:
        pair = (conn.attrib["from"], conn.attrib["to"])
        assert pair in edge_pair_to_manoeuvre, f"unexpected connection {pair}"
        via = conn.attrib["via"]
        prefix = f":{JUNCTION_ID}_"
        assert via.startswith(prefix) and via.endswith("_0"), f"unexpected via {via!r}"
        req_idx = int(via[len(prefix) : -2])
        index_to_manoeuvre[req_idx] = edge_pair_to_manoeuvre[pair]
    assert set(index_to_manoeuvre) == set(range(12))

    foes_by_index = {
        int(req.attrib["index"]): req.attrib["foes"] for req in junction.findall("request")
    }
    assert set(foes_by_index) == set(range(12))

    checked = 0
    for i in range(12):
        for j in range(i + 1, 12):
            m1, m2 = index_to_manoeuvre[i], index_to_manoeuvre[j]
            if m1[0] == m2[0]:
                continue
            checked += 1
            foe_ij = foes_by_index[i][-1 - j] == "1"
            foe_ji = foes_by_index[j][-1 - i] == "1"
            assert foe_ij == foe_ji
            expected_foe = frozenset({m1, m2}) not in COMPATIBLE_PAIRS
            assert foe_ij == expected_foe, (
                f"mismatch for {(m1, m2)}: sumo={foe_ij}, expected={expected_foe}"
            )
    assert checked == 54


@pytest.mark.sumo
@requires_sumo
def test_sumo_runs_stage2_all_twelve_routes_without_warnings(tmp_path: Path) -> None:
    """SUMO runs a Stage-2 scenario with one car on each of the 12 routes with zero warnings."""
    net_path = build_network(tmp_path, NetworkConfig(two_way=True))
    vehicles = [
        Vehicle(f"{lane}_{movement}", lane, movement, float(idx * 2), 2.0)
        for idx, (lane, movement) in enumerate(MANOEUVRE_ROUTE_IDS)
    ]
    rou_path = write_routes(vehicles, tmp_path / "crossing.rou.xml", two_way=True)
    cfg_path = write_sumocfg(net_path, rou_path, tmp_path / "crossing.sumocfg")

    sumo = _find_sumo()
    assert sumo is not None
    result = subprocess.run(
        [str(sumo), "-c", str(cfg_path), "--no-step-log"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    bad_warnings = [
        line
        for line in output.splitlines()
        if "warning" in line.lower()
        and any(word in line.lower() for word in ("sort", "connection", "route"))
    ]
    assert bad_warnings == []
