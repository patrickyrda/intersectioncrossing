"""Tests for the two-intersection scenario (specs/two_intersection_network.md)."""

import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import pytest

from aim.sumo_env import find_sumo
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
