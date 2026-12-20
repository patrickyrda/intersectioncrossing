"""Adversarial tests for aim.sumo_network compiler and scripts/build_sumo_network.py.

Spec: specs/sumo_network.md#compiling-the-network and #build-script.
"""

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from aim.generator import generate_batch
from aim.model import Vehicle
from aim.sumo_network import (
    JUNCTION_ID,
    JUNCTION_TYPES,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "build_sumo_network.py"


def _find_sumo() -> Path | None:
    """Return the ``sumo`` executable from PATH or $SUMO_HOME/bin, or ``None``."""
    found = shutil.which("sumo")
    sumo_home = os.environ.get("SUMO_HOME")
    if found is None and sumo_home:
        found = shutil.which("sumo", path=str(Path(sumo_home) / "bin"))
    return None if found is None else Path(found)


def _sumo_available() -> bool:
    """Return True when both ``netconvert`` and ``sumo`` are installed."""
    try:
        find_netconvert()
    except FileNotFoundError:
        return False
    return _find_sumo() is not None


requires_sumo = pytest.mark.skipif(not _sumo_available(), reason="Eclipse SUMO not installed")


def _run_sumo(cfg_path: Path, cwd: Path) -> tuple[int, list[str], str]:
    """Run ``sumo -c cfg --no-step-log``; return (exit code, bad warning lines, full output)."""
    sumo = _find_sumo()
    assert sumo is not None
    result = subprocess.run(
        [str(sumo), "-c", str(cfg_path), "--no-step-log"],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=120,
        check=False,
        cwd=cwd,
    )
    output = result.stdout + result.stderr
    bad = [
        line
        for line in output.splitlines()
        if ("warning" in line.lower() or "error" in line.lower())
        and any(word in line.lower() for word in ("sort", "connection", "route"))
    ]
    return result.returncode, bad, output


def _make_fake_executable(directory: Path, name: str) -> None:
    """Create an executable stub ``name`` (plus ``name.exe`` for Windows) in ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    for file_name in (name, f"{name}.exe"):
        stub = directory / file_name
        stub.write_text("", encoding="utf-8")
        stub.chmod(0o755)


# --- find_netconvert with the real shutil.which ------------------------------


@pytest.mark.parametrize("location", ["sumo_home_bin", "sumo_home_root_only"])
def test_find_netconvert_real_lookup_uses_sumo_home_bin_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, location: str
) -> None:
    """Risk: the $SUMO_HOME fallback looks in the wrong folder or fails with a real lookup.

    The author's tests replace ``shutil.which`` with a stub. This one keeps the real
    ``shutil.which`` and real files on disk, with an empty PATH folder: a netconvert in
    ``$SUMO_HOME/bin`` must be found, and one placed directly in ``$SUMO_HOME`` (not in
    ``bin``) must not be found, so FileNotFoundError is raised.
    """
    empty_path_dir = tmp_path / "empty_path"
    empty_path_dir.mkdir()
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    sumo_home = tmp_path / "sumo home"
    sumo_home.mkdir()
    target = sumo_home / "bin" if location == "sumo_home_bin" else sumo_home
    (sumo_home / "bin").mkdir(exist_ok=True)
    _make_fake_executable(target, "netconvert")
    monkeypatch.setenv("PATH", str(empty_path_dir))
    monkeypatch.setenv("SUMO_HOME", str(sumo_home))
    monkeypatch.chdir(workdir)

    if location == "sumo_home_bin":
        found = find_netconvert()
        assert isinstance(found, Path)
        assert found.parent.resolve() == (sumo_home / "bin").resolve()
        assert found.name.lower().startswith("netconvert")
    else:
        with pytest.raises(FileNotFoundError, match="netconvert"):
            find_netconvert()


# --- CLI script as a real process, with SUMO ---------------------------------


@pytest.mark.sumo
@requires_sumo
@pytest.mark.parametrize("junction_type", JUNCTION_TYPES)
def test_cli_subprocess_custom_args_reach_compiled_net_and_sumo_runs(
    tmp_path: Path, junction_type: str
) -> None:
    """Risk: the CLI fails when run as a script, or its args never reach the compiled network.

    The author's tests import the script in-process, use a fake netconvert for custom
    args, and only compile the default ``priority`` network in a folder without spaces.
    This one runs ``python scripts/build_sumo_network.py`` as a real process (``__main__``
    path), with an output folder whose name has spaces (the repo path has one), for every
    allowed ``--junction-type``. It checks the real ``.net.xml`` (J type, edge speed =
    ``--max-speed``, lane length bounded by ``--road-length``, only the 2 straight
    connections) and that SUMO runs the scenario with exit code 0 and no route warnings.
    """
    out_dir = tmp_path / "out dir with spaces"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(_REPO / "src"), env.get("PYTHONPATH", "")) if p
    )
    argv = [
        sys.executable,
        str(_SCRIPT),
        "--out-dir",
        str(out_dir),
        "--prefix",
        "demo",
        "--road-length",
        "120",
        "--max-speed",
        "10",
        "--junction-type",
        junction_type,
        "--n-cars",
        "8",
        "--seed",
        "2",
    ]
    result = subprocess.run(
        argv, capture_output=True, text=True, timeout=120, check=False, cwd=tmp_path, env=env
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for suffix in ("net.xml", "rou.xml", "sumocfg"):
        assert (out_dir / f"demo.{suffix}").is_file()

    root = ET.parse(out_dir / "demo.net.xml").getroot()
    junctions = {el.attrib["id"]: el.attrib for el in root.findall("junction")}
    assert junctions[JUNCTION_ID]["type"] == junction_type
    edges = {
        el.attrib["id"]: el for el in root.findall("edge") if not el.attrib["id"].startswith(":")
    }
    assert set(edges) == {"L_in", "L_out", "U_in", "U_out"}
    for edge in edges.values():
        lanes = edge.findall("lane")
        assert len(lanes) == 1
        assert float(lanes[0].attrib["speed"]) == pytest.approx(10.0)
        assert 0.9 * 120 < float(lanes[0].attrib["length"]) <= 120 + 1e-6
    connections = sorted(
        (el.attrib["from"], el.attrib["to"])
        for el in root.findall("connection")
        if not el.attrib["from"].startswith(":")
    )
    assert connections == [("L_in", "L_out"), ("U_in", "U_out")]

    code, bad, output = _run_sumo(out_dir / "demo.sumocfg", cwd=tmp_path)
    assert code == 0, output
    assert bad == [], output


# --- SUMO accepts every route file shape -------------------------------------


def _car(vid: str, arrival: float) -> Vehicle:
    """Build a straight car in the lane named by the first letter of ``vid``."""
    return Vehicle(vid, vid[0], "straight", arrival, 2.0)


@pytest.mark.sumo
@requires_sumo
def test_sumo_runs_edge_case_scenarios_without_route_warnings(tmp_path: Path) -> None:
    """Risk: some route files SUMO rejects or warns about (unsorted departs, empty file...).

    The author runs SUMO only on already-sorted batches (worked example and the script
    default). This one compiles the network once and runs SUMO on: no car, one car, every
    car in one lane, equal arrival times across lanes, and 3 seeded batches given in
    reverse order. Each run must exit with code 0 and print no sort, route or connection
    warning.
    """
    net_path = build_network(tmp_path)
    scenarios: dict[str, list[Vehicle]] = {
        "empty": [],
        "one_car": [_car("U1", 0.0)],
        "one_lane_reversed": [_car(f"L{k}", 2.0 * k) for k in range(5, 0, -1)],
        "cross_lane_ties": [_car("U2", 3.0), _car("L2", 3.0), _car("U1", 1.0), _car("L1", 1.0)],
    }
    for seed in range(3):
        scenarios[f"reversed_seed_{seed}"] = list(reversed(generate_batch(10, seed=seed)))

    failures = {}
    for name, vehicles in scenarios.items():
        rou_path = write_routes(vehicles, tmp_path / f"{name}.rou.xml")
        cfg_path = write_sumocfg(net_path, rou_path, tmp_path / f"{name}.sumocfg")
        code, bad, output = _run_sumo(cfg_path, cwd=tmp_path)
        if code != 0 or bad:
            failures[name] = output
    assert failures == {}
