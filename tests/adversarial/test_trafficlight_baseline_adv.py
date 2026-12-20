"""Adversarial tests for aim.trafficlight_baseline (run_baseline).

Spec: specs/baseline_lights.md#run_baseline and #properties-useful-for-tests.
"""

import importlib.util
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from aim.controller import MAX_STEPS, VehicleLogRow
from aim.generator import generate_batch
from aim.model import LANES
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig, VehicleRecord, find_sumo
from aim.sumo_network import (
    INCOMING_EDGES,
    JUNCTION_ID,
    STEP_LENGTH,
    NetworkConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)
from aim.trafficlight_baseline import run_baseline

# --- Scripted fake SumoEnv ---------------------------------------------------

SCRIPT_TIMES: tuple[float, ...] = (100.0, 100.25, 101.0, 103.5, 104.0)
"""Absolute time after each step: starts far from 0 and the steps are uneven."""

COLLISIONS_AFTER: tuple[int, ...] = (0, 1, 1, 3, 3)
"""``env.total_collisions`` after 1, 2, ... steps (0 before the first step)."""

TELEPORTS_AFTER: tuple[int, ...] = (0, 0, 2, 2, 2)
"""``env.total_teleports`` after 1, 2, ... steps (0 before the first step)."""


def script_records(steps: int) -> list[VehicleRecord]:
    """Records of the scripted run after ``steps`` steps, deliberately not sorted.

    L1 is seen at step 1, enters at step 2 and exits at step 3; U1 is seen at step 2,
    enters at step 4 and exits at step 5 (when the run is done).
    """
    records = []
    if steps >= 2:
        records.append(
            VehicleRecord(
                id="U1",
                lane="U",
                movement="straight",
                arrival_time=101.5,
                crossing_time=2.5,
                entry_time=SCRIPT_TIMES[3] if steps >= 4 else None,
                exit_time=SCRIPT_TIMES[4] if steps >= 5 else None,
            )
        )
    if steps >= 1:
        records.append(
            VehicleRecord(
                id="L1",
                lane="L",
                movement="straight",
                arrival_time=100.2,
                crossing_time=2.5,
                entry_time=SCRIPT_TIMES[1] if steps >= 2 else None,
                exit_time=SCRIPT_TIMES[2] if steps >= 3 else None,
            )
        )
    return records


class ScriptedEnv:
    """Fake started ``SumoEnv`` whose totals, records and queues change at every step."""

    def __init__(self) -> None:
        """Start before the first step."""
        self.steps = 0

    @property
    def total_collisions(self) -> int:
        """Collisions so far (grows during the run, like ``SumoEnv``)."""
        return COLLISIONS_AFTER[self.steps - 1] if self.steps else 0

    @property
    def total_teleports(self) -> int:
        """Teleports so far (grows during the run, like ``SumoEnv``)."""
        return TELEPORTS_AFTER[self.steps - 1] if self.steps else 0

    def is_done(self) -> bool:
        """Done once every scripted step has run."""
        return self.steps >= len(SCRIPT_TIMES)

    def step(self) -> StepInfo:
        """Advance to the next scripted time."""
        before = (self.total_collisions, self.total_teleports)
        self.steps += 1
        return StepInfo(
            time=SCRIPT_TIMES[self.steps - 1],
            queue_lengths=dict.fromkeys(LANES, self.steps),
            collisions=self.total_collisions - before[0],
            teleports=self.total_teleports - before[1],
            min_expected=len(SCRIPT_TIMES) - self.steps,
        )

    def vehicle_records(self) -> list[VehicleRecord]:
        """Records after the steps run so far."""
        return script_records(self.steps)

    def queue_records(self) -> list[tuple[float, str, int]]:
        """One sample per lane and per step run so far."""
        return [(SCRIPT_TIMES[k], lane, k + 1) for k in range(self.steps) for lane in LANES]


@pytest.mark.parametrize("max_steps", [1, 2, 3, 4, 5, 6])
def test_result_reads_the_final_env_state_and_the_absolute_last_step_time(max_steps: int) -> None:
    """Risk: collisions/teleports read before (or during) the loop, or an elapsed duration.

    The author's fake keeps ``total_collisions`` and ``total_teleports`` constant from the
    start, so reading them before the first step also passes; then every real run would log
    0 collisions and 0 teleports, whatever happened. Its times also start at 0 with even
    steps, so ``duration_s`` as elapsed time or ``steps * step`` passes too. Here the totals
    grow, the times start at 100 s with uneven steps, and records change at every step, so
    only the env state after the last step gives the right result (truncated runs included,
    whose cars keep ``None`` entry/exit times).
    """
    env = ScriptedEnv()

    result = run_baseline(env, seed=5, max_steps=max_steps)  # type: ignore[arg-type]

    k = min(max_steps, len(SCRIPT_TIMES))
    assert result.steps_run == k == env.steps
    assert result.duration_s == SCRIPT_TIMES[k - 1]
    assert (result.collisions, result.teleports) == (
        COLLISIONS_AFTER[k - 1],
        TELEPORTS_AFTER[k - 1],
    )
    assert result.queue_log == [(SCRIPT_TIMES[i], lane, i + 1) for i in range(k) for lane in LANES]
    expected_rows = [
        VehicleLogRow(
            "traffic_lights-s5",
            rec.id,
            rec.lane,
            rec.movement,
            rec.arrival_time,
            rec.crossing_time,
            None,
            rec.entry_time,
            rec.exit_time,
        )
        for rec in sorted(script_records(k), key=lambda r: (r.arrival_time, r.id))
    ]
    assert result.vehicle_log == expected_rows
    assert result.n_vehicles == len(expected_rows)
    assert result.crossing_time == 2.5


class EndlessEnv:
    """Fake started ``SumoEnv`` that is never done and records nothing."""

    total_collisions = 0
    total_teleports = 0

    def __init__(self) -> None:
        """Start before the first step."""
        self.steps = 0

    def is_done(self) -> bool:
        """Never done."""
        return False

    def step(self) -> StepInfo:
        """Advance by 0.1 s."""
        self.steps += 1
        return StepInfo(
            time=self.steps / 10, queue_lengths={}, collisions=0, teleports=0, min_expected=1
        )

    def vehicle_records(self) -> list[VehicleRecord]:
        """No car."""
        return []

    def queue_records(self) -> list[tuple[float, str, int]]:
        """No sample."""
        return []


def test_signature_defaults_to_max_steps_and_keeps_the_spec_parameter_order() -> None:
    """Risk: the default step limit or the parameter order differs from the spec signature.

    The author always passes ``max_steps`` explicitly or uses a fake that ends after 22
    steps, so a smaller default (say 10_000) is never noticed: it silently cuts long runs,
    leaving cars without ``exit_time``. The spec signature is
    ``run_baseline(env, seed=0, arrival_rate=None, run_id=None, max_steps=MAX_STEPS)``;
    here a never-done env must run exactly ``MAX_STEPS`` steps by default, and positional
    arguments must land on ``seed``, ``arrival_rate``, ``run_id``, ``max_steps``.
    """
    endless = EndlessEnv()
    result = run_baseline(endless)  # type: ignore[arg-type]
    assert result.steps_run == endless.steps == MAX_STEPS
    assert result.duration_s == MAX_STEPS / 10

    positional = run_baseline(EndlessEnv(), 7, 0.3, "custom-run", 4)  # type: ignore[arg-type]
    assert (positional.seed, positional.arrival_rate) == (7, 0.3)
    assert (positional.run_id, positional.steps_run) == ("custom-run", 4)


# --- With SUMO -----------------------------------------------------------------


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


def light_program(net_path: Path) -> tuple[list[tuple[float, str]], dict[str, int]]:
    """Return the static program of ``J`` as ``(duration, state)`` phases and each lane's link."""
    root = ET.parse(net_path).getroot()
    (program,) = [tl for tl in root.iter("tlLogic") if tl.get("id") == JUNCTION_ID]
    # The model below starts phase 0 at t = 0, as SUMO's default program (offset 0) does.
    assert float(program.get("offset", "0")) == 0.0
    phases = [(float(p.get("duration", "0")), p.get("state", "")) for p in program.iter("phase")]
    link_by_edge = {
        c.get("from"): int(c.get("linkIndex", "-1"))
        for c in root.iter("connection")
        if c.get("tl") == JUNCTION_ID
    }
    return phases, {lane: link_by_edge[INCOMING_EDGES[lane]] for lane in LANES}


def signal_at(phases: list[tuple[float, str]], link: int, time: float) -> str:
    """Signal of ``link`` at ``time`` in a static program that starts its cycle at t = 0."""
    position = time % sum(duration for duration, _ in phases)
    start = 0.0
    for duration, state in phases:
        if position < start + duration:
            return state[link]
        start += duration
    return phases[-1][1][link]


def light_scenario(out_dir: Path, seed: int) -> tuple[Path, Path]:
    """Build the stage-1 light scenario with 20 cars of ``generate_batch``; return net and cfg."""
    vehicles = generate_batch(20, seed=seed, arrival_rate=0.2)
    net = build_network(out_dir, NetworkConfig(junction_type="traffic_light"))
    routes = write_routes(vehicles, out_dir / "crossing.rou.xml")
    return net, write_sumocfg(net, routes, out_dir / "crossing.sumocfg")


@pytest.mark.sumo
@needs_sumo
def test_sumo_cars_obey_the_light_and_never_enter_on_red(tmp_path: Path) -> None:
    """Risk: the baseline is not really regulated by the light ("Cars obey the light").

    The author checks ``collisions == 0`` and ``teleports == 0``, which do not show that the
    light controls anything. Here the fixed-time program is read from the ``.net.xml`` and,
    for every car, the signal of its link during the step in which it entered ``J`` must be
    green or yellow, never red. The scenario must also contain cars whose free-flow arrival
    falls on a red light (so the check is not vacuous): they had to wait for their green.
    """
    net, cfg = light_scenario(tmp_path / "light", seed=3)
    phases, link_of = light_program(net)

    with SumoEnv(SumoEnvConfig(sumocfg=cfg, disable_right_of_way=False)) as env:
        result = run_baseline(env, seed=3, arrival_rate=0.2)

    assert result.n_vehicles == 20
    red_arrivals = 0
    for row in result.vehicle_log:
        assert row.entry_time is not None, row
        link = link_of[row.lane]
        # The car crossed the stop line during the step that ended at entry_time; phase
        # boundaries are whole seconds, so the middle of that step is never on one.
        entered_on = signal_at(phases, link, row.entry_time - STEP_LENGTH / 2)
        assert entered_on in {"G", "g", "y"}, (row, entered_on)
        red_arrivals += signal_at(phases, link, row.arrival_time) == "r"
    assert red_arrivals >= 1
