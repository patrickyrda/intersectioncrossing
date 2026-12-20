"""Adversarial tests for aim.sumo_env (specs/sumo_env.md#constants-and-errors,
#data-structures, #helper-functions).

Written by the verifier for issue #31. Every expectation below comes from the spec.
None of these tests needs SUMO or traci.
"""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

import aim.sumo_env as sumo_env
from aim.sumo_env import (
    ARRIVAL_STEP,
    SumoEnvConfig,
    build_sumo_command,
    estimate_arrival_time,
    find_sumo,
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
