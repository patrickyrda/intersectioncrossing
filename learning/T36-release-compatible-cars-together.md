# T36 - Release compatible cars together (#71)

## 1. Description

This ticket replaced step 7 of `run_controller` in `src/aim/controller.py`, the rule that decides which cars of the plan may go now. Until then only one lane was released at a time, which wastes time on two-way roads, where many movements of different lanes can cross together. Now the controller goes through the plan once, in order, and releases every car that is on time and blocked by nobody, using `vehicles_conflict`. A car that is not released stays in `plan_order` and is checked again at the next step.

The loop (exact copy of the file):

```python
        # 7. Release every car that conflicts with nobody ahead of it
        waiting_ahead: list[Vehicle] = []
        for v in plan_order:
            on_time = t + _TIME_TOL >= v.arrival_time - cfg.release_lead_time
            held_ahead = any(vehicles_conflict(w, v) for w in waiting_ahead)
            committed = any(c.lane != v.lane and vehicles_conflict(c, v) for c in committed_order)
            just_left = any(
                p.vehicle.lane != v.lane
                and vehicles_conflict(p.vehicle, v)
                and t + _TIME_TOL < left + cfg.switch_clearance_s
                for p, left in crossed
            )
            if on_time and not (held_ahead or committed or just_left):
                env.release_vehicle(v.id)
                committed_order.append(v)  # the next cars of the plan are checked against it
            else:
                waiting_ahead.append(v)
        plan_order = waiting_ahead
```

For a car `v` of the plan:

| Condition | Meaning | Tiny example |
|---|---|---|
| `on_time` | `v` is at most `release_lead_time` before its ready time (`v.arrival_time`, `v` is a ready copy). | Ready 25.0, lead 3.0: true from `t = 22.0`. |
| `held_ahead` | a car before `v` in the plan, still held, conflicts with `v`. | `U1` straight is held: `L2` straight, behind it in the plan, must stay held. |
| `committed` | a committed car of another lane (released, too close to be held, or found in J without a release; not yet seen out of J) conflicts with `v`. | `L1` straight is released: `U1` straight stays held. |
| `just_left` | a conflicting car of another lane was seen out of J less than `switch_clearance_s` ago. | Clearance 1.0, `L1` seen out at 25.0: `U1` waits until 26.0. |

`v` goes only if `on_time` is true and the three others are false. With the default `switch_clearance_s = 0.0`, `just_left` is always false. Cars of the same lane are left out of `committed` and `just_left`, so they can follow each other; in `held_ahead` two cars of one lane always conflict, which keeps the lane order.

## 2. Call flow

Step 7 for one car `v` of `plan_order`. The code computes the four values first, then tests them together.

```mermaid
flowchart TD
    A["next car v of plan_order"] --> B{"on_time?"}
    B -- no --> W["waiting_ahead.append(v)"]
    B -- yes --> C{"held_ahead?<br/>vehicles_conflict(w, v), w in waiting_ahead"}
    C -- yes --> W
    C -- no --> D{"committed?<br/>c in committed_order, other lane, conflicts"}
    D -- yes --> W
    D -- no --> E{"just_left?<br/>(p, left) in crossed, other lane, conflicts,<br/>clearance not over"}
    E -- yes --> W
    E -- no --> R["env.release_vehicle(v.id)<br/>committed_order.append(v)"]
    R --> N["next car; after the last one: plan_order = waiting_ahead"]
    W --> N
```

## 3. Simulation

A real SUMO run (SUMO must be installed) of the real `run_controller`, on a two-way network with method `"fcfs"`.

**Input:** the three cars of the worked example (Stage 2) of `specs/controller.md`, with `crossing_time = 2.0`:

| Car | Movement | Departure (`arrival_time`) |
|---|---|---|
| L1 | straight | 10.0 |
| U1 | straight | 10.5 |
| R1 | right | 11.0 |

`L1` and `U1` conflict; `R1` is compatible with both.

**The times differ from the spec's example** (releases at 7.0, 8.0 and 11.4 there): the spec's come from a fake environment, these from SUMO. In SUMO, `arrival_time` in the route file is when the car departs at the start of its road, so it reaches the junction later.

**How the values are recorded:** a subclass of `SumoEnv` overrides `release_vehicle` (time, car, conditions) and `step` (who is inside J). The script also wraps `solve_snapshot` to keep the plan with its ready times. The controller does not expose its four variables, so the script **rebuilds** them with the real `vehicles_conflict` and asserts that the rebuild agrees with each release (`just_left` is not rebuilt: with a clearance of 0.0 it is always false).

### Script

File: `learning/scratch/issue-71.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-71.py
```

```python
"""Walkthrough script for #71: release compatible cars together (needs SUMO)."""

import itertools
import tempfile
from pathlib import Path

import aim.controller as controller
from aim.compatibility import vehicles_conflict
from aim.controller import ControllerConfig, run_controller
from aim.generator import generate_batch
from aim.model import Vehicle
from aim.sumo_env import SumoEnv, SumoEnvConfig
from aim.sumo_network import NetworkConfig, build_network, write_routes, write_sumocfg

PLANS = []  # every plan_order returned by solve_snapshot (ready copies)
real_solve_snapshot = controller.solve_snapshot


def recording_solve_snapshot(*args, **kwargs):
    """Call the real ``solve_snapshot`` and keep its plan."""
    result = real_solve_snapshot(*args, **kwargs)
    PLANS.append(result[2])
    return result


controller.solve_snapshot = recording_solve_snapshot


class RecordingEnv(SumoEnv):
    """``SumoEnv`` that records the releases and who is inside J."""

    def __init__(self, config):
        super().__init__(config)
        self.releases = []  # (time, id, checks of the plan cars up to this one)
        self.inside = []  # (time, ids in J) after every step

    def step(self):
        info = super().step()
        self.inside.append((info.time, sorted(self.junction_vehicles())))
        return info

    def release_vehicle(self, veh_id):
        self.releases.append((self.sim_time, veh_id, self.checks(veh_id)))
        super().release_vehicle(veh_id)

    def checks(self, veh_id):
        """Rebuild the conditions of step 7 for the plan cars up to ``veh_id``."""
        t = self.sim_time
        released = [vid for _, vid, _ in self.releases]
        present = {v.id for v in self.waiting_vehicles()} | set(self.junction_vehicles())
        plan = PLANS[-1]
        by_id = {r.id: Vehicle(r.id, r.lane, r.movement, 0.0, 2.0) for r in self.vehicle_records()}
        committed = [by_id[vid] for vid in released if vid in present]
        waiting_ahead, rows = [], {}
        for v in plan:
            if v.id in released:
                continue
            rows[v.id] = {
                "ready": v.arrival_time,
                "on_time": t + controller._TIME_TOL
                >= v.arrival_time - controller.RELEASE_LEAD_TIME,
                "held_ahead": [(w.id, vehicles_conflict(w, v)) for w in waiting_ahead],
                "committed": [
                    (c.id, vehicles_conflict(c, v)) for c in committed if c.lane != v.lane
                ],
            }
            row = rows[v.id]
            blocked = any(c for _, c in row["held_ahead"] + row["committed"])
            goes = row["on_time"] and not blocked
            assert goes == (v.id == veh_id)  # the rebuild agrees with the controller
            if goes:
                return rows
            waiting_ahead.append(v)
        raise AssertionError(f"{veh_id} is not in the plan")


def run(folder, vehicles, method):
    """Run the real controller on ``vehicles`` on the two-way network."""
    PLANS.clear()
    net_path = build_network(folder, NetworkConfig(two_way=True))
    rou_path = write_routes(vehicles, folder / "crossing.rou.xml", two_way=True)
    cfg_path = write_sumocfg(net_path, rou_path, folder / "crossing.sumocfg")
    sumo = SumoEnvConfig(sumocfg=cfg_path, two_way=True, extra_args=("--no-warnings",))
    with RecordingEnv(sumo) as env:
        result = run_controller(env, ControllerConfig(method=method))
    assert result.collisions == 0 and result.teleports == 0
    assert result.n_vehicles == len(vehicles)
    return env, result


def pairs(compared):
    """Format the result of ``vehicles_conflict`` against each compared car."""
    if not compared:
        return "False (no car to compare)"
    detail = ", ".join(f"{other}: {conflict}" for other, conflict in compared)
    return f"{any(c for _, c in compared)} ({detail})"


def show_checks(car, row):
    """Print the four conditions of one car."""
    print(f"  {car}, ready time {row['ready']:.1f}")
    print(f"    on_time    = {row['on_time']}")
    print(f"    held_ahead = {pairs(row['held_ahead'])}")
    print(f"    committed  = {pairs(row['committed'])}")
    print("    just_left  = False (switch_clearance_s = 0.0)")


def intervals(env):
    """Group the steps with two cars in J into (first, last, id, id) rows."""
    times = {}
    for t, ids in env.inside:
        for pair in itertools.combinations(ids, 2):
            times.setdefault(pair, []).append(t)
    return [(ts[0], ts[-1], a, b) for (a, b), ts in times.items()]


with tempfile.TemporaryDirectory() as tmp:
    cars = [
        Vehicle("L1", "L", "straight", 10.0, 2.0),
        Vehicle("U1", "U", "straight", 10.5, 2.0),
        Vehicle("R1", "R", "right", 11.0, 2.0),
    ]
    by_id = {v.id: v for v in cars}
    env, result = run(Path(tmp), cars, "fcfs")

    print("=== a. Plan and releases ===")
    print(f"last decision code: {result.decision_log[-1].code}")
    for t, vid, _ in env.releases:
        print(f"t = {t:<6.1f}release {vid}")

    print()
    print("=== b. Times of each car (s) ===")
    print(f"{'car':<5}{'movement':<10}{'release':<9}{'entry':<7}exit")
    released_at = {vid: t for t, vid, _ in env.releases}
    for row in sorted(result.vehicle_log, key=lambda r: released_at[r.id]):
        print(
            f"{row.id:<5}{row.movement:<10}{released_at[row.id]:<9.1f}"
            f"{row.entry_time:<7.1f}{row.exit_time:.1f}"
        )

    print()
    print("=== c. Conditions at each release ===")
    for t, vid, rows in env.releases:
        print(f"t = {t:.1f}, release {vid}")
        show_checks(vid, rows[vid])
        if vid == "R1":
            print("  U1, checked just before R1 and still held:")
            show_checks("U1", rows["U1"])

    print()
    print("=== d. Two cars in J together ===")
    for first, last, a, b in intervals(env):
        conflict = vehicles_conflict(by_id[a], by_id[b])
        assert not conflict
        print(f"{a} and {b}: from {first:.1f} to {last:.1f}, vehicles_conflict = {conflict}")

print()
print("=== e. 20 two-way cars, generate_batch(20, seed=0, two_way=True) ===")
batch = generate_batch(20, seed=0, two_way=True)
lanes = {v.id: v.lane for v in batch}
by_id = {v.id: v for v in batch}
print(f"{'method':<8}{'total clearing time (s)':<25}steps with two lanes in J")
for method in ("fcfs", "hybrid"):
    with tempfile.TemporaryDirectory() as tmp:
        env, result = run(Path(tmp), batch, method)
    shared = 0
    for _, ids in env.inside:
        two = [(a, b) for a, b in itertools.combinations(ids, 2) if lanes[a] != lanes[b]]
        assert not any(vehicles_conflict(by_id[a], by_id[b]) for a, b in two)
        shared += bool(two)
    print(f"{method:<8}{max(r.exit_time for r in result.vehicle_log):<25.1f}{shared}")
```

### Output

```
=== a. Plan and releases ===
last decision code: LUR
t = 20.7  release L1
t = 22.1  release R1
t = 25.1  release U1

=== b. Times of each car (s) ===
car  movement  release  entry  exit
L1   straight  20.7     23.7   25.1
R1   right     22.1     25.1   27.2
U1   straight  25.1     25.6   28.3

=== c. Conditions at each release ===
t = 20.7, release L1
  L1, ready time 23.6
    on_time    = True
    held_ahead = False (no car to compare)
    committed  = False (no car to compare)
    just_left  = False (switch_clearance_s = 0.0)
t = 22.1, release R1
  R1, ready time 25.0
    on_time    = True
    held_ahead = False (U1: False)
    committed  = False (L1: False)
    just_left  = False (switch_clearance_s = 0.0)
  U1, checked just before R1 and still held:
  U1, ready time 24.1
    on_time    = True
    held_ahead = False (no car to compare)
    committed  = True (L1: True)
    just_left  = False (switch_clearance_s = 0.0)
t = 25.1, release U1
  U1, ready time 24.1
    on_time    = True
    held_ahead = False (no car to compare)
    committed  = False (R1: False)
    just_left  = False (switch_clearance_s = 0.0)

=== d. Two cars in J together ===
R1 and U1: from 25.6 to 27.1, vehicles_conflict = False

=== e. 20 two-way cars, generate_batch(20, seed=0, two_way=True) ===
method  total clearing time (s)  steps with two lanes in J
fcfs    76.3                     72
hybrid  55.3                     100
```

### Reading the output

- **Plan `LUR`, releases `L1`, `R1`, `U1`:** `R1` is after `U1` in the plan but goes first. At 22.1, `U1` is held only by `committed` (`L1`). `R1` conflicts neither with `U1` (held ahead) nor with `L1` (committed).
- **`U1` goes at 25.1**, the step where `L1` is seen out of J. `R1` is still committed, but it is compatible with `U1`.
- **In J together:** `R1` and `U1`, from 25.6 to 27.1.
- **20 cars:** `"hybrid"` clears the batch at 55.3 s against 76.3 s for `"fcfs"`, and has more steps with two lanes in J (100 against 72). Both use the same step 7; only the plan differs. This is one batch, not a benchmark.

### Why it works (for the oral)

- **A car may pass a car that is ahead of it in the plan** when the two are compatible: the held car is not delayed by it.
- **It must still be checked against every car held ahead:** otherwise a stream of cars could keep the junction busy and make a held car wait forever, and the lane order would break.
- **The plan uses model times, but the release looks at who is really in the way:** ready times only serve the plan (and `on_time`); safety comes from step 7, where a released car keeps blocking until it is really seen out of J.
