# T58 - Traffic lights for two intersections (#97)

## 1. Description

`run_baselines` in `src/aim/trafficlight_baseline.py` steps a list of SUMO environments in one simulation, each one under its own fixed-time traffic light, and returns one `RunResult` per environment. `run_baseline` for one intersection is now `run_baselines([env], ...)[0]`, with the same result as before. `build_two_intersection_network` gets a `light_offset` parameter (default `LIGHT_OFFSET = 2.0` s) that makes B turn green 2 s after A, and `run_two_intersections` accepts `"traffic_lights"`. The project needs this because the fixed-time light is the reference for the two-intersection methods: it must run on the same cars and in the same simulation.

## 2. Call flow

`run_baselines`, the main function, with two environments (A and B):

```mermaid
sequenceDiagram
    participant Caller as run_two_intersections
    participant Base as run_baselines
    participant A as SumoEnv A
    participant B as SumoEnv B
    Caller->>Base: envs [A, B], run_ids, seed, arrival_rate
    alt max_steps is not an int >= 1
        Base-->>Caller: ValueError naming max_steps
    end
    loop while A is not done and steps_run < max_steps
        Base->>A: step()
        A-->>Base: step info
        Base->>B: step()
        B-->>Base: step info
    end
    Base->>A: vehicle_records(), queue_records(), collisions, teleports
    A-->>Base: records and counts
    Base->>B: vehicle_records(), queue_records(), collisions, teleports
    B-->>Base: records and counts
    Base-->>Caller: [RunResult A, RunResult B]
```

The offset itself is not set here: `build_two_intersection_network` writes it into `B_J` when the network is built. `run_baselines` only steps the environments and builds the results.

## 3. Simulation

The run uses `"traffic_lights"`, `seed=0`, `arrival_rate=0.2`, `crossing_time=2.2`, `switch_time=1.8` and `n_cars=20`, in a temporary folder. It is done twice: once with `"traffic_lights"`, then once with `"fcfs"` on the same cars.

### Script

File: `learning/scratch/issue-97.py` (not committed, the folder is git-ignored). It needs SUMO. Run it from the repository root:

```
python learning/scratch/issue-97.py
```

```python
"""Walkthrough script for #97: traffic lights on two intersections (needs SUMO)."""

import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from aim.runner import run_two_intersections

ARGS = {
    "seed": 0,
    "arrival_rate": 0.2,
    "crossing_time": 2.2,
    "switch_time": 1.8,
    "n_cars": 20,
}


def describe_lights(net_path: Path) -> list[str]:
    """Return one line per <tlLogic> (its offset), then one line per phase."""
    root = ET.parse(net_path).getroot()
    lines = []
    for logic in root.iter("tlLogic"):
        lines.append(f"{logic.get('id')}: offset {logic.get('offset')}")
        for phase in logic.iter("phase"):
            lines.append(f"  duration {phase.get('duration')} s, state {phase.get('state')}")
    return lines


def run_in_temporary_folder(method: str) -> tuple[list, list[str]]:
    """Run once in a temporary folder; return the results and the lights of the network."""
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            results = run_two_intersections(method, **ARGS)
            lights = describe_lights(next(Path(tmp).rglob("crossing.net.xml")))
        finally:
            os.chdir(start)
    return results, lights


def movements(result) -> list[tuple[str, str, str]]:
    """Return the sorted (car id, lane, movement) of every car in a result's log."""
    return sorted((row.id, row.lane, row.movement) for row in result.vehicle_log)


light_results, lights = run_in_temporary_folder("traffic_lights")
print("=== Traffic lights, seed 0, 20 cars ===")
for name, result in zip("AB", light_results, strict=True):
    print(
        f"{name}: cars {result.n_vehicles}, steps {result.steps_run}, "
        f"collisions {result.collisions}, teleports {result.teleports}"
    )
print()
print("=== Lights in crossing.net.xml ===")
for line in lights:
    print(line)

fcfs_results, _ = run_in_temporary_folder("fcfs")
print()
print("=== Same cars under fcfs ===")
for name, light, fcfs in zip("AB", light_results, fcfs_results, strict=True):
    same = movements(light) == movements(fcfs)
    print(f"{name}: same car ids, lanes and movements: {same}")
```

### Output

```
=== Traffic lights, seed 0, 20 cars ===
A: cars 12, steps 952, collisions 0, teleports 0
B: cars 13, steps 952, collisions 0, teleports 0

=== Lights in crossing.net.xml ===
A_J: offset 0
  duration 42 s, state GGgrrrGGgrrr
  duration 3 s, state yyyrrryyyrrr
  duration 42 s, state rrrGGgrrrGGg
  duration 3 s, state rrryyyrrryyy
B_J: offset 2
  duration 42 s, state GGgrrrGGgrrr
  duration 3 s, state yyyrrryyyrrr
  duration 42 s, state rrrGGgrrrGGg
  duration 3 s, state rrryyyrrryyy

=== Same cars under fcfs ===
A: same car ids, lanes and movements: True
B: same car ids, lanes and movements: True
```

### Step by step

| Step | What the code does | Value |
|---|---|---|
| 1 | Build the network with a light at A and at B | `A_J` offset 0, `B_J` offset 2 |
| 2 | Build the 20 cars | `n_cars=20` |
| 3 | Step both environments in one simulation, A first, in each loop turn | 952 steps |
| 4 | Results | A: 12 cars, B: 13 cars, 0 collisions, 0 teleports |
| 5 | Run `"fcfs"` on the same cars and compare | A and B: same car ids, lanes and movements |

- **Phases:** each light has four phases, 42 s green, 3 s yellow, 42 s green, 3 s yellow, so 90 s in all. B has the same phases as A, shifted by its offset of 2 s.
- **Cars:** 12 + 13 = 25 is more than 20, because a car that crosses both intersections is counted in both results.
- **Final output:** a list of two `RunResult` objects, A then B. `run_two_intersections` saves each one in `sumo_output/<run_id>-A` and `sumo_output/<run_id>-B`.

### Why it works (for the oral)

- **A simple loop is enough:** a light decides nothing, so the loop only calls `step()` on A, then on B. The `yield` that `run_controllers` needs is not useful here.
- **Lights keep SUMO's driving rules:** `run_two_intersections` sets `disable_right_of_way=not is_lights`. With lights, SUMO's rules make the cars stop at red and make a car turning left give way to the oncoming cars. Our methods switch these rules off because they decide the order themselves.
- **The 2 s delay is neutral:** `specs/baseline_lights.md` shows that 0 s and 2 s give almost the same time lost per car, so the reference is neither weaker nor stronger.
