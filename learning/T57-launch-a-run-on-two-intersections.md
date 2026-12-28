# T57 - Launch a run on two intersections (#96)

## 1. Description

`run_two_intersections` in `src/aim/runner.py` runs one method (`"fcfs"`, `"ga"` or `"hybrid"`) on the two adjacent intersections of stage 3, in one SUMO simulation. It builds the network and the cars, opens one `SumoEnv` for intersection A and one for B, and lets both controllers run in turn with `run_controllers`. It then saves one log folder per intersection, `<run_id>-A` and `<run_id>-B`, and returns the two results. The project needs one shared run so that both intersections see the same cars and the same simulation, and so that their KPIs can be computed together later. `scripts/run_sumo.py` gets `--two-intersections`, `--connecting-length` and `--hold-when-full` to start it from the command line.

## 2. Call flow

`run_two_intersections`, the main function:

```mermaid
sequenceDiagram
    participant Caller
    participant Run as run_two_intersections
    participant Net as build_two_intersection_network
    participant Env as SumoEnv (A_ and B_)
    participant Ctrl as run_controllers
    participant Logs as save_run_logs
    Caller->>Run: method, seed, arrival_rate, crossing_time, switch_time, n_cars, connecting_length, hold_when_full
    alt method not in fcfs, ga, hybrid
        Run-->>Caller: ValueError naming method
    end
    Run->>Net: scenario folder, connecting_length
    Net-->>Run: crossing.net.xml
    Note over Run: the cars (generate_trips, write_trips) and the .sumocfg are written too
    Run->>Env: config, prefix A_, then prefix B_ in the same simulation
    Env-->>Run: env_a, env_b
    Run->>Ctrl: (env_a, config A), (env_b, config B)
    loop until both controllers are finished
        Ctrl->>Env: one step each, in turn
    end
    Ctrl-->>Run: result A, result B
    loop for A and B
        Run->>Logs: result, sumo_output
        Logs-->>Run: 4 log files in the run folder
    end
    Run-->>Caller: [result A, result B]
```

`"traffic_lights"` is refused for now: it comes with T58.

## 3. Simulation

The run uses `method="fcfs"`, `seed=0`, `arrival_rate=0.2`, `crossing_time=2.2`, `switch_time=1.8` and `n_cars=20`, in a temporary folder. It is done twice: on a 400 m connecting road, and on a 100 m one with `hold_when_full=True`.

### Script

File: `learning/scratch/issue-96.py` (not committed, the folder is git-ignored). It needs SUMO. Run it from the repository root:

```
python learning/scratch/issue-96.py
```

```python
"""Walkthrough script for #96: one run on two intersections (needs SUMO)."""

import os
import tempfile
from pathlib import Path

from aim.runner import LOGS_DIR, run_two_intersections

ARGS = {
    "method": "fcfs",
    "seed": 0,
    "arrival_rate": 0.2,
    "crossing_time": 2.2,
    "switch_time": 1.8,
    "n_cars": 20,
}


def print_result(result) -> None:
    """Print the main values of one intersection's result."""
    print(
        f"run_id {result.run_id}: cars {result.n_vehicles}, steps {result.steps_run}, "
        f"collisions {result.collisions}, teleports {result.teleports}"
    )


def run_in_temporary_folder(**kwargs) -> tuple[list, list[str], set, set]:
    """Run once in a temporary folder and return the results, log files and car ids."""
    start = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            results = run_two_intersections(**kwargs)
            log_files = sorted(p.as_posix() for p in Path(LOGS_DIR).rglob("*") if p.is_file())
        finally:
            os.chdir(start)
    ids_a = {row.id for row in results[0].vehicle_log}
    ids_b = {row.id for row in results[1].vehicle_log}
    return results, log_files, ids_a, ids_b


results, log_files, ids_a, ids_b = run_in_temporary_folder(
    **ARGS, connecting_length=400.0, hold_when_full=False
)
print("=== Two intersections: fcfs, seed 0, 400 m ===")
for result in results:
    print_result(result)
print("log files:")
for path in log_files:
    print(f"  {path}")
print(f"car ids in both logs: {len(ids_a & ids_b)}")

hold_results, _, _, _ = run_in_temporary_folder(
    **ARGS, connecting_length=100.0, hold_when_full=True
)
print()
print("=== Same run on 100 m, holding cars when the road is full ===")
print(f"run_id: {hold_results[0].run_id.removesuffix('-A')}")
```

### Output

```
=== Two intersections: fcfs, seed 0, 400 m ===
run_id two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A: cars 12, steps 800, collisions 0, teleports 0
run_id two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-B: cars 13, steps 800, collisions 0, teleports 0
log files:
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A/decisions.csv
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A/queues.csv
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A/run.json
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A/vehicles.csv
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-B/decisions.csv
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-B/queues.csv
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-B/run.json
  sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-B/vehicles.csv
car ids in both logs: 5

=== Same run on 100 m, holding cars when the road is full ===
run_id: two_intersections-c100-hold-fcfs-r0.2-n20-ct2.2-st1.8-s0
```

### Step by step

| Step | What the code does | Value |
|---|---|---|
| 1 | Check the method | `"fcfs"` is accepted |
| 2 | Build the network and the cars | 400 m road, 20 cars |
| 3 | Run both controllers in one simulation | 800 steps |
| 4 | Results | A: 12 cars, B: 13 cars, 0 collisions, 0 teleports |
| 5 | Save the logs | 8 files, 4 in each folder |

- **Cars:** 12 + 13 − 5 = 20. The 5 cars in both logs cross both intersections, so they are counted once in each.
- **Same run on the command line:** `python scripts/run_sumo.py --method fcfs --two-intersections --n-cars 20` runs the same method, seed and rate (the defaults are `0` and `0.2`). Its times come from `results/calibration_two_way.json`, which gives 2.2 s and 1.8 s in `specs/run.md`.
- **Settings in the logs:** each `run.json` also holds `connecting_length` and `hold_when_full`, so an analysis does not have to read them from the folder name.
- **Collisions and teleports** are those of the whole simulation, so do not add the two intersections' numbers.

### Why it works (for the oral)

- **One function apart from `run_one`:** a run on two intersections returns two results, one per intersection, so it cannot reuse `run_one`, which returns one.
- **Same settings for both controllers, except `run_id`:** the loop builds both `ControllerConfig` objects with the same method, seed, rate and times. Only the `-A` or `-B` suffix of `run_id` differs.
- **Same seed, same cars:** the cars come from `n_cars`, `seed` and `arrival_rate` only, so every method gets the same cars. The runs are paired, and differences come from the method.
