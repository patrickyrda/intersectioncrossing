# T37 - Two-way runs from run_one and the command line (#72)

## 1. Description

`run_one` in `src/aim/runner.py` launches one SUMO run for one method (`fcfs`, `ga`, `hybrid`, or the traffic-light baseline) and saves its logs. This ticket adds a `two_way` flag to it (default `False`, so one-way runs keep working), and passes it to the network, the cars, the routes and the SUMO environment, so these always agree. The command line `scripts/run_sumo.py` gets a `--two-way` option that reads `results/calibration_two_way.json`, and the `run_id` now holds every input except `gui`, so two runs with different inputs never overwrite each other. The project needs this because Stage 2 compares the methods on two-way roads, and those runs must be told apart from the one-way ones.

## 2. Call flow

The main function is `main` in `scripts/run_sumo.py`. The diagram shows the calls in time order. Solid arrows are calls, dashed arrows are returns. Calls that receive `two_way` show it in their arguments.

```mermaid
sequenceDiagram
    participant M as main
    participant LC as load_calibration
    participant R as run_one
    participant ID as make_run_id
    participant BN as build_network
    participant GB as generate_batch
    participant WR as write_routes
    participant WS as write_sumocfg
    participant E as SumoEnv
    participant RC as run_controller
    participant RB as run_baseline
    participant SL as save_run_logs
    alt placeholder values
        M->>M: crossing_time = DEFAULT_CROSSING_TIME, switch_time = SWITCH_TIME
    else calibration file
        M->>LC: load_calibration(path), path = CALIBRATION_TWO_WAY_PATH if two_way else CALIBRATION_PATH
        alt file not found
            LC-->>M: FileNotFoundError, then SystemExit
        else file found
            LC-->>M: values
        end
    end
    M->>R: run_one(method, seed, arrival_rate, crossing_time, switch_time, n_cars, gui, two_way=two_way)
    R->>ID: make_run_id(method, seed, arrival_rate, crossing_time, switch_time, n_cars, two_way)
    ID-->>R: run_id
    R->>BN: build_network(scenario_dir, NetworkConfig(junction_type, two_way=two_way))
    BN-->>R: net_path
    R->>GB: generate_batch(n_cars, seed, arrival_rate, two_way=two_way)
    GB-->>R: vehicles
    R->>WR: write_routes(vehicles, path, two_way=two_way)
    WR-->>R: rou_path
    R->>WS: write_sumocfg(net_path, rou_path, path)
    WS-->>R: cfg_path
    R->>E: SumoEnv(SumoEnvConfig(..., two_way=two_way)), entered by the with block
    alt method is traffic_lights
        R->>RB: run_baseline(env, seed, arrival_rate, run_id)
        RB-->>R: RunResult
    else fcfs, ga or hybrid
        R->>RC: run_controller(env, ControllerConfig(method, switch_time, seed, arrival_rate, run_id))
        RC-->>R: RunResult
    end
    R->>SL: save_run_logs(result, LOGS_DIR)
    SL-->>R: paths
    R-->>M: RunResult
    M-->>M: print the summary, return 0
```

For the oral, three points:
- `two_way` is set in one place only. `run_one` passes it on, so the network, the cars, the routes and `SumoEnv` cannot disagree. The controller and the baseline never see it.
- The `run_id` contains every input except `gui`. `gui` only opens the window; any other input changes the run, so it needs its own folder.
- The four methods get the same cars. `run_one` gives `generate_batch` only `n_cars`, `seed`, `arrival_rate` and `two_way`, and these fix the cars, so the comparison is paired.

## 3. Simulation

The script runs `run_one` with real SUMO, on 20 cars, seed 0, arrival rate 0.2, and the placeholder values `crossing_time=2.0` and `switch_time=1.0`, the same values as `DEFAULT_CROSSING_TIME` and `SWITCH_TIME`. These are placeholder values and one single batch, so the numbers below are an illustration, not a benchmark.

The script first builds the three rows of the `run_id` table of `specs/run.md` with `make_run_id`, and asserts that each one appears in that spec text (part a). Then it runs the four methods twice, with `two_way=True` (part b and c) and `two_way=False` (part d). It works in a temporary folder, so `sumo/` and `sumo_output/` are never written into the repository, and SUMO's own output is sent to a file in that folder, so nothing is printed from SUMO. The temporary path is never printed.

The clearing time is the last `exit_time` of `vehicle_log`. The average waiting time is not in the table: the project has no function that computes it from the logs (`average_waiting_time` in `src/aim/fitness.py` works on `Passage` objects).

Part c asserts that the four methods have the same cars: the same `(id, lane, movement)` for every car. `results/calibration_two_way.json` does not exist yet, so for now the command line needs `--placeholder-values` with `--two-way`:

```
python scripts/run_sumo.py --method ga --two-way --placeholder-values
```

Script, file `learning/scratch/issue-72.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-72.py
```

```python
"""Walkthrough script for #72: two-way runs from run_one and the command line (needs SUMO)."""

import contextlib
import os
import tempfile
from pathlib import Path

from aim.runner import make_run_id, run_one

SPEC = Path(__file__).resolve().parents[2] / "specs" / "run.md"
METHODS = ("fcfs", "ga", "hybrid", "traffic_lights")


@contextlib.contextmanager
def quiet(log_path):
    """Send the file descriptors 1 and 2 (SUMO output) to ``log_path`` inside the block."""
    saved = os.dup(1), os.dup(2)
    with open(log_path, "w", encoding="utf-8") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def run_methods(two_way):
    """Run the four methods on the same 20 cars (seed 0, rate 0.2, placeholder values)."""
    results = {}
    for method in METHODS:
        results[method] = run_one(
            method,
            seed=0,
            arrival_rate=0.2,
            crossing_time=2.0,
            switch_time=1.0,
            n_cars=20,
            two_way=two_way,
        )
    return results


def clearing_time(result):
    """Return the last exit time of the run (every car must have one)."""
    exits = [row.exit_time for row in result.vehicle_log]
    assert len(exits) == 20 and None not in exits
    return max(exits)


def cars(result):
    """Return the cars of a run as sorted (id, lane, movement) tuples."""
    return sorted((row.id, row.lane, row.movement) for row in result.vehicle_log)


def table(results):
    """Return the lines of the results table, one row per method."""
    lines = [f"{'method':<16}{'clearing time (s)':>19}{'collisions':>12}{'teleports':>11}"]
    for method in METHODS:
        result = results[method]
        lines.append(
            f"{method:<16}{clearing_time(result):>19.2f}"
            f"{result.collisions:>12}{result.teleports:>11}"
        )
    return lines


def main():
    """Print the run_id checks, the two tables and the same-cars check."""
    spec_text = SPEC.read_text(encoding="utf-8")
    rows = [
        ("one-way, 1.75 / 0.65", make_run_id("ga", 3, 0.2, 1.75, 0.65, 60, False)),
        ("two-way, same inputs", make_run_id("ga", 3, 0.2, 1.75, 0.65, 60, True)),
        ("placeholder values", make_run_id("ga", 3, 0.2, 2.0, 1.0, 60, False)),
    ]
    print("a. run_id table (specs/run.md)")
    for case, run_id in rows:
        assert f"`{run_id}`" in spec_text, run_id  # the spec's table has this exact text
        print(f"  {case:<22} {run_id}")

    start = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        os.chdir(folder)  # run_one writes sumo/ and sumo_output/ here, not in the repository
        try:
            with quiet(folder / "sumo_stdout.txt"):
                two_way = run_methods(True)
                one_way = run_methods(False)
        finally:
            os.chdir(start)

    print()
    print("b. two-way roads, 20 cars, seed 0, rate 0.2")
    for line in table(two_way):
        print(f"  {line}")

    reference = cars(two_way["fcfs"])
    for method in METHODS:
        assert cars(two_way[method]) == reference
    print("c. same cars in all four methods: yes (20 cars, same id, lane and movement)")

    print()
    print("d. one-way roads, 20 cars, seed 0, rate 0.2")
    for line in table(one_way):
        print(f"  {line}")


if __name__ == "__main__":
    main()
```

Output (the same on every run):

```
a. run_id table (specs/run.md)
  one-way, 1.75 / 0.65   ga-r0.2-n60-ct1.75-st0.65-s3
  two-way, same inputs   two_way-ga-r0.2-n60-ct1.75-st0.65-s3
  placeholder values     ga-r0.2-n60-ct2-st1-s3

b. two-way roads, 20 cars, seed 0, rate 0.2
  method            clearing time (s)  collisions  teleports
  fcfs                          76.30           0          0
  ga                            55.30           0          0
  hybrid                        55.30           0          0
  traffic_lights                94.00           0          0
c. same cars in all four methods: yes (20 cars, same id, lane and movement)

d. one-way roads, 20 cars, seed 0, rate 0.2
  method            clearing time (s)  collisions  teleports
  fcfs                          82.90           0          0
  ga                            78.70           0          0
  hybrid                        78.70           0          0
  traffic_lights               100.60           0          0
```

What to notice:
- Part a: the first and third rows are one-way runs, with no prefix; the second one, on two-way roads, starts with `two_way-`.
- Part b: on two-way roads, `ga` and `hybrid` both clear at 55.30 s here, `fcfs` at 76.30 s and the traffic lights at 94.00 s.
- Part d: the same four methods on one-way roads. They use the one-way `run_id`s, so they never overwrite the two-way folders. All four methods have zero collisions and zero teleports in both tables.
