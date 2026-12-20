# T22: Run one SUMO run for any method (#43)

## 1. Description

`run_one` (`src/aim/runner.py`) runs one stage-1 SUMO simulation for `fcfs`, `ga`, `hybrid` or `traffic_lights`: it builds the scenario in `sumo/runs/<run_id>/`, runs the method, saves the logs to `sumo_output/<run_id>/` and returns a `RunResult`. `scripts/run_sumo.py` is its command line and is the only one of the two that reads `results/calibration.json`. The project needs one single launcher so that all methods get the same cars for the same `(n_cars, seed, arrival_rate)` and can be compared fairly. The method changes only the junction type, whether SUMO's right-of-way is disabled, and which function drives the run.

## 2. Call flow

```mermaid
sequenceDiagram
    participant M as main (run_sumo.py)
    participant R as run_one
    participant E as SumoEnv
    participant C as run_controller
    participant B as run_baseline
    participant S as save_run_logs

    Note over M: parse --method, --seed, --arrival-rate, --n-cars, --gui
    alt --placeholder-values
        Note over M: DEFAULT_CROSSING_TIME, SWITCH_TIME
    else calibration file found
        Note over M: load_calibration() gives crossing_time, switch_time
    else calibration file missing
        Note over M: SystemExit with the load_calibration message
    end
    M->>R: method, seed, arrival_rate, crossing_time, switch_time, n_cars, gui
    alt method not in RUN_METHODS
        R-->>M: ValueError (nothing built or started)
    else valid method
        R->>R: run_id = method-r{arrival_rate}-s{seed}
        R->>R: build_network(sumo/runs/run_id, junction_type)
        R->>R: write_routes(generate_batch(n_cars, seed, arrival_rate))
        R->>R: write_sumocfg(net, rou)
        R->>E: SumoEnvConfig(sumocfg, gui, crossing_time, disable_right_of_way, seed)
        E-->>R: env (SUMO started by "with")
        alt fcfs, ga or hybrid
            R->>C: env, ControllerConfig(method, switch_time, seed, arrival_rate, run_id)
            loop each simulation step
                C->>E: step, read cars, control them
                E-->>C: observations
            end
            C-->>R: RunResult
        else traffic_lights
            R->>B: env, seed, arrival_rate, run_id
            loop each simulation step
                B->>E: step, read cars
                E-->>B: observations
            end
            B-->>R: RunResult
        end
        R->>E: leave "with" (close SUMO)
        R->>S: result, "sumo_output"
        S-->>R: paths of the 4 log files
        R-->>M: RunResult
        Note over M: print summary, return 0
    end
```

## 3. Simulation

**Input:** 4 cars, `seed=3`, `arrival_rate=0.2`, placeholder values (`crossing_time=2.0`, `switch_time=1.0`), run once with `ga` and once with `traffic_lights`. This is a real SUMO run. The script wraps the functions that `run_one` calls so that each one prints its inputs or outputs. All generated files go to `learning/scratch/issue-43-run/`.

### Intermediate values

| Step | `ga` | `traffic_lights` |
|---|---|---|
| `run_id` | `ga-r0.2-s3` | `traffic_lights-r0.2-s3` |
| `junction_type` | `priority` | `traffic_light` |
| Batch (id, depart time in s) | L1 0.68, U1 1.83, L2 4.29, U2 6.62 | same |
| `disable_right_of_way` | `True` | `False` |
| Function that runs | `run_controller` | `run_baseline` |
| `duration_s` / `steps_run` | 38.3 / 383 | 64.1 / 641 |
| `collisions` / `teleports` | 0 / 0 | 0 / 0 |
| `result.switch_time` | 1.0 | `None` |

**GA decisions** (from `decisions.csv`): the order is recomputed as each car appears.

| time (s) | cars | chosen order |
|---|---|---|
| 0.8 | 1 | `L` |
| 2.0 | 2 | `LU` |
| 4.4 | 3 | `LUL` |
| 6.8 | 4 | `LLUU` |

**Per car** (from `vehicles.csv`, rounded to 2 decimals):

| car | arrival at junction | GA planned | GA entry / exit | lights entry / exit |
|---|---|---|---|---|
| L1 | 14.43 | 14.43 | 14.5 / 15.6 | 45.9 / 48.6 |
| U1 | 15.63 | 21.03 | 20.1 / 22.8 | 15.7 / 16.8 |
| L2 | 18.03 | 18.03 | 18.1 / 19.2 | 48.1 / 50.0 |
| U2 | 20.43 | 23.03 | 22.7 / 24.3 | 20.5 / 21.6 |

**Final output:** the returned `RunResult`, the printed summary and four log files. The last car leaves the junction at 24.3 s with `ga` and at 50.0 s with the lights.

Points to know for the oral defense:

- The "arrival at junction" differs from the batch time. The batch time is when the car departs, and `SumoEnv` estimates when it would reach the junction in free flow (`estimate_arrival_time` in `src/aim/sumo_env.py`).
- U1's planned 21.03 is L2's planned 18.03 + 2.0 (crossing) + 1.0 (switch). U2's 23.03 is 21.03 + 2.0 (same lane, no switch). The real SUMO entry times differ a little from the plan.
- `run_one` does not pass `crossing_time` to `generate_batch`. The value used in the run is the one in `SumoEnvConfig`, which `SumoEnv` gives to every car it detects.
- For `traffic_lights`, the summary still prints `switch_time 1.0`, but the baseline does not receive it (`result.switch_time` is `None`).

### Script (`learning/scratch/issue-43.py`)

```python
"""Trace a real 4-car run_one call (issue #43). Needs SUMO and traci."""

import csv
import importlib.util
import os
from pathlib import Path

from aim import runner

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(__file__).resolve().parent / "issue-43-run"


def trace(name, show):
    """Wrap one function used by run_one so that it prints what goes in and out."""
    real = getattr(runner, name)

    def wrapper(*args, **kwargs):
        out = real(*args, **kwargs)
        show(args, kwargs, out)
        return out

    setattr(runner, name, wrapper)


def short(path):
    """Show a path with forward slashes."""
    return Path(path).as_posix()


trace("build_network", lambda a, k, o: print(f"build_network({short(a[0])}, {a[1]}) -> {short(o)}"))
trace(
    "generate_batch",
    lambda a, k, o: print(
        f"generate_batch{a} -> " + str([(v.id, v.lane, v.arrival_time, v.crossing_time) for v in o])
    ),
)
trace("write_routes", lambda a, k, o: print(f"write_routes -> {short(o)}"))
trace("write_sumocfg", lambda a, k, o: print(f"write_sumocfg -> {short(o)}"))
trace("SumoEnv", lambda a, k, o: print(f"SumoEnv({a[0]})"))
trace("run_controller", lambda a, k, o: print(f"run_controller(env, {a[1]})"))
trace("run_baseline", lambda a, k, o: print(f"run_baseline(env, {k})"))
trace(
    "save_run_logs",
    lambda a, k, o: print(
        f"save_run_logs(result, {a[1]!r}) -> {[short(p) for p in o.values()]}\n"
        f"  result: n_vehicles={a[0].n_vehicles} duration_s={a[0].duration_s} "
        f"steps_run={a[0].steps_run} collisions={a[0].collisions} "
        f"teleports={a[0].teleports} crossing_time={a[0].crossing_time} "
        f"switch_time={a[0].switch_time}"
    ),
)

spec = importlib.util.spec_from_file_location("run_sumo", ROOT / "scripts" / "run_sumo.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

# All generated files stay inside learning/scratch/.
WORK.mkdir(exist_ok=True)
os.chdir(WORK)

for method in ("ga", "traffic_lights"):
    print(f"\n===== {method} =====")
    argv = ["--method", method, "--seed", "3", "--n-cars", "4", "--placeholder-values"]
    print(f"main({argv})")
    code = script.main(argv)
    print(f"main returned {code}")
    log_dir = Path("sumo_output") / f"{method}-r0.2-s3"
    with (log_dir / "vehicles.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            print(
                "  vehicles.csv:",
                row["id"],
                "arrival",
                row["arrival_time"],
                "crossing",
                row["crossing_time"],
                "planned",
                row["planned_entry_time"] or "-",
                "entry",
                row["entry_time"],
                "exit",
                row["exit_time"],
            )
    with (log_dir / "decisions.csv").open(encoding="utf-8", newline="") as fh:
        for line in fh.read().splitlines():
            print("  decisions.csv:", line)

print("\n===== unknown method =====")
try:
    runner.run_one("random", seed=3, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0)
except ValueError as exc:
    print("ValueError:", exc)
```

### Command

```
python learning/scratch/issue-43.py
```

### Output

The `decision_time_s` values (last column of `decisions.csv`) change from run to run.

```text
===== ga =====
main(['--method', 'ga', '--seed', '3', '--n-cars', '4', '--placeholder-values'])
build_network(sumo/runs/ga-r0.2-s3, NetworkConfig(road_length=200.0, max_speed=13.89, junction_type='priority')) -> sumo/runs/ga-r0.2-s3/crossing.net.xml
generate_batch(4, 3, 0.2) -> [('L1', 'L', 0.68, 2.0), ('U1', 'U', 1.83, 2.0), ('L2', 'L', 4.29, 2.0), ('U2', 'U', 6.62, 2.0)]
write_routes -> sumo/runs/ga-r0.2-s3/crossing.rou.xml
write_sumocfg -> sumo/runs/ga-r0.2-s3/crossing.sumocfg
SumoEnv(SumoEnvConfig(sumocfg=WindowsPath('sumo/runs/ga-r0.2-s3/crossing.sumocfg'), gui=False, step_length=None, control_zone_length=None, crossing_time=2.0, stop_margin=1.0, disable_right_of_way=True, seed=3, extra_args=()))
run_controller(env, ControllerConfig(method='ga', objective='clearing_time', switch_time=1.0, seed=3, ga_config=None, hybrid_max_codes=10000, release_lead_time=3.0, switch_clearance_s=0.0, max_steps=100000, run_id='ga-r0.2-s3', arrival_rate=0.2))
save_run_logs(result, 'sumo_output') -> ['sumo_output/ga-r0.2-s3/vehicles.csv', 'sumo_output/ga-r0.2-s3/queues.csv', 'sumo_output/ga-r0.2-s3/decisions.csv', 'sumo_output/ga-r0.2-s3/run.json']
  result: n_vehicles=4 duration_s=38.3 steps_run=383 collisions=0 teleports=0 crossing_time=2.0 switch_time=1.0
run_id:        ga-r0.2-s3
method:        ga   seed: 3   arrival_rate: 0.2   cars: 4
values:        crossing_time 2.0, switch_time 1.0 (placeholders)
duration:      38.3 s simulated, 383 steps
collisions:    0   teleports: 0
scenario:      sumo/runs/ga-r0.2-s3/
logs:          sumo_output/ga-r0.2-s3/ (vehicles.csv, queues.csv, decisions.csv, run.json)
main returned 0
  vehicles.csv: L1 arrival 14.428509719222463 crossing 2.0 planned 14.428509719222463 entry 14.5 exit 15.6
  vehicles.csv: U1 arrival 15.628509719222462 crossing 2.0 planned 21.028509719222463 entry 20.1 exit 22.8
  vehicles.csv: L2 arrival 18.028509719222463 crossing 2.0 planned 18.028509719222463 entry 18.1 exit 19.2
  vehicles.csv: U2 arrival 20.42850971922246 crossing 2.0 planned 23.028509719222463 entry 22.7 exit 24.3
  decisions.csv: run_id,time,n_cars,solver,code,decision_time_s
  decisions.csv: ga-r0.2-s3,0.8,1,ga,L,8.209999941755086e-05
  decisions.csv: ga-r0.2-s3,2.0,2,ga,LU,0.050379899999825284
  decisions.csv: ga-r0.2-s3,4.4,3,ga,LUL,0.05475809999916237
  decisions.csv: ga-r0.2-s3,6.8,4,ga,LLUU,0.049119799994514324

===== traffic_lights =====
main(['--method', 'traffic_lights', '--seed', '3', '--n-cars', '4', '--placeholder-values'])
build_network(sumo/runs/traffic_lights-r0.2-s3, NetworkConfig(road_length=200.0, max_speed=13.89, junction_type='traffic_light')) -> sumo/runs/traffic_lights-r0.2-s3/crossing.net.xml
generate_batch(4, 3, 0.2) -> [('L1', 'L', 0.68, 2.0), ('U1', 'U', 1.83, 2.0), ('L2', 'L', 4.29, 2.0), ('U2', 'U', 6.62, 2.0)]
write_routes -> sumo/runs/traffic_lights-r0.2-s3/crossing.rou.xml
write_sumocfg -> sumo/runs/traffic_lights-r0.2-s3/crossing.sumocfg
SumoEnv(SumoEnvConfig(sumocfg=WindowsPath('sumo/runs/traffic_lights-r0.2-s3/crossing.sumocfg'), gui=False, step_length=None, control_zone_length=None, crossing_time=2.0, stop_margin=1.0, disable_right_of_way=False, seed=3, extra_args=()))
run_baseline(env, {'seed': 3, 'arrival_rate': 0.2, 'run_id': 'traffic_lights-r0.2-s3'})
save_run_logs(result, 'sumo_output') -> ['sumo_output/traffic_lights-r0.2-s3/vehicles.csv', 'sumo_output/traffic_lights-r0.2-s3/queues.csv', 'sumo_output/traffic_lights-r0.2-s3/decisions.csv', 'sumo_output/traffic_lights-r0.2-s3/run.json']
  result: n_vehicles=4 duration_s=64.1 steps_run=641 collisions=0 teleports=0 crossing_time=2.0 switch_time=None
run_id:        traffic_lights-r0.2-s3
method:        traffic_lights   seed: 3   arrival_rate: 0.2   cars: 4
values:        crossing_time 2.0, switch_time 1.0 (placeholders)
duration:      64.1 s simulated, 641 steps
collisions:    0   teleports: 0
scenario:      sumo/runs/traffic_lights-r0.2-s3/
logs:          sumo_output/traffic_lights-r0.2-s3/ (vehicles.csv, queues.csv, decisions.csv, run.json)
main returned 0
  vehicles.csv: L1 arrival 14.428509719222463 crossing 2.0 planned - entry 45.9 exit 48.6
  vehicles.csv: U1 arrival 15.628509719222462 crossing 2.0 planned - entry 15.7 exit 16.8
  vehicles.csv: L2 arrival 18.028509719222463 crossing 2.0 planned - entry 48.1 exit 50.0
  vehicles.csv: U2 arrival 20.42850971922246 crossing 2.0 planned - entry 20.5 exit 21.6
  decisions.csv: run_id,time,n_cars,solver,code,decision_time_s

===== unknown method =====
ValueError: method must be one of ('fcfs', 'ga', 'hybrid', 'traffic_lights'), got 'random'
```
