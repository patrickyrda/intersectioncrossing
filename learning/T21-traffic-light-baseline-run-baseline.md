# T21 - Traffic-light baseline run_baseline (#42)

## 1. Description

`run_baseline` (in `src/aim/trafficlight_baseline.py`) runs a simulation where junction `J` is SUMO's own fixed-time traffic light: it only calls `env.step()` on an already-started `SumoEnv` until every car has left the network or `max_steps` is reached. It never holds, releases or plans a car, so the cars just follow the light with SUMO's driving rules. It returns the same `RunResult` as `run_controller`, with `method = "traffic_lights"` and no planned entry times, decisions, objective, switch time or GA config, so `save_run_logs` writes it like any other run. The project needs it as the reference model: the classic light that FCFS, GA and hybrid are compared against on the same KPIs.

## 2. Call flow

Main function: `run_baseline(env, seed, arrival_rate, run_id, max_steps)`.

```mermaid
sequenceDiagram
    participant C as caller
    participant R as run_baseline
    participant D as env.is_done
    participant S as env.step
    participant V as env.vehicle_records
    participant Q as env.queue_records

    Note over C,Q: before the call, the caller builds the light network and starts env
    C->>R: env, seed, arrival_rate, run_id, max_steps
    alt max_steps is not an int >= 1
        R-->>C: raises ValueError naming max_steps
    else max_steps is valid
        R->>R: run_id = run_id or "traffic_lights-s{seed}", steps_run = 0, duration_s = 0.0
        R->>D: finished?
        alt env is not running
            D-->>R: raises SumoError
            R-->>C: SumoError propagates
        else env is running
            D-->>R: True or False
            loop while not done and steps_run < max_steps
                R->>S: advance one step
                alt SUMO or TraCI fails
                    S-->>R: raises SumoError
                    R-->>C: SumoError propagates
                else step succeeds
                    S-->>R: StepInfo(time, ...)
                    R->>R: steps_run += 1, duration_s = time
                end
                R->>D: finished?
                D-->>R: True or False
            end
            R->>V: all recorded cars
            V-->>R: list of VehicleRecord
            R->>R: sort by (arrival_time, id), one VehicleLogRow each, planned_entry_time = None
            R->>R: read env.total_collisions and env.total_teleports
            R->>Q: all queue samples
            Q-->>R: list of (time, lane, queue_length)
            R-->>C: RunResult(method="traffic_lights", objective=None, switch_time=None, ga_config=None, decision_log=[])
        end
    end
```

Points to know for the oral:
- **Read only.** It uses `is_done`, `step`, `vehicle_records`, `queue_records`, `total_collisions` and `total_teleports`. It never calls `hold_vehicle`, `release_vehicle`, `set_vehicle_speed`, `start` or `close`. It never imports `traci`, so the unit tests drive it with a fake env.
- **Loop order.** `env.is_done()` is tested before the step count, so it is called once more than `env.step()`.
- **Inputs.** `max_steps` is checked before anything else (`0`, `2.5` and `True` are refused). A `run_id` of `None` or `""` gives `traffic_lights-s{seed}`; unlike `ControllerConfig`, nothing else about `run_id` is checked. `seed` and `arrival_rate` are only stored (and `seed` names the run).
- **Hitting `max_steps` is not an error.** You get a normal result with partial data.
- **The two `# type: ignore`.** `RunResult` types `objective` as `str` and `switch_time` as `float`, but a light has neither, so both are `None`. `save_run_logs` writes them as `null` in `run.json`.
- **The caller's job.** `run_baseline` does not check that the network has a light, or how `env` was configured.

## 3. Simulation

This is a real SUMO run, not a fake env.

### Input

4 cars on the default network except `junction_type="traffic_light"`, with `SumoEnvConfig(disable_right_of_way=False)` (`crossing_time = 2.0`) and a 0.1 s step. The call is `run_baseline(env, seed=3, arrival_rate=0.2)`. The `0.2` is only a label here: these hand-written cars were not generated with it.

| Car | Lane | Enters its road at (s) |
|---|---|---|
| U1 | U | 0.0 |
| L1 | L | 1.0 |
| L2 | L | 3.0 |
| U2 | U | 35.0 |

### The light that `netconvert` built (90 s cycle)

| State | Duration | `U` | `L` | First seen at t (s) |
|---|---|---|---|---|
| `Gr` | 42 s | green | red | 0.1 |
| `yr` | 3 s | yellow | red | 42.1 |
| `rG` | 42 s | red | green | 45.1 |
| `ry` | 3 s | red | yellow | 87.1 |
| `Gr` (next cycle) | 42 s | green | red | 90.1 |

### Intermediate values

Before the loop: `run_id = "traffic_lights-s3"`, `steps_run = 0`, `duration_s = 0.0`. In the loop, only the steps where something changed are listed. "Halted" is the queue: cars before `J` slower than 0.1 m/s.

| `steps_run` | `duration_s` | What happened in that step |
|---|---|---|
| 1 | 0.1 | U1 detected, `arrival_time` 13.73 |
| 11 | 1.1 | L1 detected, `arrival_time` 14.73 |
| 31 | 3.1 | L2 detected, `arrival_time` 16.73 |
| 138 | 13.8 | U1 enters `J` on green (`entry_time`) |
| 149 | 14.9 | U1 clears `J` (`exit_time`) |
| 163 | 16.3 | 1 car halted on `L` (red) |
| 213 | 21.3 | 2 halted on `L` |
| 351 | 35.1 | U2 detected, `arrival_time` 48.73 |
| 421 | 42.1 | light `yr` |
| 451 | 45.1 | light `rG`, 1 halted on `L` |
| 454 | 45.4 | 0 halted on `L` |
| 459 | 45.9 | L1 enters `J` |
| 481 | 48.1 | L2 enters `J` |
| 486 | 48.6 | L1 clears `J` |
| 500 | 50.0 | L2 clears `J` |
| 503 | 50.3 | U2 halted at red: 1 halted on `U` |
| 871 | 87.1 | light `ry` |
| 901 | 90.1 | light `Gr`, 0 halted on `U` |
| 909 | 90.9 | U2 enters `J` |
| 936 | 93.6 | U2 clears `J` |
| 1075 | 107.5 | last step: after it, `is_done()` is `True` |

The loop made 1075 calls to `step()` and 1076 to `is_done()`.

After the loop:

| Value | Result |
|---|---|
| `records`, sorted by `(arrival_time, id)` | U1, L1, L2, U2 |
| `n_vehicles = len(vehicle_log)` | 4 |
| `crossing_time = vehicle_log[0].crossing_time` | 2.0 |
| `env.total_collisions`, `env.total_teleports` | 0, 0 |
| `env.queue_records()` | 2150 samples (1075 steps × 2 lanes) |

### Final output

The returned `RunResult`:

| Field | Value |
|---|---|
| `run_id`, `method` | `'traffic_lights-s3'`, `'traffic_lights'` |
| `seed`, `arrival_rate` | 3, 0.2 |
| `n_vehicles`, `steps_run`, `duration_s` | 4, 1075, 107.5 |
| `collisions`, `teleports` | 0, 0 |
| `objective`, `switch_time`, `ga_config` | `None`, `None`, `None` |
| `crossing_time` | 2.0 |
| `queue_log`, `decision_log` | 2150 samples, `[]` |

Its `vehicle_log` (every row also has `run_id = 'traffic_lights-s3'`, `movement = 'straight'` and `crossing_time = 2.0`). The last column is computed by the script, not by `run_baseline`.

| id | `arrival_time` | `planned_entry_time` | `entry_time` | `exit_time` | waiting: entry − arrival (s) |
|---|---|---|---|---|---|
| U1 | 13.7285 | `None` | 13.8 | 14.9 | 0.07 |
| L1 | 14.7285 | `None` | 45.9 | 48.6 | 31.17 |
| L2 | 16.7285 | `None` | 48.1 | 50.0 | 31.37 |
| U2 | 48.7285 | `None` | 90.9 | 93.6 | 42.17 |

What to notice:
- **`duration_s` (107.5) is not the `clearing_time` KPI.** The last car clears `J` at 93.6, and the loop goes on until it has left the network.
- **`arrival_time` is not the time in the input table.** It is `SumoEnv`'s free-flow estimate of when the car would reach `J`, made the same way for every method, so waiting times can be compared.
- **`crossing_time = 2.0` is not a measurement.** It is the configured value, copied from the first row.
- **With `max_steps=200`:** `steps_run = 200`, `duration_s = 20.0`, and `n_vehicles` is only 3 because U2 was not detected yet. `n_vehicles` counts recorded cars, not cars in the route file. L1 and L2 have no `entry_time` or `exit_time`.
- **Careful at the oral.** `specs/baseline_lights.md` says that without `disable_right_of_way=False` cars ignore the light. This run does not show that: with `True`, the four entry times are identical. The speed mode set then (23 = 16 + 4 + 2 + 1) still has the red-light bit (16); it drops the junction right-of-way bit (8). Keep `False` anyway: the spec asks for it, and it leaves SUMO's default speed mode on every car.

### Run it yourself

Run from the repository root, with SUMO and `traci` installed. The script writes to `learning/scratch/issue-42-net/`. It wraps `env.step` and `env.is_done` to print values, and reads one private attribute (`env._conn`) to show the colour of the light.

Script `learning/scratch/issue-42.py`:

```python
"""Run run_baseline (#42) on real SUMO: 4 cars under the fixed-time light at J."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from aim.controller import save_run_logs
from aim.model import Vehicle
from aim.sumo_env import SumoEnv, SumoEnvConfig, SumoError
from aim.sumo_network import NetworkConfig, build_network, write_routes, write_sumocfg
from aim.trafficlight_baseline import run_baseline

sys.stdout.reconfigure(line_buffering=True)  # keep our lines and SUMO's in order
OUT = Path("learning/scratch/issue-42-net")

# For write_routes, arrival_time is the DEPART time: when the car enters its 200 m road
CARS = [
    Vehicle("U1", "U", "straight", 0.0, 2.0),
    Vehicle("L1", "L", "straight", 1.0, 2.0),
    Vehicle("L2", "L", "straight", 3.0, 2.0),
    Vehicle("U2", "U", "straight", 35.0, 2.0),
]
net = build_network(OUT, NetworkConfig(junction_type="traffic_light"))
routes = write_routes(CARS, OUT / "crossing.rou.xml")
sumocfg = write_sumocfg(net, routes, OUT / "crossing.sumocfg")
config = SumoEnvConfig(sumocfg=sumocfg, disable_right_of_way=False)

root = ET.parse(net).getroot()
links = {c.get("linkIndex"): c.get("from") for c in root.iter("connection") if c.get("tl")}
for tl in root.iter("tlLogic"):
    phases = [f"{p.get('state')} {p.get('duration')} s" for p in tl.iter("phase")]
    print(f"tlLogic {tl.get('id')} type={tl.get('type')}: {phases}")
print("state letters, in order:", [links[i] for i in sorted(links)])


def watch(env):
    """Wrap env.step and env.is_done (read only) to print what happens at each step."""
    step, is_done = env.step, env.is_done
    seen, last, count = {}, {}, {"step": 0, "is_done": 0}

    def spy_step():
        info = step()
        count["step"] += 1
        # env._conn is private: used here only to show the colour of the light
        light = env._conn.trafficlight.getRedYellowGreenState("J")
        events = [f"light {light}"] if light != last.get("light") else []
        for r in env.vehicle_records():
            old = seen.get(r.id)
            if old is None:
                events.append(f"{r.id} detected, arrival_time {r.arrival_time:.2f}")
            elif old.entry_time != r.entry_time:
                events.append(f"{r.id} entry_time {r.entry_time}")
            elif old.exit_time != r.exit_time:
                events.append(f"{r.id} exit_time {r.exit_time}")
            seen[r.id] = r
        if info.queue_lengths != last.get("queues"):
            events.append(f"halted {info.queue_lengths}")
        last.update(light=light, queues=info.queue_lengths)
        if events:
            print(f"  step {count['step']:>4}  t={info.time:<5}  " + " | ".join(events))
        return info

    def spy_is_done():
        count["is_done"] += 1
        return is_done()

    env.step, env.is_done = spy_step, spy_is_done
    return count


print("\n--- run_baseline(env, seed=3, arrival_rate=0.2) ---")
with SumoEnv(config) as env:
    count = watch(env)
    result = run_baseline(env, seed=3, arrival_rate=0.2)
print("calls:", count)

print("\n--- returned RunResult ---")
for name, value in vars(result).items():
    if name == "vehicle_log":
        print("  vehicle_log =", *value, sep="\n    ")
    elif name == "queue_log":
        print(f"  queue_log = {len(value)} samples, first two: {value[:2]}")
    else:
        print(f"  {name} = {value!r}")
waits = {r.id: round(r.entry_time - r.arrival_time, 2) for r in result.vehicle_log}
print("waiting_time = entry_time - arrival_time (this script, not run_baseline):", waits)

paths = save_run_logs(result, OUT / "logs")
print("\nvehicles.csv (first 3 lines):", *paths["vehicles"].read_text().splitlines()[:3], sep="\n")
print("run.json:", paths["run"].read_text().strip())

print("\n--- max_steps=200 ---")
with SumoEnv(config) as env:
    short = run_baseline(env, max_steps=200)
print(f"steps_run={short.steps_run}, duration_s={short.duration_s}, n_vehicles={short.n_vehicles}")
print("(id, entry, exit):", [(r.id, r.entry_time, r.exit_time) for r in short.vehicle_log])

print("\n--- errors ---")
for kwargs in ({"max_steps": 0}, {}):  # env is closed by now
    try:
        run_baseline(env, **kwargs)
    except (ValueError, SumoError) as exc:
        print(f"{type(exc).__name__}: {exc}")

print("\n--- same scenario with disable_right_of_way=True ---")
with SumoEnv(SumoEnvConfig(sumocfg=sumocfg, disable_right_of_way=True)) as env:
    other = run_baseline(env)
print("entry_time:", {r.id: r.entry_time for r in other.vehicle_log})
```

Command:

```
python learning/scratch/issue-42.py
```

Output:

```
tlLogic J type=static: ['Gr 42 s', 'yr 3 s', 'rG 42 s', 'ry 3 s']
state letters, in order: ['U_in', 'L_in']

--- run_baseline(env, seed=3, arrival_rate=0.2) ---
  step    1  t=0.1    light Gr | U1 detected, arrival_time 13.73 | halted {'L': 0, 'U': 0}
  step   11  t=1.1    L1 detected, arrival_time 14.73
  step   31  t=3.1    L2 detected, arrival_time 16.73
  step  138  t=13.8   U1 entry_time 13.8
  step  149  t=14.9   U1 exit_time 14.9
  step  163  t=16.3   halted {'L': 1, 'U': 0}
  step  213  t=21.3   halted {'L': 2, 'U': 0}
  step  351  t=35.1   U2 detected, arrival_time 48.73
  step  421  t=42.1   light yr
  step  451  t=45.1   light rG | halted {'L': 1, 'U': 0}
  step  454  t=45.4   halted {'L': 0, 'U': 0}
  step  459  t=45.9   L1 entry_time 45.9
  step  481  t=48.1   L2 entry_time 48.1
  step  486  t=48.6   L1 exit_time 48.6
  step  500  t=50.0   L2 exit_time 50.0
  step  503  t=50.3   halted {'L': 0, 'U': 1}
  step  871  t=87.1   light ry
  step  901  t=90.1   light Gr | halted {'L': 0, 'U': 0}
  step  909  t=90.9   U2 entry_time 90.9
  step  936  t=93.6   U2 exit_time 93.6
calls: {'step': 1075, 'is_done': 1076}

--- returned RunResult ---
  run_id = 'traffic_lights-s3'
  method = 'traffic_lights'
  seed = 3
  arrival_rate = 0.2
  n_vehicles = 4
  duration_s = 107.5
  steps_run = 1075
  collisions = 0
  teleports = 0
  objective = None
  switch_time = None
  crossing_time = 2.0
  ga_config = None
  vehicle_log =
    VehicleLogRow(run_id='traffic_lights-s3', id='U1', lane='U', movement='straight', arrival_time=13.728509719222462, crossing_time=2.0, planned_entry_time=None, entry_time=13.8, exit_time=14.9)
    VehicleLogRow(run_id='traffic_lights-s3', id='L1', lane='L', movement='straight', arrival_time=14.728509719222462, crossing_time=2.0, planned_entry_time=None, entry_time=45.9, exit_time=48.6)
    VehicleLogRow(run_id='traffic_lights-s3', id='L2', lane='L', movement='straight', arrival_time=16.728509719222462, crossing_time=2.0, planned_entry_time=None, entry_time=48.1, exit_time=50.0)
    VehicleLogRow(run_id='traffic_lights-s3', id='U2', lane='U', movement='straight', arrival_time=48.728509719222465, crossing_time=2.0, planned_entry_time=None, entry_time=90.9, exit_time=93.6)
  queue_log = 2150 samples, first two: [(0.1, 'L', 0), (0.1, 'U', 0)]
  decision_log = []
waiting_time = entry_time - arrival_time (this script, not run_baseline): {'U1': 0.07, 'L1': 31.17, 'L2': 31.37, 'U2': 42.17}

vehicles.csv (first 3 lines):
run_id,id,lane,movement,arrival_time,crossing_time,planned_entry_time,entry_time,exit_time
traffic_lights-s3,U1,U,straight,13.728509719222462,2.0,,13.8,14.9
traffic_lights-s3,L1,L,straight,14.728509719222462,2.0,,45.9,48.6
run.json: {
  "run_id": "traffic_lights-s3",
  "method": "traffic_lights",
  "seed": 3,
  "arrival_rate": 0.2,
  "n_vehicles": 4,
  "duration_s": 107.5,
  "collisions": 0,
  "teleports": 0,
  "objective": null,
  "switch_time": null,
  "crossing_time": 2.0,
  "ga_config": null
}

--- max_steps=200 ---
steps_run=200, duration_s=20.0, n_vehicles=3
(id, entry, exit): [('U1', 13.8, 14.9), ('L1', None, None), ('L2', None, None)]

--- errors ---
ValueError: max_steps must be an int >= 1, got 0
SumoError: SumoEnv is not running: call start() first

--- same scenario with disable_right_of_way=True ---
entry_time: {'U1': 13.8, 'L1': 45.9, 'L2': 48.1, 'U2': 90.9}
```
