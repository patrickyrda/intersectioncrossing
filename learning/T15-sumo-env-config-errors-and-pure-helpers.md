# T15 - SUMO env config, errors and pure helpers (#31)

## 1. Description

`src/aim/sumo_env.py` is the new module that will connect the project to the SUMO simulator, and this ticket adds only the parts that run without SUMO or `traci` installed. It defines the constants, the `SumoError` exception and three frozen dataclasses: `SumoEnvConfig` (how to launch SUMO, checked when created), `VehicleRecord` (raw per-car data for the KPIs) and `StepInfo` (what one simulation step observed). `find_sumo` locates the SUMO program (on `PATH`, then in `$SUMO_HOME/bin`), and `build_sumo_command` builds the command line that starts it. `estimate_arrival_time` computes when a car would reach the junction in free flow and, when given the estimate of the car ahead in the same lane, returns at least 0.01 s more, so cars of one lane keep their order (no overtaking). The project needs this because the next ticket (T16, the `SumoEnv` class) builds on it, and the estimate will become the `arrival_time` that FCFS and the GA work with.

## 2. Call flow

Main function: `estimate_arrival_time`, the helper that works on cars (one car per call). It remembers nothing between calls.

```mermaid
sequenceDiagram
    participant C as caller
    participant E as estimate_arrival_time

    Note over C,E: The loop belongs to the caller (here the script, later SumoEnv.step in T16)
    loop each newly seen car, front of its lane first
        C->>E: sim_time, lane_position, lane_length, free_flow_speed, prev_arrival_time
        alt an input is not a finite number or is out of range
            E-->>C: ValueError naming that input
        else all inputs are valid
            E->>E: remaining = max(0.0, lane_length - lane_position)
            E->>E: raw = sim_time + remaining / free_flow_speed
            alt prev_arrival_time is None (no car ahead given)
                E-->>C: float(raw)
            else prev_arrival_time is given
                E-->>C: float(max(raw, prev_arrival_time + ARRIVAL_STEP))
            end
            C->>C: keep the result as the last arrival of this lane
        end
    end
```

## 3. Simulation

### Input

4 cars, all with `lane_length = 195.0` m and `free_flow_speed = 10.0` m/s. L1, U1 and L2 follow the worked example of `specs/sumo_env.md`; L3 is added to show a raw estimate that is kept.

| Car | Lane | `sim_time` (s) when first seen | `lane_position` (m) |
|---|---|---|---|
| L1 | L | 0.5 | 5.0 |
| U1 | U | 1.1 | 5.0 |
| L2 | L | 1.5 | 20.0 |
| L3 | L | 3.0 | 5.0 |

L2's position is chosen to get the spec's raw estimate of 19.0 s. It only serves to force the clamp: at 10 m/s, L1 would be at about 15 m by then, so a real follower could not be at 20 m.

### Intermediate values

| Car | `prev_arrival_time` | `remaining` (m) | `raw` (s) | `prev + 0.01` | Returned (s) | Why |
|---|---|---|---|---|---|---|
| L1 | `None` | 190.0 | 19.5 | - | **19.5** | first car of lane L: `raw` |
| U1 | `None` | 190.0 | 20.1 | - | **20.1** | first car of lane U: lane L has no effect |
| L2 | 19.5 | 175.0 | 19.0 | 19.51 | **19.51** | `raw` is too early: pushed behind L1 |
| L3 | 19.51 | 190.0 | 22.0 | 19.520000000000003 | **22.0** | `raw` is already later: kept |

The `...003` is ordinary floating-point rounding.

### Final output

Arrival times per lane: `{'L': [19.5, 19.51, 22.0], 'U': [20.1]}`, strictly increasing along each lane.

Two extra calls show the other paths:

- A car at 197 m, past the 195 m lane end: `remaining = 0.0`, so it returns its `sim_time`, 3.0.
- A speed of 0: `ValueError: free_flow_speed must be finite and > 0, got 0.0`.

### Run it yourself

The script reads `remaining` and `raw` from the function's own local variables as it returns (`sys.setprofile`). Only `floor` (the `prev + 0.01` column) is computed by the script, with the same constant as the code.

Script `learning/scratch/issue-31.py`:

```python
import sys

from aim.sumo_env import ARRIVAL_STEP, estimate_arrival_time

LANE_LENGTH = 195.0  # m
SPEED = 10.0  # free-flow speed, m/s

# (id, lane, time when first seen, position on the lane), in the order they are seen
CARS = [
    ("L1", "L", 0.5, 5.0),
    ("U1", "U", 1.1, 5.0),
    ("L2", "L", 1.5, 20.0),
    ("L3", "L", 3.0, 5.0),
]


def call_and_peek(*args):
    """Call the real function and also copy its local variables as it returns."""
    local = {}

    def profiler(frame, event, arg):
        if event == "return" and frame.f_code is estimate_arrival_time.__code__:
            local.update(frame.f_locals)

    sys.setprofile(profiler)
    try:
        result = estimate_arrival_time(*args)
    finally:
        sys.setprofile(None)
    return result, local


print(f"ARRIVAL_STEP={ARRIVAL_STEP} lane_length={LANE_LENGTH} speed={SPEED}")
last_arrival_on_lane = {}
arrivals = {}
for car, lane, sim_time, position in CARS:
    prev = last_arrival_on_lane.get(lane)
    arrival, local = call_and_peek(sim_time, position, LANE_LENGTH, SPEED, prev)
    floor = None if prev is None else prev + ARRIVAL_STEP
    print(
        f"{car}: sim_time={sim_time} position={position} prev={prev} "
        f"remaining={local['remaining']} raw={local['raw']} floor={floor} -> {arrival}"
    )
    last_arrival_on_lane[lane] = arrival
    arrivals.setdefault(lane, []).append(arrival)
print("arrival times per lane:", arrivals)

# Edge case: a car already past the end of the lane
arrival, local = call_and_peek(3.0, 197.0, LANE_LENGTH, SPEED)
print(f"past the end: remaining={local['remaining']} -> {arrival}")

# Error branch: a speed of 0 is rejected
try:
    estimate_arrival_time(0.5, 5.0, LANE_LENGTH, 0.0)
except ValueError as error:
    print("ValueError:", error)
```

Command:

```
python learning/scratch/issue-31.py
```

Output:

```
ARRIVAL_STEP=0.01 lane_length=195.0 speed=10.0
L1: sim_time=0.5 position=5.0 prev=None remaining=190.0 raw=19.5 floor=None -> 19.5
U1: sim_time=1.1 position=5.0 prev=None remaining=190.0 raw=20.1 floor=None -> 20.1
L2: sim_time=1.5 position=20.0 prev=19.5 remaining=175.0 raw=19.0 floor=19.51 -> 19.51
L3: sim_time=3.0 position=5.0 prev=19.51 remaining=190.0 raw=22.0 floor=19.520000000000003 -> 22.0
arrival times per lane: {'L': [19.5, 19.51, 22.0], 'U': [20.1]}
past the end: remaining=0.0 -> 3.0
ValueError: free_flow_speed must be finite and > 0, got 0.0
```
