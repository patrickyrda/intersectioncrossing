# T34 - Two-way SumoEnv (#69)

## 1. Description

With `two_way=True`, `SumoEnv` in `src/aim/sumo_env.py` now handles the 4 lanes of the two-way network and reads each car's movement (straight, left or right) from its route. It adds the braking time of a turning car to its `arrival_time`, with the turn speeds and the car's deceleration read from SUMO. It looks for each car's exit on `EXIT_EDGES[(lane, movement)]`, and `waiting_vehicles()` returns the real movement. The project needs this to control the two-way crossing, where cars turn. One-way runs (`two_way=False`, the default) make the same calls and give the same results as before.

## 2. Call flow

Main functions, with `two_way=True`: `start()` once, then `step()`. The diagram follows one new car until its exit.

```mermaid
sequenceDiagram
    participant C as caller
    participant E as SumoEnv
    participant A as estimate_arrival_time
    participant S as SUMO (TraCI)

    C->>E: start()
    E->>S: traci.start(command)
    loop each of the 4 lanes
        E->>S: lane.getLength, lane.getMaxSpeed
        S-->>E: length, speed limit
    end
    loop each of the 12 (lane, movement) pairs of EXIT_EDGES
        E->>S: lane.getLinks(incoming lane)
        S-->>E: links
        opt a link leads to the exit edge of the pair
            E->>S: lane.getMaxSpeed(lane inside J)
            S-->>E: turn speed
        end
    end
    alt TraCI error (a one-way network has no R_in)
        E-->>C: SumoError (could not start SUMO)
    else fewer than 12 turn speeds found
        E-->>C: SumoError (the network is not two-way)
    else 12 turn speeds found
        E-->>C: started
    end

    C->>E: step()
    E->>S: simulationStep(), simulation.getTime()
    S-->>E: now
    E->>S: lane.getLastStepVehicleIDs(incoming lane)
    S-->>E: a new car
    E->>S: vehicle.getLanePosition, getMaxSpeed, getLength
    S-->>E: pos, car max speed, car length
    E->>S: vehicle.getRoute(car)
    S-->>E: route
    alt the last edge of the route matches no movement of the lane
        E-->>C: SumoError (route and car)
    else one movement matches
        E->>S: vehicle.getDecel(car)
        S-->>E: decel
        E->>A: now, pos, lane length, v_free, previous arrival, turn_speed, decel
        A-->>E: arrival_time
        opt disable_right_of_way (default True)
            E->>S: vehicle.setSpeedMode(car, 23)
        end
        E->>S: vehicle.getRoadID(car)
        S-->>E: road (still the incoming lane)
        E-->>C: StepInfo
    end

    loop later calls, until exit_time is set
        C->>E: step()
        E->>S: vehicle.getRoadID(car)
        S-->>E: road (entry_time = now the first time it is inside J or on the exit edge)
        opt road is EXIT_EDGES[(lane, movement)]
            E->>S: vehicle.getLanePosition(car)
            S-->>E: position (exit_time = now if position >= car length)
        end
        E-->>C: StepInfo
    end
```

The diagram leaves out the other calls of `step()` (queue lengths, collisions, teleports) and the `stop_margin` check of `start()`.

### Why it works (for the oral)

- **Extra braking time:** a turning car must slow down even when it is alone; without this time it would show a waiting time that no passing order can remove.
- **Exit edge by movement:** looking on the straight exit, a turning car would seem to stay inside `J` until it leaves the network, and the controller would keep the conflicting cars waiting.
- **Speeds read from SUMO:** the turn speeds depend on the shape of the junction, so values written in the code would be wrong for another network.

## 3. Simulation

Input:

- the example of the ticket: `sim_time = 0.5`, `lane_position = 5.0`, `lane_length = 195.0`, `free_flow_speed = 10.0`;
- a SUMO run with 3 cars of lane `L`, 20 s apart: `L1` straight, `L2` left, `L3` right. Each car is held when detected and released 3 s before its `arrival_time`.

### Script

File: `learning/scratch/issue-69.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-69.py
```

```python
"""Walkthrough script for #69: SumoEnv on the two-way network."""

import contextlib
import io
import tempfile
from pathlib import Path

from aim.model import Vehicle
from aim.sumo_env import SumoEnv, SumoEnvConfig, estimate_arrival_time
from aim.sumo_network import (
    EXIT_EDGES,
    OUTGOING_EDGES,
    NetworkConfig,
    VehicleTypeConfig,
    build_network,
    write_routes,
    write_sumocfg,
)

print("=== 1. estimate_arrival_time(0.5, 5.0, 195.0, 10.0) ===")
v, b = 10.0, 4.5
print(f"{'turn_speed':<12}{'decel':<7}{'delay by hand':<22}{'result'}")
print(f"{'None':<12}{'None':<7}{'-':<22}{estimate_arrival_time(0.5, 5.0, 195.0, v):.3f}")
for turn_speed in (6.0, 12.0):
    u = min(v, turn_speed)
    braking = (v - u) ** 2 / (2 * b * v)
    result = estimate_arrival_time(0.5, 5.0, 195.0, v, turn_speed=turn_speed, decel=b)
    print(f"{turn_speed:<12}{b:<7}{braking:<22.3f}{result:.3f}")

cars = [
    Vehicle("L1", "L", "straight", 0.0, 2.0),
    Vehicle("L2", "L", "left", 20.0, 2.0),
    Vehicle("L3", "L", "right", 40.0, 2.0),
]

# SUMO's files go to a temporary directory that is deleted at the end.
with tempfile.TemporaryDirectory() as tmp:
    net = build_network(tmp, NetworkConfig(two_way=True))
    routes = write_routes(cars, Path(tmp) / "crossing.rou.xml", VehicleTypeConfig(), two_way=True)
    cfg = write_sumocfg(net, routes, Path(tmp) / "crossing.sumocfg")

    # redirect_stdout hides any connection message printed by traci.
    with contextlib.redirect_stdout(io.StringIO()):
        with SumoEnv(SumoEnvConfig(sumocfg=cfg, two_way=True)) as env:
            while True:
                info = env.step()
                for car in env.waiting_vehicles():
                    if info.time >= car.arrival_time - 3.0:
                        env.release_vehicle(car.id)
                    else:
                        assert env.hold_vehicle(car.id)
                if info.min_expected == 0:
                    break
    records = env.vehicle_records()

print()
print("=== 2. Two-way run ===")
print(
    f"{'car':<5}{'movement':<10}{'exit edge':<11}{'arrival_time':<14}"
    f"{'entry_time':<12}{'exit_time':<11}time inside J"
)
for r in records:
    print(
        f"{r.id:<5}{r.movement:<10}{EXIT_EDGES[(r.lane, r.movement)]:<11}"
        f"{r.arrival_time:<14.2f}{r.entry_time:<12.2f}{r.exit_time:<11.2f}"
        f"{r.exit_time - r.entry_time:.2f}"
    )

print()
print("=== 3. Checks ===")
delays = [r.entry_time - r.arrival_time for r in records]
assert len(records) == 3 and all(0.0 <= d <= 0.2 for d in delays)
print(f"every car enters within 0.2 s after its arrival_time: {[round(d, 2) for d in delays]}")

turning = [EXIT_EDGES[(r.lane, r.movement)] for r in records if r.movement != "straight"]
assert len(turning) == 2 and OUTGOING_EDGES["L"] not in turning
print(f"left and right cars leave on {turning}, not on {OUTGOING_EDGES['L']}")
```

### Output

```
=== 1. estimate_arrival_time(0.5, 5.0, 195.0, 10.0) ===
turn_speed  decel  delay by hand         result
None        None   -                     19.500
6.0         4.5    0.178                 19.678
12.0        4.5    0.000                 19.500

=== 2. Two-way run ===
car  movement  exit edge  arrival_time  entry_time  exit_time  time inside J
L1   straight  L_out      13.61         13.70       15.10      1.40
L2   left      D_out      33.89         34.00       36.30      2.30
L3   right     U_out      54.05         54.10       56.20      2.10

=== 3. Checks ===
every car enters within 0.2 s after its arrival_time: [0.09, 0.11, 0.05]
left and right cars leave on ['D_out', 'U_out'], not on L_out
```

### Reading the output

**Step 1.** The formula of `specs/sumo_env.md` is `u = min(free_flow_speed, turn_speed)`, then a delay of `(free_flow_speed - u) ** 2 / (2 * decel * free_flow_speed)`.

- Turn speed 6.0: `u = 6`, so the delay is `(10 - 6)² / (2 * 4.5 * 10) = 0.178` s and the result is `19.5 + 0.178 = 19.678`.
- Turn speed 12.0: `u = min(10, 12) = 10`, so there is no delay. The car is already slower than the turn.

**Step 2.** According to `specs/sumo_env.md`, SUMO gives these turn speeds with the default network: 8.00 m/s for left turns, 6.51 for right turns and 13.89 straight. Here the turning cars spend more time inside `J` (2.30 s and 2.10 s) than the straight car (1.40 s).

**Step 3.** All 3 cars enter `J` close to their estimate. `L2` and `L3` leave on `D_out` and `U_out`; before this ticket, their exit was looked for on `L_out`.
