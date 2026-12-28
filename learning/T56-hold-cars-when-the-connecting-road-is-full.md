# T56 - Hold cars when the connecting road is full (#95)

## 1. Description

With the new option `hold_when_full=True` of `ControllerConfig` (default `False`), step 7 of `control_steps` in `src/aim/controller.py` does not release a car that has no room after the junction. `env.has_room(v, committed_order)` answers this: it is `False` when `v` goes to the other intersection and the cars on the connecting road, plus the released cars taking the same exit, already reach what the road can hold. Such a car goes into the list `no_room`, and so do the cars behind it in its lane. The cars of the other lanes are not held by it. The project needs this because with a short connecting road both intersections can block each other for good.

## 2. Call flow

Step 7 for **one** car `v` of `plan_order`, with the option on. `on_time` means that `v` respects the release lead time.

```mermaid
flowchart TD
    A["next car v of plan_order"] --> B{"on_time and<br/>not env.has_room(v, committed_order)?"}
    B -- yes --> N["no_room: stays held,<br/>does not hold other lanes"]
    B -- no --> C{"a car of v.lane<br/>already in no_room?"}
    C -- yes --> N
    C -- no --> D{"on_time, and not held_ahead,<br/>committed or just_left?"}
    D -- yes --> R["release_vehicle(v.id)<br/>committed_order.append(v)"]
    D -- no --> W["waiting_ahead: holds the later cars<br/>that conflict with it"]
```

After the last car, `plan_order` keeps every car that was not released, in the order of the plan. They are all checked again at the next step.

## 3. Simulation

Part a needs no SUMO; part b does.

**Input:**

- **a.** the example of `specs/controller.md`: five cars at A, with a fake environment, once with room and once with the road full (`A_D1` and `A_L1` want to go to B);
- **b.** FCFS on SUMO, a 100 m connecting road, `generate_trips(120, seed=3, arrival_rate=0.6)`, `max_steps=4000` (400 s), without and with the option.

### Script

File: `learning/scratch/issue-95.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-95.py
```

```python
"""Walkthrough script for #95: hold cars when the connecting road is full (part b needs SUMO)."""

import tempfile
from pathlib import Path

from aim.controller import ControllerConfig, control_steps, run_controllers
from aim.model import Vehicle
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig
from aim.sumo_network import write_sumocfg
from aim.two_intersection_network import (
    build_two_intersection_network,
    generate_trips,
    write_trips,
)

# The example of the spec: five cars at A, in the order of the plan
CARS = [
    Vehicle("A_D1", "D", "right", 0.0, 2.0),  # goes to B
    Vehicle("A_D2", "D", "left", 0.1, 2.0),
    Vehicle("A_U1", "U", "straight", 0.2, 2.0),
    Vehicle("A_L1", "L", "straight", 0.3, 2.0),  # goes to B
    Vehicle("B_R1", "R", "right", 0.4, 2.0),
]


class FiveCarsEnv:
    """Fake environment: the five cars wait and nobody moves."""

    total_collisions = 0
    total_teleports = 0

    def __init__(self, full: bool) -> None:
        self.full = full
        self.asked: list[str] = []  # cars given to has_room
        self.released: list[str] = []

    def is_done(self) -> bool:
        return False

    def step(self) -> StepInfo:
        return StepInfo(0.1, {}, 0, 0, 0)

    def waiting_vehicles(self) -> list[Vehicle]:
        return CARS

    def junction_vehicles(self) -> list[str]:
        return []

    def vehicle_records(self) -> list:
        return []

    def hold_vehicle(self, veh_id: str) -> bool:
        return True

    def has_room(self, vehicle: Vehicle, released: list[Vehicle]) -> bool:
        self.asked.append(vehicle.id)
        return not (self.full and vehicle.id in ("A_D1", "A_L1"))

    def release_vehicle(self, veh_id: str) -> None:
        self.released.append(veh_id)


def names(cars: list[Vehicle]) -> str:
    """The IDs of ``cars``, or ``-``."""
    return " ".join(car.id for car in cars) or "-"


print("=== a. Step 7 on the example of the spec (first step) ===")
for label, full in (("Road with room", False), ("Road full", True)):
    env = FiveCarsEnv(full)
    loop = control_steps(env, ControllerConfig(method="fcfs", hold_when_full=True))
    next(loop)  # pauses before the first step
    next(loop)  # runs the first step, pauses again
    state = loop.gi_frame.f_locals  # the lists of the paused loop
    print(f"{label}:")
    print(f"  code            {state['decision_log'][0].code}")
    print(f"  has_room asked  {' '.join(env.asked)}")
    print(f"  released        {' '.join(env.released)}")
    print(f"  no_room         {names(state['no_room'])}")
    print(f"  waiting_ahead   {names(state['waiting_ahead'])}")
    print(f"  plan_order      {names(state['plan_order'])}")


print()
print("=== b. SUMO: FCFS, 100 m road, 120 cars, rate 0.6, seed 3, stopped after 400 s ===")
trips = generate_trips(120, seed=3, arrival_rate=0.6)
total = sum(len(trip.edges) // 2 for trip in trips)  # one crossing = one (in, out) pair

for hold in (False, True):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        net = build_two_intersection_network(out, connecting_length=100.0)
        routes = write_trips(trips, out / "crossing.rou.xml")
        sumocfg = write_sumocfg(net, routes, out / "crossing.sumocfg")
        sumo = SumoEnvConfig(sumocfg=sumocfg, two_way=True, extra_args=("--no-warnings",))
        config = ControllerConfig(method="fcfs", max_steps=4000, hold_when_full=hold)
        with SumoEnv(sumo, "A_") as env_a, SumoEnv(sumo, "B_", main=env_a) as env_b:
            results = run_controllers([(env_a, config), (env_b, config)])

    exits = [r.exit_time for res in results for r in res.vehicle_log if r.exit_time is not None]
    print(f"hold_when_full={hold}:")
    print(f"  crossings finished  {len(exits)} of {total}")
    print(f"  last exit           {max(exits):.1f} s")
    print(f"  steps_run A, B      {results[0].steps_run}, {results[1].steps_run}")
    print(f"  collisions A, B     {results[0].collisions}, {results[1].collisions}")
    print(f"  teleports A, B      {results[0].teleports}, {results[1].teleports}")
```

### Output

```
=== a. Step 7 on the example of the spec (first step) ===
Road with room:
  code            DDULR
  has_room asked  A_D1 A_D2 A_U1 A_L1 B_R1
  released        A_D1 A_D2 B_R1
  no_room         -
  waiting_ahead   A_U1 A_L1
  plan_order      A_U1 A_L1
Road full:
  code            DDULR
  has_room asked  A_D1 A_D2 A_U1 A_L1 B_R1
  released        A_U1 B_R1
  no_room         A_D1 A_D2 A_L1
  waiting_ahead   -
  plan_order      A_D1 A_D2 A_L1

=== b. SUMO: FCFS, 100 m road, 120 cars, rate 0.6, seed 3, stopped after 400 s ===
hold_when_full=False:
  crossings finished  69 of 161
  last exit           388.1 s
  steps_run A, B      4000, 4000
  collisions A, B     0, 0
  teleports A, B      2, 2
hold_when_full=True:
  crossings finished  161 of 161
  last exit           254.2 s
  steps_run A, B      2677, 2677
  collisions A, B     0, 0
  teleports A, B      0, 0
```

### Reading the output

The intermediate values of part a, car by car:

| Car (lane, movement) | Road with room | Road full |
|---|---|---|
| `A_D1` (`D` right) | released | `no_room`: no room |
| `A_D2` (`D` left) | released | `no_room`: behind `A_D1` |
| `A_U1` (`U` straight) | `waiting_ahead`: conflicts with `A_D2` | released |
| `A_L1` (`L` straight) | `waiting_ahead`: conflicts with the cars above | `no_room`: no room |
| `B_R1` (`R` right) | released | released |

- **Same plan, different releases:** the code is `DDULR` in both cases, because the solvers do not know about the full road.
- **`has_room asked`:** all five cars respect the lead time, so all five are asked, even `A_D2`, which is held because of its lane.
- **Without the option:** 69 of the 161 crossings finish in 400 s. A crossing is one car going through one intersection, so a car that crosses both counts twice.
- **Teleports:** SUMO had to move blocked cars itself in the run without the option. Both intersections share one simulation, so A and B report the teleports of the same run: do not add them.
- **With the option:** all 161 crossings finish, the last one at 254.2 s, with no collision and no teleport.

### Why it works (for the oral)

- **Why both can block each other without it:** a released car with no room waits at the line, but it is committed, so no conflicting car may go; if this happens at both intersections, both are stuck.
- **Why a car without room does not hold the other lanes:** it was not released, so it stays behind its line, and other cars may cross; only the cars behind it in its lane must wait (no overtaking).
- **Why it is off by default:** one intersection has no connecting road to fill, so it never needs it; with `False`, `env.has_room` is never called and nothing changes.
