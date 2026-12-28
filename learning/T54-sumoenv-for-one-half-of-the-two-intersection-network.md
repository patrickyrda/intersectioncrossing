# T54 - SumoEnv for one half of the two-intersection network (#93)

## 1. Description

`SumoEnv` in `src/aim/sumo_env.py` can now read only one half of the two-intersection network: `prefix` (`"A_"` or `"B_"`) is put in front of the names of its roads and junction. Two environments share one simulation: the one given as `main` launches, moves and closes SUMO, and the other only reads it. A car coming from the other intersection is already detected on the edge before its incoming edge, and its movement is read from the edge that follows the incoming edge in its route. `has_room` tells whether a car can be released without overfilling the connecting road, which the project needs to control the two intersections (stage 3).

## 2. Call flow

One step of the two environments. The caller always calls `env_a.step()` first (`env_b` was built with `main=env_a`).

```mermaid
sequenceDiagram
    participant C as Caller
    participant A as env_a (main=None)
    participant B as env_b (main=env_a)
    participant S as SUMO

    C->>A: step()
    A->>S: simulationStep()
    A->>S: getTime()
    S-->>A: now
    loop each watched edge of half A (incoming edges, then B_R_out)
        A->>S: getLastStepVehicleIDs(edge)
        S-->>A: car IDs (a new one is recorded with its arrival_time)
    end
    loop each car of A that has not exited
        A->>S: getRoadID(car)
        S-->>A: road (sets entry_time, exit_time)
    end
    A->>S: halting cars per watched edge, collisions, teleports, min expected
    S-->>A: counts
    A-->>C: StepInfo(time, queue_lengths, ...)

    C->>B: step()
    Note over B,S: no simulationStep(), SUMO does not move
    B->>S: getTime()
    S-->>B: same now
    loop each watched edge of half B (incoming edges, then A_L_out)
        B->>S: getLastStepVehicleIDs(edge)
        S-->>B: car IDs
    end
    loop each car of B that has not exited
        B->>S: getRoadID(car)
        S-->>B: road
    end
    B->>S: halting cars per watched edge, collisions, teleports, min expected
    S-->>B: counts
    alt a TraCI call fails or a route matches no movement
        B-->>C: raise SumoError
    else
        B-->>C: StepInfo(time, queue_lengths, ...)
    end
    Note over C,A: env_a.step() raises SumoError in the same cases
```

## 3. Simulation

This runs on real SUMO with the worked example of `specs/sumo_env.md`, driven by SUMO's own rules (no controller).

**Input:**

- the 6 cars of `generate_trips(6, seed=0)`;
- the 400 m network for a and b, the 100 m network for c;
- `disable_right_of_way=False`, `two_way=True`.

### Script

File: `learning/scratch/issue-93.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-93.py
```

```python
"""Walkthrough script for #93: two SumoEnv sharing one two-intersection simulation (needs SUMO)."""

import tempfile
from pathlib import Path

from aim.model import Vehicle
from aim.sumo_env import SumoEnv, SumoEnvConfig
from aim.sumo_network import write_sumocfg
from aim.two_intersection_network import (
    build_two_intersection_network,
    generate_trips,
    write_trips,
)


def make_config(out_dir: Path, connecting_length: float) -> SumoEnvConfig:
    """Build the scenario of the worked example, driven by SUMO's own rules."""
    net = build_two_intersection_network(out_dir, connecting_length=connecting_length)
    routes = write_trips(generate_trips(6, seed=0), out_dir / "crossing.rou.xml")
    sumocfg = write_sumocfg(net, routes, out_dir / "crossing.sumocfg")
    return SumoEnvConfig(
        sumocfg=sumocfg,
        disable_right_of_way=False,
        two_way=True,
        extra_args=("--no-warnings",),
    )


def print_records(name: str, env: SumoEnv) -> None:
    """Print the records of one environment, in arrival order."""
    print(f"=== a. {name}: {len(env.vehicle_records())} cars ===")
    print(f"{'car':<6}{'lane':<6}{'movement':<10}{'arrival':>8}{'entry':>7}{'exit':>7}")
    for r in sorted(env.vehicle_records(), key=lambda r: (r.arrival_time, r.id)):
        print(
            f"{r.id:<6}{r.lane:<6}{r.movement:<10}"
            f"{r.arrival_time:>8.2f}{r.entry_time:>7.1f}{r.exit_time:>7.1f}"
        )
    print()


route = next(trip.edges for trip in generate_trips(6, seed=0) if trip.id == "B_R1")
print("Route of B_R1:", " ".join(route))
print()

with tempfile.TemporaryDirectory() as tmp:
    config = make_config(Path(tmp) / "net400", 400.0)
    first_seen = {}  # environment name -> (time, edge) when it first records B_R1
    with SumoEnv(config, "A_") as env_a, SumoEnv(config, "B_", main=env_a) as env_b:
        while not env_a.is_done() and env_a.sim_time < 200.0:
            env_a.step()  # A first: it moves SUMO
            env_b.step()  # B only reads
            for name, env in (("env_a", env_a), ("env_b", env_b)):
                if name not in first_seen and any(r.id == "B_R1" for r in env.vehicle_records()):
                    # Private connection, used here only to ask SUMO where the car is.
                    edge = env._conn.vehicle.getRoadID("B_R1")
                    first_seen[name] = (env.sim_time, edge)

    print_records("env_a", env_a)
    print_records("env_b", env_b)

    print("=== b. First step where each environment records B_R1 ===")
    for name, (time, edge) in sorted(first_seen.items(), key=lambda item: item[1]):
        print(f"{name}: t = {time:.1f} s, on edge {edge}")
    print()

    print("=== c. has_room on the 100 m network, before any car enters ===")
    straight = Vehicle("A_L1", "L", "straight", 10.0, 2.0)
    left = Vehicle("A_L2", "L", "left", 11.0, 2.0)
    with SumoEnv(make_config(Path(tmp) / "net100", 100.0), "A_") as env:
        for car, n_released in ((straight, 10), (straight, 11), (left, 11)):
            answer = env.has_room(car, [straight] * n_released)
            print(f"L {car.movement:<9}{n_released} released L straight cars -> {answer}")
```

### Output

```
Route of B_R1: B_R_in B_R_out A_R_in A_U_out

=== a. env_a: 5 cars ===
car   lane  movement   arrival  entry   exit
A_D1  D     left         20.39   20.7   28.0
A_U1  U     right        20.95   21.0   23.1
A_U2  U     straight     21.11   23.3   25.0
A_D2  D     right        21.85   26.8   29.1
B_R1  R     left         45.49   46.1   48.5

=== a. env_b: 3 cars ===
car   lane  movement   arrival  entry   exit
B_R1  R     straight     15.21   16.0   17.9
B_R2  R     left         18.29   19.0   21.4
A_D2  L     right        56.56   57.7   59.7

=== b. First step where each environment records B_R1 ===
env_b: t = 1.7 s, on edge B_R_in
env_a: t = 17.5 s, on edge B_R_out

=== c. has_room on the 100 m network, before any car enters ===
L straight 10 released L straight cars -> True
L straight 11 released L straight cars -> False
L left     11 released L straight cars -> True
```

### Reading the output

- **`B_R1`** is in both tables, on lane `R` each time: `straight` in `env_b`, then `left` in `env_a`. Its route gives both: `B_R_out` follows `B_R_in`, and `A_U_out` follows `A_R_in`.
- **`env_a` first sees `B_R1` on `B_R_out`**, the edge before its incoming edge `A_R_in`.
- **`A_D2`** is in both tables too: lane `D` in `env_a`, then lane `L` in `env_b`.
- **`has_room`:** on 100 m the limit is 11 cars in one direction. No car is on the road yet, so 10 released cars leave room and 11 do not. The `L` left car does not go to B, so the answer is `True`.

### Why it works (for the oral)

- **One shared simulation:** both halves must read the same moment, so `env_a` steps first (it moves SUMO) and `env_b` then only reads.
- **`env_b` also watches `A_L_out`, the edge before `M`:** a car gets its free-flow `arrival_time` as soon as it is there, so time lost in a queue on the connecting road counts as waiting.
- **`has_room` also counts the released cars with the same exit:** they are on their way there, although they are not on the connecting road yet. It also counts a car that is exactly on `M`, on the very short lane between the two halves of the road.
