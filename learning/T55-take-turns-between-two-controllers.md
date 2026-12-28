# T55 - Take turns between two controllers (#94)

## 1. Description

The body of `run_controller` in `src/aim/controller.py` is now the generator `control_steps`, which pauses with one `yield` at the start of each iteration of its loop. `run_controllers` takes a list of `(env, config)` pairs, gives each controller one `next()` in turn until all have ended, and returns their results in the order of the list. The project needs this to run one controller per intersection on the same simulation. `run_controller(env, config)` is now `run_controllers([(env, config)])[0]`.

## 2. Call flow

`run_controllers` with two controllers; `env_a` moves the simulation, so it is first in the list.

```mermaid
sequenceDiagram
    participant C as Caller
    participant R as run_controllers
    participant LA as loop A (control_steps)
    participant LB as loop B (control_steps)
    participant EA as env_a
    participant EB as env_b

    C->>R: [(env_a, config_a), (env_b, config_b)]
    Note over R,LB: control_steps(env, config) only creates the generators, nothing runs yet
    loop while a generator has not ended
        R->>LA: next()
        alt first turn
            Note over LA: creates its variables, no step yet
            LA-->>R: paused at yield
        else later turns
            LA->>EA: step() (SUMO moves)
            EA-->>LA: StepInfo(time, ...)
            Note over LA: observe, replan if a new car, release
            alt not done and steps_run < max_steps
                LA-->>R: paused at yield
            else finished
                LA->>EA: vehicle_records(), queue_records()
                LA-->>R: StopIteration (value = RunResult of A)
            end
        end
        R->>LB: next()
        alt first turn
            Note over LB: creates its variables, no step yet
            LB-->>R: paused at yield
        else later turns
            LB->>EB: step() (SUMO does not move)
            EB-->>LB: StepInfo(same time, ...)
            Note over LB: observe, replan if a new car, release
            alt not done and steps_run < max_steps
                LB-->>R: paused at yield
            else finished
                LB->>EB: vehicle_records(), queue_records()
                LB-->>R: StopIteration (value = RunResult of B)
            end
        end
    end
    R-->>C: [RunResult of A, RunResult of B]
```

A generator that has ended is skipped: its index is already in `results`. A `SumoError` is not caught here: only `StopIteration` is, so the error goes up to the caller.

## 3. Simulation

This needs SUMO. `generate_trips(6, seed=0)`, a 400 m connecting road, FCFS, two controllers.

### Script

File: `learning/scratch/issue-94.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-94.py
```

```python
"""Walkthrough script for #94: two controllers taking turns on one simulation (needs SUMO)."""

import tempfile
from pathlib import Path

from aim.controller import ControllerConfig, run_controllers
from aim.sumo_env import StepInfo, SumoEnv, SumoEnvConfig
from aim.sumo_network import write_sumocfg
from aim.two_intersection_network import (
    build_two_intersection_network,
    generate_trips,
    write_trips,
)

turns: list[tuple[str, float]] = []  # (environment, time) of every step()
released: dict[tuple[str, str], float] = {}  # (who, car) -> time of its release


class NotingEnv(SumoEnv):
    """``SumoEnv`` that notes each ``step()`` and each release."""

    def __init__(self, name: str, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.name = name

    def step(self) -> StepInfo:
        info = super().step()
        turns.append((self.name, info.time))
        return info

    def release_vehicle(self, veh_id: str) -> None:
        released[self.name, veh_id] = self.sim_time
        super().release_vehicle(veh_id)


def seconds(value: float | None) -> str:
    """Format a time of the log; ``-`` when there is none."""
    return "-" if value is None else f"{value:.1f}"


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    net = build_two_intersection_network(out, connecting_length=400.0)
    routes = write_trips(generate_trips(6, seed=0), out / "crossing.rou.xml")
    sumocfg = write_sumocfg(net, routes, out / "crossing.sumocfg")
    config = SumoEnvConfig(sumocfg=sumocfg, two_way=True, extra_args=("--no-warnings",))

    with (
        NotingEnv("A", config, "A_") as env_a,
        NotingEnv("B", config, "B_", main=env_a) as env_b,
    ):
        results = run_controllers(
            [
                (env_a, ControllerConfig(method="fcfs", run_id="A")),
                (env_b, ControllerConfig(method="fcfs", run_id="B")),
            ]
        )

print("=== a. First 3 turns of each environment ===")
print(f"{'turn':<6}{'who':<7}{'time':>6}")
for number, (name, time) in enumerate(turns[:6], start=1):
    print(f"{number:<6}{name:<7}{time:>6.1f}")

print()
print("=== b. Results ===")
for result in results:
    print(f"{result.run_id}: steps_run = {result.steps_run}, collisions = {result.collisions}")
    print(f"{'car':<6}{'lane':<6}{'movement':<10}{'arrival':>8}{'release':>9}{'exit':>7}")
    for row in result.vehicle_log:
        print(
            f"{row.id:<6}{row.lane:<6}{row.movement:<10}{seconds(row.arrival_time):>8}"
            f"{seconds(released.get((result.run_id, row.id))):>9}{seconds(row.exit_time):>7}"
        )
    print()


print("=== c. yield and StopIteration.value ===")


def loop():
    yield "paused at yield"
    return "result"


turn = loop()
print(next(turn))
try:
    next(turn)
except StopIteration as finished:
    print("finished.value =", finished.value)
```

### Output

```
=== a. First 3 turns of each environment ===
turn  who      time
1     A         0.1
2     B         0.1
3     A         0.2
4     B         0.2
5     A         0.3
6     B         0.3

=== b. Results ===
A: steps_run = 690, collisions = 0
car   lane  movement   arrival  release   exit
A_D1  D     left          20.4     17.4   22.8
A_U1  U     right         20.9     22.8   26.3
A_U2  U     straight      21.1     22.8   28.2
A_D2  D     right         21.8     18.9   24.8
B_R1  R     left          44.3     41.3   46.7

B: steps_run = 690, collisions = 0
car   lane  movement   arrival  release   exit
B_R1  R     straight      15.2     12.3   16.7
B_R2  R     left          18.3     15.3   20.7
A_D2  L     right         52.3     49.3   55.1

=== c. yield and StopIteration.value ===
paused at yield
finished.value = result
```

### Reading the output

- **a. Turns:** A steps, then B, and both read the same time (0.1, 0.2, 0.3). Only A's `step()` moves SUMO.
- **b. Cars:** `B_R1` and `A_D2` are in both tables, because each crosses both intersections: there are 6 cars and 8 rows. Each controller has its own plan, releases and `RunResult`; both ran 690 steps with 0 collisions.
- **b. `arrival` and `release`:** `B_R1` is released at B at 12.3, before its `arrival` of 15.2: a car may be released 3.0 s early (`RELEASE_LEAD_TIME`). At A, `A_U1` and `A_U2` are released at 22.8, when `A_D1`, which conflicts with them, has its `exit`.
- **c. Generator:** the first `next()` runs up to `yield` and receives its value. The second one resumes there and reaches `return`, which raises `StopIteration` with the result in `value`. In `control_steps` the `yield` has no value: it only pauses.

### Why it works (for the oral)

- **A generator:** the loop keeps its variables (`plan_order`, `committed_order`, ...) while it is paused, so two controllers can alternate without threads.
- **A first:** its environment moves the simulation; B's `step()` then reads the same moment.
- **One intersection is unchanged:** `run_controller` is the same loop with a single pair, so every `next()` goes to the same generator and nothing else runs during the pause.
