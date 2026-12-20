# T16 - SumoEnv TraCI wrapper (#32)

## 1. Description

`SumoEnv` (in `src/aim/sumo_env.py`) drives a SUMO simulation from Python through TraCI, and `with SumoEnv(config) as env:` starts SUMO and always closes it. Each `env.step()` advances one time step, gives every new car a fixed free-flow `arrival_time`, records when cars enter and clear junction `J`, and counts queues, collisions and teleports. `waiting_vehicles()` returns the approaching cars as the project's `Vehicle` objects, while `hold_vehicle`, `release_vehicle` and `set_vehicle_speed` control them. The project needs it because FCFS and the GA only work on `Vehicle` objects and never import SUMO: this class is the bridge a controller can use to feed them and apply their passing order, with SUMO failures reported as one error type, `SumoError`.

## 2. Call flow

Main function: `SumoEnv.step()`.

```mermaid
sequenceDiagram
    participant C as caller
    participant S as step
    participant D as _detect_new_vehicles
    participant E as estimate_arrival_time
    participant J as _track_junction
    participant T as SUMO via TraCI

    Note over C,T: start() (run by the with block) has launched SUMO and cached lane lengths and max speeds
    loop until env.is_done()
        C->>S: env.step()
        alt SumoEnv is not running
            S-->>C: raises SumoError
        else FatalTraCIError from any TraCI call below (SUMO died)
            S->>S: close()
            S-->>C: raises SumoError (chained)
        else TraCIException from a call below, except getRoadID
            S-->>C: raises SumoError
        else all TraCI calls succeed
            S->>T: simulationStep() and getTime()
            T-->>S: now
            S->>D: conn, now
            loop lane L, then lane U
                D->>T: getLastStepVehicleIDs(incoming lane)
                T-->>D: car IDs, back to front
                loop each car not stored yet, front of the lane first
                    D->>T: getLanePosition, getMaxSpeed, getLength
                    T-->>D: pos, veh_max_speed, veh_length
                    D->>E: now, pos, lane_length, v_free, previous arrival
                    E-->>D: arrival_time
                    D->>D: store the car
                    opt disable_right_of_way
                        D->>T: setSpeedMode(veh_id, 23)
                    end
                end
            end
            D-->>S: new cars stored
            S->>J: conn, now
            loop each stored car without entry_time or exit_time
                J->>T: getRoadID(veh_id)
                alt TraCIException (car has left the network)
                    T-->>J: TraCIException
                    J->>J: if it had entered J, exit_time = now
                else road known
                    T-->>J: road_id
                    J->>J: first time on :J_... or its out edge, set entry_time and drop the hold
                    J->>T: getLanePosition(veh_id), only on the out edge
                    T-->>J: position
                    J->>J: if position is at least veh_length, set exit_time
                end
            end
            J-->>S: entry and exit times updated
            S->>T: halting cars per lane, collisions, teleports, min expected
            T-->>S: counts
            S->>S: append queue samples, add to the totals
            S-->>C: StepInfo(time, queue_lengths, collisions, teleports, min_expected)
        end
    end
```

Points to know for the oral:
- `step()` is the only method that sets a car's `arrival_time` (once, at first sight), `entry_time` and `exit_time`. The records stay readable after `close()`.
- `start()` raises `SumoError` if already running or on a TraCI startup error, `FileNotFoundError` if the `sumocfg` is missing, and `ValueError` naming `stop_margin` (after closing SUMO) if the margin is not shorter than an incoming lane.
- `close()` does nothing if SUMO is not running. `__exit__` calls it and does not suppress exceptions.
- `hold_vehicle` returns `False` when SUMO refuses the stop, and `release_vehicle` ignores a `TraCIException`.

## 3. Simulation

This is a real SUMO run of `step()`, with the control methods called between steps.

### Input

4 cars on the default network (speed limit 13.89 m/s), default `SumoEnvConfig` (`crossing_time = 2.0`, `stop_margin = 1.0`, `disable_right_of_way = True`).

| Car | Lane | Enters its road at (s) | What the script does |
|---|---|---|---|
| L1 | L | 0.0 | holds it when detected, releases it at t = 22.0 |
| U1 | U | 1.0 | nothing |
| L2 | L | 3.0 | nothing |
| U2 | U | 4.0 | holds it when detected, releases it at the first step with t >= arrival − 3 s |

The times 0.0 to 4.0 are departure times for `write_routes`. They are not the junction `arrival_time` that `SumoEnv` computes.

### Intermediate values

**Set-up (`start()`):** both incoming lanes are 194.4 m long with a speed limit of 13.89 m/s, so a held car stops at 194.4 − 1.0 = 193.4 m.

**Detection** (`arrival = t + (194.4 − pos) / v_free`, shown rounded to 4 decimals). Every car has max speed 13.89 m/s and length 5.0 m, so `v_free = min(13.89, 13.89) = 13.89`, and every car gets speed mode 23.

| Car | Detected at t (s) | `pos` (m) | Previous arrival on its lane | `arrival_time` (s) |
|---|---|---|---|---|
| L1 | 0.1 | 5.1 | none | **13.7285** |
| U1 | 1.1 | 5.1 | none | **14.7285** |
| L2 | 3.1 | 5.1 | 13.7285 (L1) | **16.7285** |
| U2 | 4.1 | 5.1 | 14.7285 (U1) | **17.7285** |

The clamp (`previous + 0.01`) never applies here: each car's own estimate is already later than that of the car ahead.

**After detection:**

| t (s) | What happens | Values |
|---|---|---|
| 0.1, 4.1 | `hold_vehicle` on L1, then on U2 | `setStop(pos=193.4, duration=1000000.0)`, returns `True` |
| 14.8 | U1 is in `J` | road `:J_0`, `entry_time = 14.8` |
| 14.8 | `waiting_vehicles()` | L1, L2, U2 (sorted by arrival) |
| 14.8 | `release_vehicle("U2")` (17.7285 − 3 = 14.7285) | `isStopped` is `False`, so the stop is cancelled with `duration=0.0`, then `setSpeed(-1.0)` |
| 15.3 | L1 halts at its stop | `queue_lengths = {'L': 1, 'U': 0}` |
| 15.9 | U1 clears `J` | 5.07 m on `U_out` (>= 5.0), `exit_time = 15.9` |
| 17.8 | U2 enters `J` | `entry_time = 17.8` |
| 18.9 | U2 clears `J` | 5.07 m, `exit_time = 18.9` |
| 21.3 | L2 halts behind L1 | `queue_lengths = {'L': 2, 'U': 0}` |
| 22.0 | `waiting_vehicles()`, then `release_vehicle("L1")` | L1, L2. `isStopped` is `True`, so `resume`, then `setSpeed(-1.0)` |
| 22.1, 22.3 | the queue empties | L = 1, then 0 |
| 22.9 | L1 enters `J` | road `:J_1`; `hold_vehicle("L1")` now returns `False` |
| 25.1 | L2 enters `J` | `junction_vehicles() = ['L1', 'L2']` |
| 25.6 | L1 clears `J` | 5.12 m on `L_out`, `exit_time = 25.6` |
| 27.0 | L2 clears `J` | 5.84 m, `exit_time = 27.0` |
| 41.1 | all cars have left the network | `is_done()` is `True` |

### Final output

`vehicle_records()` after the `with` block (all `movement='straight'`, `crossing_time=2.0`). The last two columns are computed by the script.

| Car | `arrival_time` | `entry_time` | `exit_time` | entry − arrival (s) | exit − entry (s) |
|---|---|---|---|---|---|
| L1 | 13.7285 | 22.9 | 25.6 | 9.17 | 2.7 |
| U1 | 14.7285 | 14.8 | 15.9 | 0.07 | 1.1 |
| L2 | 16.7285 | 25.1 | 27.0 | 8.37 | 1.9 |
| U2 | 17.7285 | 17.8 | 18.9 | 0.07 | 1.1 |

Also: `queue_records()` holds 822 samples (one per lane per step), `total_collisions = 0`, `total_teleports = 0`, `is_running` is `False`, and calling `step()` now raises `SumoError`.

What to notice:
- L2 was never held but entered 8.37 s after its estimate, because it queued behind L1.
- U2 was released before it stopped and lost no time: like U1, it entered 0.07 s after its estimate, less than one 0.1 s step.
- `crossing_time = 2.0` is the config's default, not a measurement (here `exit - entry` ranges from 1.1 to 2.7 s).
- A car stays in `junction_vehicles()` until it is 5 m into its out edge, so L1 and L2 (same lane) are listed together at 25.1 s.
- No L car and U car were in `J` at the same time. That comes from the script's holds and timing: speed mode 23 leaves priority at `J` to the controller.
- `min_expected` is 2 at the first step although 4 cars are routed: it is SUMO's *minimum* expected number, not the total.
- Not reached by this run, but covered by the tests: the arrival clamp, a hold that SUMO refuses, a car that leaves the network while inside `J`, and a SUMO crash.

### Run it yourself

Run from the repository root, with SUMO and `traci` installed. The script writes the scenario to `learning/scratch/issue-32-net/`. `spy` wraps a real function so that each call is logged. The script reads two private attributes (`env._conn`, `env._lane_max_speeds`) only to show values.

Script `learning/scratch/issue-32.py`:

```python
"""Run SumoEnv (#32) on real SUMO: 4 cars, two of them held and then released."""

import sys
from pathlib import Path

import aim.sumo_env as sumo_env
from aim.model import Vehicle
from aim.sumo_env import SumoEnv, SumoEnvConfig, SumoError, build_sumo_command
from aim.sumo_network import build_network, write_routes, write_sumocfg

sys.stdout.reconfigure(line_buffering=True)  # keep our lines and SUMO's in order
OUT = Path("learning/scratch/issue-32-net")
log: list[str] = []  # what happened since the last "t = ..." header

# For write_routes, arrival_time is the DEPART time: when the car enters its road
CARS = [
    Vehicle("L1", "L", "straight", 0.0, 2.0),
    Vehicle("U1", "U", "straight", 1.0, 2.0),
    Vehicle("L2", "L", "straight", 3.0, 2.0),
    Vehicle("U2", "U", "straight", 4.0, 2.0),
]


def spy(owner, name, prefix=""):
    """Wrap owner.name so that each real call is logged with its answer."""
    real = getattr(owner, name)

    def wrapper(*args, **kwargs):
        result = real(*args, **kwargs)
        shown = [repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()]
        answer = "" if result is None else f" -> {result!r}"
        log.append(f"  {prefix}{name}({', '.join(shown)}){answer}")
        return result

    setattr(owner, name, wrapper)


def flush(now):
    """Print what was logged at time ``now``, if anything."""
    if log:
        print(f"t = {now}", *log, sep="\n")
        log.clear()


net = build_network(OUT)
routes = write_routes(CARS, OUT / "crossing.rou.xml")
config = SumoEnvConfig(sumocfg=write_sumocfg(net, routes, OUT / "crossing.sumocfg"))
# The arguments are (now, pos, lane_length, v_free, previous arrival on the lane)
spy(sumo_env, "estimate_arrival_time")

with SumoEnv(config) as env:
    print("command:", build_sumo_command(config))
    print("lane_lengths:", env.lane_lengths)
    # env._conn and env._lane_max_speeds are private: read here only to show the values
    print("lane max speeds:", env._lane_max_speeds)
    car = env._conn.vehicle
    sent = ("setSpeedMode", "setStop", "isStopped", "resume", "setSpeed")
    for name in ("getMaxSpeed", "getLength", *sent):
        spy(car, name, "TraCI ")

    seen, released, queues, inside = {}, set(), None, []
    for _ in range(2000):
        if env.is_done():
            break
        info = env.step()
        for r in env.vehicle_records():
            old = seen.get(r.id)
            seen[r.id] = r
            if old is None and r.id in ("L1", "U2"):
                log.append(f"hold_vehicle({r.id!r}):")
                log.append(f"  returned {env.hold_vehicle(r.id)}")
            if old is not None and r.entry_time != old.entry_time:
                log.append(f"{r.id}: entry_time = {r.entry_time} (road {car.getRoadID(r.id)!r})")
                if r.id == "L1":
                    log.append(f"hold_vehicle('L1') inside J -> {env.hold_vehicle('L1')}")
            if old is not None and r.exit_time != old.exit_time:
                where = f"road {car.getRoadID(r.id)!r} at {car.getLanePosition(r.id):.2f} m"
                log.append(f"{r.id}: exit_time = {r.exit_time} ({where})")
        if info.queue_lengths != queues:  # show what step() returned when a queue changes
            queues = info.queue_lengths
            log.append(str(info))
        if env.junction_vehicles() != inside:
            inside = env.junction_vehicles()
            log.append(f"junction_vehicles() = {inside}")

        # U2 is released 3 s before its arrival estimate, L1 at a fixed time
        release_at = {"L1": 22.0}
        if "U2" in seen:
            release_at["U2"] = seen["U2"].arrival_time - 3.0
        for veh_id, when in release_at.items():
            if veh_id not in released and info.time >= when:
                waiting = [(v.id, v.arrival_time) for v in env.waiting_vehicles()]
                log.append(f"waiting_vehicles() (id, arrival_time) = {waiting}")
                log.append(f"release_vehicle({veh_id!r}):")
                env.release_vehicle(veh_id)
                released.add(veh_id)
        flush(info.time)
    print(f"done at t = {env.sim_time}")

print("is_running after the with block:", env.is_running)
records = env.vehicle_records()
print("vehicle_records():", *records, sep="\n  ")
print("entry - arrival (s):", {r.id: round(r.entry_time - r.arrival_time, 2) for r in records})
print("exit - entry (s):   ", {r.id: round(r.exit_time - r.entry_time, 2) for r in records})
samples = env.queue_records()
print(f"queue_records(): {len(samples)} samples, the first two are {samples[:2]}")
print("total_collisions:", env.total_collisions, " total_teleports:", env.total_teleports)
try:
    env.step()
except SumoError as error:
    print("step() after close -> SumoError:", error)
```

Command:

```
python learning/scratch/issue-32.py
```

Output (the SUMO path is from Patrick's machine):

```
command: ['C:\\Program Files\\SUMO\\bin\\sumo.EXE', '-c', 'learning\\scratch\\issue-32-net\\crossing.sumocfg', '--no-step-log']
lane_lengths: {'L': 194.4, 'U': 194.4}
lane max speeds: {'L': 13.89, 'U': 13.89}
t = 0.1
  TraCI getMaxSpeed('L1') -> 13.89
  TraCI getLength('L1') -> 5.0
  estimate_arrival_time(0.1, 5.1, 194.4, 13.89, None) -> 13.728509719222462
  TraCI setSpeedMode('L1', 23)
hold_vehicle('L1'):
  TraCI setStop('L1', 'L_in', pos=193.4, laneIndex=0, duration=1000000.0)
  returned True
StepInfo(time=0.1, queue_lengths={'L': 0, 'U': 0}, collisions=0, teleports=0, min_expected=2)
t = 1.1
  TraCI getMaxSpeed('U1') -> 13.89
  TraCI getLength('U1') -> 5.0
  estimate_arrival_time(1.1, 5.1, 194.4, 13.89, None) -> 14.728509719222462
  TraCI setSpeedMode('U1', 23)
t = 3.1
  TraCI getMaxSpeed('L2') -> 13.89
  TraCI getLength('L2') -> 5.0
  estimate_arrival_time(3.1, 5.1, 194.4, 13.89, 13.728509719222462) -> 16.728509719222462
  TraCI setSpeedMode('L2', 23)
t = 4.1
  TraCI getMaxSpeed('U2') -> 13.89
  TraCI getLength('U2') -> 5.0
  estimate_arrival_time(4.1, 5.1, 194.4, 13.89, 14.728509719222462) -> 17.728509719222462
  TraCI setSpeedMode('U2', 23)
hold_vehicle('U2'):
  TraCI setStop('U2', 'U_in', pos=193.4, laneIndex=0, duration=1000000.0)
  returned True
t = 14.8
U1: entry_time = 14.8 (road ':J_0')
junction_vehicles() = ['U1']
waiting_vehicles() (id, arrival_time) = [('L1', 13.728509719222462), ('L2', 16.728509719222462), ('U2', 17.728509719222462)]
release_vehicle('U2'):
  TraCI isStopped('U2') -> False
  TraCI setStop('U2', 'U_in', pos=193.4, laneIndex=0, duration=0.0)
  TraCI setSpeed('U2', -1.0)
t = 15.3
StepInfo(time=15.3, queue_lengths={'L': 1, 'U': 0}, collisions=0, teleports=0, min_expected=4)
t = 15.9
U1: exit_time = 15.9 (road 'U_out' at 5.07 m)
junction_vehicles() = []
t = 17.8
U2: entry_time = 17.8 (road ':J_0')
junction_vehicles() = ['U2']
t = 18.9
U2: exit_time = 18.9 (road 'U_out' at 5.07 m)
junction_vehicles() = []
t = 21.3
StepInfo(time=21.3, queue_lengths={'L': 2, 'U': 0}, collisions=0, teleports=0, min_expected=4)
t = 22.0
waiting_vehicles() (id, arrival_time) = [('L1', 13.728509719222462), ('L2', 16.728509719222462)]
release_vehicle('L1'):
  TraCI isStopped('L1') -> True
  TraCI resume('L1')
  TraCI setSpeed('L1', -1.0)
t = 22.1
StepInfo(time=22.1, queue_lengths={'L': 1, 'U': 0}, collisions=0, teleports=0, min_expected=4)
t = 22.3
StepInfo(time=22.3, queue_lengths={'L': 0, 'U': 0}, collisions=0, teleports=0, min_expected=4)
t = 22.9
L1: entry_time = 22.9 (road ':J_1')
hold_vehicle('L1') inside J -> False
junction_vehicles() = ['L1']
t = 25.1
L2: entry_time = 25.1 (road ':J_1')
junction_vehicles() = ['L1', 'L2']
t = 25.6
L1: exit_time = 25.6 (road 'L_out' at 5.12 m)
junction_vehicles() = ['L2']
t = 27.0
L2: exit_time = 27.0 (road 'L_out' at 5.84 m)
junction_vehicles() = []
done at t = 41.1
is_running after the with block: False
vehicle_records():
  VehicleRecord(id='L1', lane='L', movement='straight', arrival_time=13.728509719222462, crossing_time=2.0, entry_time=22.9, exit_time=25.6)
  VehicleRecord(id='U1', lane='U', movement='straight', arrival_time=14.728509719222462, crossing_time=2.0, entry_time=14.8, exit_time=15.9)
  VehicleRecord(id='L2', lane='L', movement='straight', arrival_time=16.728509719222462, crossing_time=2.0, entry_time=25.1, exit_time=27.0)
  VehicleRecord(id='U2', lane='U', movement='straight', arrival_time=17.728509719222462, crossing_time=2.0, entry_time=17.8, exit_time=18.9)
entry - arrival (s): {'L1': 9.17, 'U1': 0.07, 'L2': 8.37, 'U2': 0.07}
exit - entry (s):    {'L1': 2.7, 'U1': 1.1, 'L2': 1.9, 'U2': 1.1}
queue_records(): 822 samples, the first two are [(0.1, 'L', 0), (0.1, 'U', 0)]
total_collisions: 0  total_teleports: 0
step() after close -> SumoError: SumoEnv is not running: call start() first
```
