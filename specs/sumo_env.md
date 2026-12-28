# SUMO environment: TraCI wrapper

Wraps a running SUMO simulation through TraCI: starts and stops SUMO cleanly,
steps the simulation, reads approaching cars as `Vehicle` objects, applies
hold/release/speed commands, and collects the raw per-vehicle and per-step data
required by [kpis.md](kpis.md). Covers Stage 2 (two-way roads: 4 lanes and turns,
`two_way=True`) and Stage 1 (one-way roads, straight only, `two_way=False`, the
default). Stage 3 (two intersections) is in
[its own section](#two-intersections-stage-3). Builds on [model.md](model.md),
[fitness.md](fitness.md), [kpis.md](kpis.md) and
[sumo_network.md](sumo_network.md).

All code lives in `src/aim/sumo_env.py`, which is the **only** module in
`src/aim/` allowed to import `traci` (see `CLAUDE.md`).

## Constants and errors
In `src/aim/sumo_env.py`:

- `SPEED_MODE_V2I: int = 23` (`0b10111`: keeps safe car-following speed, max
  acceleration, max deceleration and red-light checks; disables bit 3 = `8`,
  SUMO's static junction right-of-way, so the V2I controller owns priority at
  `J`).
- `DEFAULT_CROSSING_TIME: float = 2.0` (s; placeholder until calibrated in
  `calibration.md`).
- `STOP_MARGIN: float = 1.0` (m before the end of an incoming lane where held
  cars stop).
- `HOLD_DURATION: float = 1e6` (s; duration passed to `setStop` until
  `release_vehicle` cancels or resumes it).
- `ARRIVAL_STEP: float = 0.01` (s; minimum gap between the arrival estimates
  of consecutive cars of a lane, the same convention as the instance
  generator).
- `CAR_SPACE: float = 7.5` (m of road taken by a stopped car: 5 m plus a 2.5 m
  gap; stage 3 only).
- `class SumoError(RuntimeError)`: raised for any SUMO/TraCI failure (crash,
  unexpected disconnect, invalid lifecycle call), so callers never import
  `traci.exceptions`.

`INCOMING_EDGES`, `EXIT_EDGES` and `JUNCTION_ID` are imported from
`src/aim/sumo_network.py` ([sumo_network.md](sumo_network.md#public-constants)).
Lane IDs follow SUMO's `<edge_id>_0` convention (single lane per edge).

**The run's lanes:** below, `lanes` means `LANES` when `config.two_way` is `True`
and `STAGE1_LANES` when it is `False`.

**Exit edge names:** `X_out` is the road that lane `X` takes when it goes
**straight**, not the road on side `X`. For example `D_out` leaves towards the
north, because cars of lane `D` come from the south. So a car of lane `L` with the
route `("L_in", "D_out")` turns left. Never deduce this from the names: use
`EXIT_EDGES[(lane, movement)]`.

## Data structures
All three are frozen dataclasses in `src/aim/sumo_env.py`. An invalid field in
`SumoEnvConfig` raises `ValueError` naming the field (in `__post_init__`).

### `SumoEnvConfig`
| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `sumocfg` | `Path` | *(required)* | path to the `.sumocfg` file | non-empty path (if `str`, converted to `Path` or rejected if empty) |
| `gui` | `bool` | `False` | launch `sumo-gui` instead of `sumo` | bool |
| `step_length` | `float \| None` | `None` | override `.sumocfg` `--step-length` (s); `None` uses `.sumocfg` | `None`, or finite and `> 0` |
| `control_zone_length` | `float \| None` | `None` | distance upstream of the stop line (m) within which `waiting_vehicles()` returns cars; `None` = whole incoming lane | `None`, or finite and `> 0` |
| `crossing_time` | `float` | `DEFAULT_CROSSING_TIME` (`2.0`) | `Vehicle.crossing_time` assigned to detected cars (s) | finite and `> 0` |
| `stop_margin` | `float` | `STOP_MARGIN` (`1.0`) | distance before the end of the incoming lane where held cars stop (m) | finite and `>= 0` |
| `disable_right_of_way` | `bool` | `True` | apply `SPEED_MODE_V2I` (`23`) to every detected car; set `False` for uncontrolled / traffic-light baselines | bool |
| `seed` | `int \| None` | `None` | passed to SUMO via `--seed` if not `None` | `None` or `int` |
| `extra_args` | `tuple[str, ...]` | `()` | additional CLI arguments appended to the SUMO command | tuple of `str` |
| `two_way` | `bool` | `False` | `True` for a two-way network (4 lanes, turns), `False` for the Stage-1 one-way network | bool |

`two_way` must be the value the scenario was built with (`NetworkConfig.two_way`):
`SumoEnv` only receives files, so it cannot choose it. With `two_way=False` on a
two-way network, the cars of lanes `R` and `D` would not be detected or controlled.

### `VehicleRecord`
Raw per-vehicle observation for [kpis.md](kpis.md#raw-data-sumo-must-log):

| Field | Type | Meaning |
|---|---|---|
| `id` | `str` | vehicle ID |
| `lane` | `str` | lane label, one of the run's lanes |
| `movement` | `str` | one of `MOVEMENTS`, read from the car's route; always `"straight"` when `two_way` is `False` |
| `arrival_time` | `float` | frozen free-flow junction arrival estimate (s) |
| `crossing_time` | `float` | value given to the optimizer (s) |
| `entry_time` | `float \| None` | simulation time when the car entered junction `J` (s); `None` if not entered yet |
| `exit_time` | `float \| None` | simulation time when the car's rear bumper cleared junction `J` (s); `None` if not exited yet |

### `StepInfo`
Returned by each call to `SumoEnv.step()`:

| Field | Type | Meaning |
|---|---|---|
| `time` | `float` | simulation time after the step (s) |
| `queue_lengths` | `dict[str, int]` | halted cars (speed `< 0.1 m/s`) for each of the run's lanes, from `lane.getLastStepHaltingNumber` |
| `collisions` | `int` | collision events during this step (`len(simulation.getCollisions())`) |
| `teleports` | `int` | cars that started teleporting during this step (`simulation.getStartingTeleportNumber()`) |
| `min_expected` | `int` | `simulation.getMinExpectedNumber()` (`0` means all vehicles have left the network) |

## Helper functions
Pure functions in `src/aim/sumo_env.py` (testable without SUMO installed):

### `find_sumo`
`find_sumo(gui: bool = False) -> Path`
- Looks up `"sumo-gui"` if `gui` else `"sumo"` on `PATH` (`shutil.which`),
  then in `$SUMO_HOME/bin`.
- Raises `FileNotFoundError` with a clear message if not found.

### `build_sumo_command`
`build_sumo_command(config: SumoEnvConfig, binary: str | Path | None = None) -> list[str]`
- Resolves `binary` with `find_sumo(config.gui)` if `None`.
- Returns `[str(binary), "-c", str(config.sumocfg), "--no-step-log"]`, followed
  by:
  - `"--step-length", str(config.step_length)` when `config.step_length is not None`;
  - `"--seed", str(config.seed)` when `config.seed is not None`;
  - all items of `config.extra_args`.

### `estimate_arrival_time`
`estimate_arrival_time(sim_time: float, lane_position: float, lane_length: float, free_flow_speed: float, prev_arrival_time: float | None = None, turn_speed: float | None = None, decel: float | None = None) -> float`
- Computes `remaining = max(0.0, lane_length - lane_position)` and
  `raw = sim_time + remaining / free_flow_speed`.
- If `turn_speed is not None`, adds the time lost braking for the turn:
  `u = min(free_flow_speed, turn_speed)`, then
  `raw += (free_flow_speed - u) ** 2 / (2 * decel * free_flow_speed)`.
  Without the `min`, a car slower than the turn speed would get a delay although it
  does not brake.
- If `prev_arrival_time is not None`, returns
  `max(raw, prev_arrival_time + ARRIVAL_STEP)`: arrival times are strictly
  increasing along a lane. This guarantees the no-overtaking rule of
  [model.md](model.md#lane-order) and avoids equal arrival times, which
  `lane_queues` would break by `id` as strings (`"L10"` before `"L9"`).
- Rules: all numeric inputs must be finite; `sim_time >= 0`,
  `lane_position >= 0`, `lane_length > 0`, `free_flow_speed > 0`, and
  `prev_arrival_time >= 0` (when not `None`); otherwise `ValueError` naming the
  parameter. `turn_speed` and `decel` must be `> 0` when not `None`, and `decel`
  must be given when `turn_speed` is (otherwise `ValueError` naming `decel`).

**Why a turning car arrives later:** SUMO limits the speed inside each turn, so the
car brakes just before the junction even when it is alone. `arrival_time` is the
free-flow entry time ([kpis.md](kpis.md#per-vehicle-measures)), so it must include
this braking; otherwise every turning car would show a waiting time that no passing
order can remove. With `v = free_flow_speed`, `u` the speed at the junction and
`b = decel`:

| Step | Formula | Left turn: `v = 13.89`, `u = 8.0`, `b = 4.5` |
|---|---|---|
| time to brake | `(v - u) / b` | 1.309 s |
| distance while braking (average speed x time) | `(v + u) / 2 * (v - u) / b` | 14.3 m |
| time for that distance at full speed | distance `/ v` | 1.031 s |
| delay = first time - third time | `(v - u) ** 2 / (2 * b * v)` | 0.278 s |

A right turn (`u = 6.51`) gives 0.436 s, and a car going straight (`u = v`) 0 s. It
assumes that the car is at full speed when it starts to brake, and brakes at a
constant `b`, as late as possible.

Checked in SUMO with cars alone on the road (step 0.1 s; road limits 8.33, 13.89 and
19.44 m/s; `decel` 3.0, 4.5 and 6.0; one car type limited to 5 m/s): every car
entered `J` between 0.00 and 0.13 s after this estimate. Without the delay, at
13.89 m/s, left turns entered 0.30 to 0.39 s late and right turns 0.47 to 0.55 s.

## `SumoEnv`
In `src/aim/sumo_env.py`:

`SumoEnv(config: SumoEnvConfig, prefix: str = "", main: SumoEnv | None = None)`

`prefix` and `main` are only for [two intersections](#two-intersections-stage-3).

Supports the context manager protocol (`with SumoEnv(config) as env:`), which
calls `start()` on entry and always calls `close()` on exit without suppressing
exceptions.

### Lifecycle
- `start() -> None`:
  1. If already running, raises `SumoError`.
  2. Checks `config.sumocfg.is_file()`; if missing, raises `FileNotFoundError`.
  3. Imports `traci` lazily (adding `$SUMO_HOME/tools` to `sys.path` if needed;
     raises `ImportError` with an install hint if still unavailable).
  4. Starts SUMO with `traci.start(build_sumo_command(config), label=label)`
     using a unique per-instance `label`, and stores `conn = traci.getConnection(label)`.
  5. Queries and caches incoming lane lengths (`conn.lane.getLength(f"{edge}_0")`)
     and max speeds (`conn.lane.getMaxSpeed(f"{edge}_0")`) for each of the run's
     `lanes`. Validates `config.stop_margin < lane_length` for every incoming
     lane (otherwise closes SUMO and raises `ValueError` naming `stop_margin`).
  6. If `config.two_way`, caches `turn_speed[(lane, movement)]`, the speed limit SUMO
     gives each manoeuvre inside `J`. For each `link` of
     `conn.lane.getLinks(f"{INCOMING_EDGES[lane]}_0")`:
     - `link[0]` is the exit lane (e.g. `"D_out_0"`): the movement is the one for
       which `f"{EXIT_EDGES[(lane, movement)]}_0" == link[0]`;
     - `link[4]` is the lane inside the junction (e.g. `":J_11_0"`):
       `turn_speed[(lane, movement)] = conn.lane.getMaxSpeed(link[4])`.

     All 12 pairs must be found; otherwise closes SUMO and raises `SumoError` saying
     that the network is not two-way. The values are never hardcoded: they depend on
     the shape of the junction (with the default network: 8.00 m/s for left turns,
     6.51 for right turns, 13.89 straight).
  7. Resets internal tracking state (vehicle records, held set, queue history,
     cumulative `total_collisions` and `total_teleports`).
  8. If any TraCI error occurs during startup (including `two_way=True` on a one-way
     network, which has no `R_in`), closes the connection cleanly and raises
     `SumoError`.
- `close() -> None`:
  - Idempotent: does nothing if not running.
  - Closes `conn.close()` in a `try / finally`, ignoring `FatalTraCIError` if
    SUMO has already terminated, and always marks the environment stopped.
- Properties:
  - `is_running -> bool`
  - `sim_time -> float` (current simulation time in seconds; raises `SumoError`
    if not running)
  - `lane_lengths -> dict[str, float]` (copy of cached incoming lane lengths;
    raises `SumoError` if not running)
  - `total_collisions -> int`
  - `total_teleports -> int`

### Stepping and tracking
- `step() -> StepInfo`:
  1. Requires `is_running` (else `SumoError`).
  2. Advances SUMO by one step via `conn.simulationStep()`. If
     `FatalTraCIError` is raised (SUMO crashed or closed unexpectedly), calls
     `close()` and raises `SumoError` chained to the original exception.
  3. Reads `t = conn.simulation.getTime()`.
  4. **Detect new approaching vehicles:** for each `lane` in `lanes`, reads
     `conn.lane.getLastStepVehicleIDs(f"{INCOMING_EDGES[lane]}_0")` in
     **reversed** order (front-to-back, closest to the junction first). For each
     `veh_id` not yet recorded:
     - reads `pos = conn.vehicle.getLanePosition(veh_id)`,
       `veh_max_speed = conn.vehicle.getMaxSpeed(veh_id)`, and
       `veh_length = conn.vehicle.getLength(veh_id)`;
     - finds its `movement`. If `config.two_way`: the one for which
       `EXIT_EDGES[(lane, movement)]` is the edge that follows `INCOMING_EDGES[lane]`
       in its route, `conn.vehicle.getRoute(veh_id)`; if there is none, raises
       `SumoError` naming the car and its route. Otherwise `"straight"`, without
       reading the route;
     - computes `v_free = min(lane_max_speed[lane], veh_max_speed)` (exact because
       every car has `speedDev = 0`, see
       [sumo_network.md](sumo_network.md#vehicletypeconfig); a car's own speed
       factor is not used yet);
     - computes `arrival_time = estimate_arrival_time(t, pos, lane_length[lane], v_free, last_arrival_on_lane[lane])`,
       adding `turn_speed=turn_speed[(lane, movement)]` and
       `decel=conn.vehicle.getDecel(veh_id)` if `config.two_way`, and updates
       `last_arrival_on_lane[lane] = arrival_time`;
     - stores the vehicle's `movement`, its frozen `arrival_time`,
       `crossing_time = config.crossing_time` (the same for every movement),
       `veh_length`, `entry_time = None`, `exit_time = None`;
     - if `config.disable_right_of_way` is `True`, calls
       `conn.vehicle.setSpeedMode(veh_id, SPEED_MODE_V2I)`.
  5. **Track junction entry and exit:** for every recorded vehicle with
     `entry_time is None` or `exit_time is None`, with
     `exit_edge = EXIT_EDGES[(lane, movement)]`:
     - reads `road_id = conn.vehicle.getRoadID(veh_id)` (if `TraCIException`,
       the vehicle has already left the network: if `entry_time is not None` and
       `exit_time is None`, sets `exit_time = t`, then skips);
     - **entry:** if `entry_time is None` and
       (`road_id.startswith(f":{JUNCTION_ID}_")` or
       `road_id == exit_edge`): sets `entry_time = t` and removes
       `veh_id` from the held set;
     - **exit:** if `exit_time is None` and `road_id == exit_edge`
       and `conn.vehicle.getLanePosition(veh_id) >= veh_length`: sets
       `exit_time = t` (rear bumper has cleared the junction).

     The exit edge depends on the movement: looking for a turning car on the straight
     exit of its lane would keep it "inside `J`" until it leaves the network, and the
     controller would keep the conflicting cars waiting.
  6. **Sample queues and safety counters:**
     - `queue_lengths = {lane: conn.lane.getLastStepHaltingNumber(f"{INCOMING_EDGES[lane]}_0") for lane in lanes}`;
     - appends `(t, lane, queue_lengths[lane])` to the queue log for each lane;
     - `step_collisions = len(conn.simulation.getCollisions())` and
       `step_teleports = conn.simulation.getStartingTeleportNumber()`;
     - increments `total_collisions` and `total_teleports`.
  7. Returns `StepInfo(time=t, queue_lengths=queue_lengths, collisions=step_collisions, teleports=step_teleports, min_expected=conn.simulation.getMinExpectedNumber())`.
- `is_done() -> bool`:
  - Requires `is_running` (else `SumoError`).
  - Returns `conn.simulation.getMinExpectedNumber() == 0`.

### Reading vehicles
- `waiting_vehicles() -> list[Vehicle]`:
  - Requires `is_running` (else `SumoError`).
  - Inspects each of the run's `lanes` and returns a `Vehicle` for every car
    currently on `INCOMING_EDGES[lane]` that has not entered junction `J` yet
    (`entry_time is None`) and, if `config.control_zone_length is not None`,
    satisfies `lane_length[lane] - lane_position <= config.control_zone_length`.
  - Uses each vehicle's `movement`, frozen `arrival_time` and `crossing_time` from
    its tracked record.
  - Returns the list sorted by `(v.arrival_time, v.id)`.
- `junction_vehicles() -> list[str]`:
  - Requires `is_running` (else `SumoError`).
  - Returns the sorted list of vehicle IDs currently inside junction `J`
    (recorded vehicles with `entry_time is not None` and `exit_time is None`).

### Controlling vehicles
- `hold_vehicle(veh_id: str) -> bool`:
  1. Requires `is_running` (else `SumoError`).
  2. If `veh_id` is already held, returns `True` (idempotent).
  3. Checks that `veh_id` is recorded and currently on `INCOMING_EDGES[lane]`;
     if not, returns `False`.
  4. Computes `stop_pos = lane_lengths[lane] - config.stop_margin` and calls
     `conn.vehicle.setStop(veh_id, INCOMING_EDGES[lane], pos=stop_pos, laneIndex=0, duration=HOLD_DURATION)`.
  5. If SUMO raises `TraCIException` (e.g. the car is already too close to
     brake cleanly before `stop_pos`), logs at debug level and returns `False`.
  6. Marks `veh_id` as held and returns `True`.
- `release_vehicle(veh_id: str) -> None`:
  1. Requires `is_running` (else `SumoError`).
  2. If `veh_id` is not recorded or no longer on `INCOMING_EDGES[lane]`, removes
     it from the held set and returns.
  3. If `veh_id` is held:
     - if `conn.vehicle.isStopped(veh_id)`: calls `conn.vehicle.resume(veh_id)`;
     - else: cancels the upcoming stop with
       `conn.vehicle.setStop(veh_id, INCOMING_EDGES[lane], pos=stop_pos, laneIndex=0, duration=0.0)`;
     - removes `veh_id` from the held set.
  4. Calls `conn.vehicle.setSpeed(veh_id, -1.0)` so SUMO's car-following model
     resumes full speed control.
  5. Ignores benign `TraCIException` if the vehicle has just left the incoming
     edge (logged at debug level).
- `set_vehicle_speed(veh_id: str, speed: float) -> None`:
  1. Requires `is_running` (else `SumoError`).
  2. `speed` must be finite and either `>= 0.0` or `== -1.0` (release speed
     override); otherwise raises `ValueError` naming `speed`.
  3. Calls `conn.vehicle.setSpeed(veh_id, speed)` (wraps `TraCIException` in
     `SumoError`).

### Raw KPI observations
- `vehicle_records() -> list[VehicleRecord]`:
  Returns all recorded vehicles sorted by `(r.arrival_time, r.id)`. Safe to
  call both while running and after `close()`.
- `queue_records() -> list[tuple[float, str, int]]`:
  Returns a copy of all `(time, lane, queue_length)` samples collected across
  steps. Safe to call both while running and after `close()`.

## Two intersections (stage 3)
> **Stage 3 only.** Do not code this section unless your ticket is about two intersections
> (T53 to T58).

On the network of [two_intersection_network.md](two_intersection_network.md), there
is one `SumoEnv` per intersection, and both share one simulation:

```python
with SumoEnv(config, prefix="A_") as env_a, SumoEnv(config, prefix="B_", main=env_a) as env_b:
```

With the default values (`prefix=""`, `main=None`), `SumoEnv` works exactly as
described above.

### `prefix`: its own half
The prefix is added to every name of `INCOMING_EDGES` and `EXIT_EDGES`, and to
`JUNCTION_ID`: with `"A_"`, lane `L` is `A_L_in` and the junction is `A_J`. Lanes
and movements keep their names, so the rest of the code does not see the prefix.

- `prefix` must be `""` or one of `PREFIXES`, otherwise `ValueError` naming
  `prefix`.
- With a prefix, `config.two_way` must be `True`, otherwise `ValueError` naming
  `two_way`.

### `main`: one simulation for both
`main` is the `SumoEnv` whose simulation is used. It changes three functions:

| Function | `main=None` (A) | `main=env_a` (B) |
|---|---|---|
| `start()` | launches SUMO | uses the connection of `main`; `SumoError` if `main` is not running |
| `step()` | moves SUMO by one step, then reads its half | only reads its half |
| `close()` | closes SUMO | only marks itself as stopped |

- **A steps first, then B**, at every step. So both read the same moment.
- If `start()` fails for B, it raises the usual error, and A closes SUMO when the
  `with` block ends, which is immediately.
- `is_done()`, `sim_time`, the collisions and the teleports are those of the whole
  simulation, so they are the same for A and B.

### Cars coming from the other intersection
One lane of each half receives them: `L` for B (from `A_L_out`) and `R` for A (from
`B_R_out`). For this lane, `SumoEnv` also watches the edge **before** its incoming
edge, found with `CONNECTIONS`:

- **Detection:** a car is recorded as soon as it is on the edge before, so its
  `arrival_time` counts any queue on the connecting road. The estimate uses
  `lane_length` = the length of the edge before + the length of the incoming edge.
  The cars of the incoming edge are read first: they are closer to the junction.
- **Queue:** `queue_lengths` counts the halted cars of both edges.
- **No change** for `waiting_vehicles`, `hold_vehicle` and `release_vehicle`: they only
  use the incoming edge. So the controller sees the car once it is past `M`.

A car that turned or stopped at the first intersection is still accelerating when it
leaves it. So even alone, it shows a small wait at the second one (median 0.6 s in a
test with light traffic).

### `has_room`: is the connecting road full?
`has_room(vehicle: Vehicle, released: list[Vehicle]) -> bool`

Tells the controller if `vehicle` can be released without overfilling the connecting
road. `released` are the cars already released that have not left this intersection yet.

1. Requires `is_running` (else `SumoError`).
2. If the exit edge of `vehicle` is not in `CONNECTIONS`, returns `True`: the car
   does not go to the other intersection. So without a prefix, it is always `True`.
3. Counts the cars on the connecting road in that direction
   (`conn.lane.getLastStepVehicleNumber`), plus the cars of `released` that have the same
   exit edge. The road has three lanes: the one of the exit edge, the very short one inside
   `M`, and the one of the next edge. `start()` finds the lane inside `M` with
   `conn.lane.getLinks`, as it does for the turns. Without it, a car exactly on `M` is
   missed and one car too many is released.
4. Returns `True` if this count is below the limit,
   `int(length of the two edges / CAR_SPACE)`, computed once in `start()`: 51 cars for
   400 m, 11 for 100 m.

A car that is just leaving the intersection may be counted twice for a moment. This is
on the safe side.

### Worked example
The trips of `generate_trips(6, seed=0)` on the 400 m network, driven by SUMO's own
rules (`disable_right_of_way=False`, no controller). `B_R1` crosses both
intersections, and its route is `B_R_in`, `B_R_out`, `A_R_in`, `A_U_out`:

| `SumoEnv` | First seen | `lane`, `movement` | `arrival_time` | `entry_time` | `exit_time` |
|---|---|---|---|---|---|
| B | 1.7 s, on `B_R_in` | `R`, `straight` | 15.21 s | 16.0 s | 17.9 s |
| A | 17.5 s, on `B_R_out` | `R`, `left` | 45.49 s | 46.1 s | 48.5 s |

A records 5 cars (`A_D1`, `A_U1`, `A_U2`, `A_D2`, `B_R1`) and B records 3 (`B_R1`,
`B_R2`, `A_D2`).

## Worked example (Stage 1)
Suppose a test network has `lane_length = 195.0` m, `max_speed = 10.0` m/s,
`vehicle_length = 5.0` m, `crossing_time = 2.0` s and `step_length = 0.1` s:

| Step `t` (s) | Event in SUMO | Result in `SumoEnv` |
|---|---|---|
| `0.5` | `L1` first seen on `L_in_0` at `pos = 5.0` m | `arrival_time = 0.5 + (195.0 - 5.0) / 10.0 = 19.5` s (frozen) |
| `1.1` | `U1` first seen on `U_in_0` at `pos = 5.0` m | `arrival_time = 1.1 + (195.0 - 5.0) / 10.0 = 20.1` s (frozen) |
| `1.5` | `L2` first seen behind `L1` with raw estimate `19.0` s | clamped to `max(19.0, 19.5 + 0.01) = 19.51` s (strictly after `L1`) |
| `22.0` | `L1` is held and stopped at `pos = 194.0` m (`speed = 0.0`) | `waiting_vehicles()` still reports `L1` with `arrival_time = 19.5` s (does **not** include waiting); `queue_lengths["L"] >= 1` |
| `23.0` | After `release_vehicle("L1")`, `L1` enters `:J_0` | `entry_time = 23.0` s (`waiting_time = 23.0 - 19.5 = 3.5` s); `L1` moves from `waiting_vehicles()` to `junction_vehicles()` |
| `24.4` | `L1` reaches `L_out` with `pos = 5.2 >= 5.0` m | `exit_time = 24.4` s (`passing_time = 24.4 - 23.0 = 1.4` s); `L1` leaves `junction_vehicles()` |

## Worked example (Stage 2)
The same test network with `two_way=True`, a turn speed of `6.0` m/s for `L` left and
`decel = 4.5` m/s², so a delay of `(10 - 6)² / (2 * 4.5 * 10) = 0.178` s:

| Step `t` (s) | Event in SUMO | Result in `SumoEnv` |
|---|---|---|
| `0.5` | `L1` first seen on `L_in_0` at `pos = 5.0` m, route `("L_in", "D_out")` | `movement = "left"`, `arrival_time = 0.5 + 19.0 + 0.178 = 19.678` s |
| `1.5` | `L2` first seen behind `L1` with raw estimate `19.0` s, route `("L_in", "L_out")` | `movement = "straight"`, no delay, clamped to `19.678 + 0.01 = 19.688` s |
| `19.7` | `L1`, alone at the junction, enters `:J_11_0` | `entry_time = 19.7` s (`waiting_time = 0.022` s; without the delay it would show `0.2` s) |
| `22.0` | `L1` is on `D_out` with `pos = 5.3 >= 5.0` m | `exit_time = 22.0` s; it is never looked for on `L_out` |

## Properties (useful for tests)
Without SUMO installed (pure functions and mocked TraCI):
- `estimate_arrival_time` never returns a value smaller than `sim_time`, and
  always returns at least `prev_arrival_time + ARRIVAL_STEP` when
  `prev_arrival_time` is given; invalid inputs raise `ValueError` naming the
  parameter.
- `turn_speed >= free_flow_speed` gives the same estimate as `turn_speed = None`; a
  lower `turn_speed` or a lower `decel` never gives an earlier estimate.
- With mocked TraCI and `two_way=True`, each of the 12 routes gives the right
  `movement`, in `waiting_vehicles()` and in `vehicle_records()`, and the car gets
  its `exit_time` on `EXIT_EDGES[(lane, movement)]`.
- With `two_way=False`, `getLinks`, `getRoute` and `getDecel` are never called and
  every result is the same as before this update.
- `build_sumo_command` includes `"-c"`, `str(config.sumocfg)`, `"--no-step-log"`,
  and only adds `"--step-length"` / `"--seed"` when not `None`.
- Invalid `SumoEnvConfig` values raise `ValueError` naming the field.
- Calling `step()`, `waiting_vehicles()`, `hold_vehicle()`, `release_vehicle()`
  or `set_vehicle_speed()` before `start()` or after `close()` raises
  `SumoError`.
- `close()` is idempotent and still cleans up after a simulated
  `FatalTraCIError` during `step()`.
- `waiting_vehicles()` always returns valid `Vehicle` objects whose
  `arrival_time` values are frozen across steps and strictly increasing along
  each lane (satisfying [model.md](model.md#lane-order)).

With SUMO installed (`@pytest.mark.sumo`):
- Starting a scenario built by [sumo_network.md](sumo_network.md) with
  `with SumoEnv(config) as env:` and stepping until `env.is_done()` exits
  cleanly with `env.is_running is False` after the `with` block.
- Every vehicle in the route file appears in `env.vehicle_records()` with
  `0 <= arrival_time <= entry_time < exit_time` (within floating-point
  tolerance) and `total_collisions == 0`, `total_teleports == 0` when
  `disable_right_of_way=False`.
- Calling `hold_vehicle(veh_id)` stops the car before the stop line
  (`queue_lengths[lane] >= 1` while held); calling `release_vehicle(veh_id)`
  lets it cross and record `entry_time` and `exit_time`.
- **Release while approaching** (the controller's main path, which cancels the
  upcoming stop), Stage 1: on a scenario with `speed_dev = 0`, a car held on detection
  and released at the first step with `t >= arrival_time - 3.0`, with no other
  car in its way, never brakes (its speed stays `>= 0.9 * v_free` until it
  enters `J`) and gets `arrival_time <= entry_time <= arrival_time + step_length`
  (within floating-point tolerance). Checked on both lanes (`L` and `U`). This
  also checks the free-flow arrival estimate.
- **The same with `two_way=True`:** one car per manoeuvre (12 cars, 20 s apart so that
  none is in another's way), each held on detection and released at the first step
  with `t >= arrival_time - 3.0`. Every record has the right `movement`; the speed
  before `J` stays `>= 0.9 * min(v_free, turn_speed)`; and
  `arrival_time <= entry_time <= arrival_time + 2 * step_length` (two steps, because
  SUMO brakes in steps and not smoothly). Checked with road and car speed limits of
  `13.89` m/s and at least one other value, e.g. `19.44`, so that the braking delay
  is not only tested on the default network.

Two intersections (`@pytest.mark.sumo`):
- The stage-3 worked example above: the right cars, lanes and movements in A and in B,
  and `B_R1` waits less than 1 s at each one.
- On the 100 m network, before any car has entered: `has_room` is `True` for an `L`
  straight car of A with 10 released cars like it, `False` with 11, and always `True`
  for an `L` left car.

## Storage and dependencies
- `traci` is imported lazily inside `src/aim/sumo_env.py` (never at package
  import time by optimizers). It supports both the PyPI `traci` package (to be
  added to `requirements.txt` before ticket 2) and `$SUMO_HOME/tools`.
- `SumoEnv` writes no files on disk; persisting raw logs to `sumo_output/` is
  handled by `controller.md`.

## Suggested tickets
The Stage-1 module already exists. For Stage 2:
1. Two-way `SumoEnv`: `SumoEnvConfig.two_way`, the braking delay in
   `estimate_arrival_time`, the turn speeds read in `start()`, the movement read at
   detection, and the exit edge by movement.
   Files: `src/aim/sumo_env.py`, `tests/test_sumo_env.py`.
   Spec: `specs/sumo_env.md`.
   Depends on: the Stage-2 model and the two-way network of
   [sumo_network.md](sumo_network.md) (`EXIT_EDGES`, `two_way`).
   Every existing test keeps passing unchanged, except three asserts:
   - `test_sumo_env_reads_stage1_lanes_from_model`: the module now also has `LANES`;
   - `test_constants_error_and_frozen_dataclasses_match_spec`: the fields of
     `SumoEnvConfig` end with `("two_way", False)`;
   - `test_config_accepts_boundary_values_unchanged`: the expected tuple ends with
     `False`.

For Stage 3:
2. One half of the two-intersection network: `prefix`, `main`, the cars coming from the
   other intersection, `has_room`.
   Files: `src/aim/sumo_env.py`, `tests/test_two_intersection_network.py` (all the
   stage-3 tests go in this file, not in `tests/test_sumo_env.py`).
   Depends on: the ticket of
   [two_intersection_network.md](two_intersection_network.md#suggested-ticket).
   Every existing test keeps passing unchanged.

## Not in this spec
- Building `.net.xml`, `.rou.xml` and `.sumocfg`:
  [sumo_network.md](sumo_network.md).
- Calling FCFS / GA / brute force on snapshots, enforcing a passing order, and
  writing the vehicle/queue/decision/run log files to `sumo_output/`:
  `controller.md`.
- Releasing compatible cars together: Stage-2 update of
  [controller.md](controller.md). `hold_vehicle`, `release_vehicle` and
  `SPEED_MODE_V2I` do not change for it: in SUMO, the two cars of each of the 24
  compatible pairs, released together, crossed without collision and without slowing
  each other.
- Passing `two_way` from `run_one` and the command line: Stage-2 update of
  [run.md](run.md).
- Taking turns between the two controllers, and what they do when `has_room` is
  `False`: [controller.md](controller.md).
- Calibrating `crossing_time` and `switch_time` from SUMO runs, and whether turning
  cars need their own `crossing_time`: `calibration.md`.
- Fixed-time / actuated traffic-light baseline: `baseline_lights.md`.
- Computing per-run and per-experiment statistics from logs: `experiments.md`.
- Mixed speeds and each car's own speed factor (`vehicle.getSpeedFactor`) in
  the arrival estimate: later phase (needs `speed_dev > 0` in
  [sumo_network.md](sumo_network.md)).
