# SUMO environment: TraCI wrapper

Wraps a running SUMO simulation through TraCI: starts and stops SUMO cleanly,
steps the simulation, reads approaching cars as `Vehicle` objects, applies
hold/release/speed commands, and collects the raw per-vehicle and per-step data
required by [kpis.md](kpis.md). Stage 1 only. Builds on [model.md](model.md),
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
- `class SumoError(RuntimeError)`: raised for any SUMO/TraCI failure (crash,
  unexpected disconnect, invalid lifecycle call), so callers never import
  `traci.exceptions`.

Incoming and outgoing edge names (`INCOMING_EDGES`, `OUTGOING_EDGES`) and
`JUNCTION_ID` are imported from `src/aim/sumo_network.py`
([sumo_network.md](sumo_network.md#geometry-and-ids)). Lane IDs follow SUMO's
`<edge_id>_0` convention (single lane per edge at stage 1).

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

### `VehicleRecord`
Raw per-vehicle observation for [kpis.md](kpis.md#raw-data-sumo-must-log):

| Field | Type | Meaning |
|---|---|---|
| `id` | `str` | vehicle ID |
| `lane` | `str` | lane label from `LANES` (`"L"` or `"U"`) |
| `movement` | `str` | `"straight"` |
| `arrival_time` | `float` | frozen free-flow junction arrival estimate (s) |
| `crossing_time` | `float` | value given to the optimizer (s) |
| `entry_time` | `float \| None` | simulation time when the car entered junction `J` (s); `None` if not entered yet |
| `exit_time` | `float \| None` | simulation time when the car's rear bumper cleared junction `J` (s); `None` if not exited yet |

### `StepInfo`
Returned by each call to `SumoEnv.step()`:

| Field | Type | Meaning |
|---|---|---|
| `time` | `float` | simulation time after the step (s) |
| `queue_lengths` | `dict[str, int]` | halted cars (speed `< 0.1 m/s`) per lane (`"L"`, `"U"`), from `lane.getLastStepHaltingNumber` |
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
`estimate_arrival_time(sim_time: float, lane_position: float, lane_length: float, free_flow_speed: float, prev_arrival_time: float | None = None) -> float`
- Computes `remaining = max(0.0, lane_length - lane_position)` and
  `raw = sim_time + remaining / free_flow_speed`.
- If `prev_arrival_time is not None`, returns
  `max(raw, prev_arrival_time + ARRIVAL_STEP)`: arrival times are strictly
  increasing along a lane. This guarantees the no-overtaking rule of
  [model.md](model.md#lane-order) and avoids equal arrival times, which
  `lane_queues` would break by `id` as strings (`"L10"` before `"L9"`).
- Rules: all numeric inputs must be finite; `sim_time >= 0`,
  `lane_position >= 0`, `lane_length > 0`, `free_flow_speed > 0`, and
  `prev_arrival_time >= 0` (when not `None`); otherwise `ValueError` naming the
  parameter.

## `SumoEnv`
In `src/aim/sumo_env.py`:

`SumoEnv(config: SumoEnvConfig)`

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
     and max speeds (`conn.lane.getMaxSpeed(f"{edge}_0")`) for every lane in
     `LANES`. Validates `config.stop_margin < lane_length` for every incoming
     lane (otherwise closes SUMO and raises `ValueError` naming `stop_margin`).
  6. Resets internal tracking state (vehicle records, held set, queue history,
     cumulative `total_collisions` and `total_teleports`).
  7. If any TraCI error occurs during startup, closes the connection cleanly
     and raises `SumoError`.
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
  4. **Detect new approaching vehicles:** for each `lane` in `LANES`, reads
     `conn.lane.getLastStepVehicleIDs(f"{INCOMING_EDGES[lane]}_0")` in
     **reversed** order (front-to-back, closest to the junction first). For each
     `veh_id` not yet recorded:
     - reads `pos = conn.vehicle.getLanePosition(veh_id)`,
       `veh_max_speed = conn.vehicle.getMaxSpeed(veh_id)`, and
       `veh_length = conn.vehicle.getLength(veh_id)`;
     - computes `v_free = min(lane_max_speed[lane], veh_max_speed)` (exact at
       stage 1 because every car has `speedDev = 0`, see
       [sumo_network.md](sumo_network.md#vehicletypeconfig); a car's own speed
       factor is not used yet);
     - computes `arrival_time = estimate_arrival_time(t, pos, lane_length[lane], v_free, last_arrival_on_lane[lane])`
       and updates `last_arrival_on_lane[lane] = arrival_time`;
     - stores the vehicle's frozen `arrival_time`, `crossing_time = config.crossing_time`,
       `veh_length`, `entry_time = None`, `exit_time = None`;
     - if `config.disable_right_of_way` is `True`, calls
       `conn.vehicle.setSpeedMode(veh_id, SPEED_MODE_V2I)`.
  5. **Track junction entry and exit:** for every recorded vehicle with
     `entry_time is None` or `exit_time is None`:
     - reads `road_id = conn.vehicle.getRoadID(veh_id)` (if `TraCIException`,
       the vehicle has already left the network: if `entry_time is not None` and
       `exit_time is None`, sets `exit_time = t`, then skips);
     - **entry:** if `entry_time is None` and
       (`road_id.startswith(f":{JUNCTION_ID}_")` or
       `road_id == OUTGOING_EDGES[lane]`): sets `entry_time = t` and removes
       `veh_id` from the held set;
     - **exit:** if `exit_time is None` and `road_id == OUTGOING_EDGES[lane]`
       and `conn.vehicle.getLanePosition(veh_id) >= veh_length`: sets
       `exit_time = t` (rear bumper has cleared the junction).
  6. **Sample queues and safety counters:**
     - `queue_lengths = {lane: conn.lane.getLastStepHaltingNumber(f"{INCOMING_EDGES[lane]}_0") for lane in LANES}`;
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
  - Inspects every lane in `LANES` and returns a `Vehicle` for every car
    currently on `INCOMING_EDGES[lane]` that has not entered junction `J` yet
    (`entry_time is None`) and, if `config.control_zone_length is not None`,
    satisfies `lane_length[lane] - lane_position <= config.control_zone_length`.
  - Uses each vehicle's frozen `arrival_time` and `crossing_time` from its
    tracked record, with `movement = "straight"`.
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

## Worked example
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

## Properties (useful for tests)
Without SUMO installed (pure functions and mocked TraCI):
- `estimate_arrival_time` never returns a value smaller than `sim_time`, and
  always returns at least `prev_arrival_time + ARRIVAL_STEP` when
  `prev_arrival_time` is given; invalid inputs raise `ValueError` naming the
  parameter.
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
  upcoming stop): on a scenario with `speed_dev = 0`, a car held on detection
  and released at the first step with `t >= arrival_time - 3.0`, with no other
  car in its way, never brakes (its speed stays `>= 0.9 * v_free` until it
  enters `J`) and gets `arrival_time <= entry_time <= arrival_time + step_length`
  (within floating-point tolerance). Checked on both lanes (`L` and `U`). This
  also checks the free-flow arrival estimate.

## Storage and dependencies
- `traci` is imported lazily inside `src/aim/sumo_env.py` (never at package
  import time by optimizers). It supports both the PyPI `traci` package (to be
  added to `requirements.txt` before ticket 2) and `$SUMO_HOME/tools`.
- `SumoEnv` writes no files on disk; persisting raw logs to `sumo_output/` is
  handled by `controller.md`.

## Suggested tickets
1. Config, errors and pure helpers: constants, `SumoError`, `SumoEnvConfig`,
   `VehicleRecord`, `StepInfo`, `find_sumo`, `build_sumo_command`,
   `estimate_arrival_time`.
   Files: `src/aim/sumo_env.py`, `tests/test_sumo_env.py`.
   Spec: `specs/sumo_env.md#constants-and-errors`, `#data-structures`,
   `#helper-functions`.
   Depends on: `src/aim/model.py`, `src/aim/sumo_network.py`. Runs without SUMO.
2. `SumoEnv` TraCI wrapper: lifecycle, stepping, `waiting_vehicles`,
   `junction_vehicles`, `hold_vehicle`, `release_vehicle`, `set_vehicle_speed`,
   `vehicle_records`, `queue_records`.
   Files: `src/aim/sumo_env.py`, `tests/test_sumo_env.py` (unit tests with a
   mock TraCI connection + `@pytest.mark.sumo` integration tests).
   Spec: `specs/sumo_env.md#sumoenv`.
   Depends on: ticket 1 and `sumo_network`. Before ticket 2: add `traci` to
   `requirements.txt`, install it, and make sure SUMO is installed (`sumo` on
   `PATH` or `SUMO_HOME` set).

## Not in this spec
- Building `.net.xml`, `.rou.xml` and `.sumocfg`:
  [sumo_network.md](sumo_network.md).
- Calling FCFS / GA / brute force on snapshots, enforcing a passing order, and
  writing the vehicle/queue/decision/run log files to `sumo_output/`:
  `controller.md`.
- Calibrating `crossing_time` and `switch_time` from SUMO runs:
  `calibration.md`.
- Fixed-time / actuated traffic-light baseline: `baseline_lights.md`.
- Computing per-run and per-experiment statistics from logs: `experiments.md`.
- Mixed speeds and each car's own speed factor (`vehicle.getSpeedFactor`) in
  the arrival estimate: later phase (needs `speed_dev > 0` in
  [sumo_network.md](sumo_network.md)).
