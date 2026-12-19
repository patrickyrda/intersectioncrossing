# Controller: passing-order loop and raw KPI logs

Runs FCFS, the GA or the hybrid (brute force on small snapshots, GA otherwise)
on live snapshots from `SumoEnv`, enforces the
chosen passing order with zero collisions, and writes the raw KPI logs required
by [kpis.md](kpis.md) to `sumo_output/`. Stage 1 only. Builds on
[model.md](model.md), [encoding.md](encoding.md), [fitness.md](fitness.md),
[ga.md](ga.md), [brute_force.md](brute_force.md), [kpis.md](kpis.md) and
[sumo_env.md](sumo_env.md).

All code lives in `src/aim/controller.py`. It never imports `traci`: it talks
to SUMO exclusively through `SumoEnv`'s public methods, so the control loop can
be unit-tested with a fake environment without SUMO installed.

## Constants and configuration
In `src/aim/controller.py`:

- `METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid")` (how a run solves its
  snapshots; pure brute force is not a live method, see
  [Snapshot solver](#snapshot-solver))
- `SOLVERS: tuple[str, ...] = ("fcfs", "ga", "brute_force")` (the algorithm
  that actually made one decision: the values of `DecisionRecord.solver`)
- `HYBRID_MAX_CODES: int = 10_000` (largest `count_codes(snapshot)` that
  `"hybrid"` solves exactly with brute force; at about 10-15 microseconds per
  code this keeps a brute-force decision around 0.1 s, and it covers every
  2-lane snapshot of up to 15 cars)
- `TIE_STEP: float = 0.01` (s; keeps ready times strictly increasing within a
  lane, the same convention as the instance generator; see
  [Ready times](#ready-times))
- `RELEASE_LEAD_TIME: float = 3.0` (s before a vehicle's `arrival_time` at
  which it may be released when eligible; at `13.89 m/s`, `3.0 s` ≈ `41.7 m`,
  well ahead of the `~21.4 m` braking distance so unobstructed cars never brake)
- `SWITCH_CLEARANCE: float = 0.0` (s extra margin after the last conflicting
  car's rear bumper clears `J` before releasing the other lane)
- `MAX_STEPS: int = 100_000` (safety step limit against infinite loops)

`ControllerConfig` is a frozen dataclass; an invalid field raises `ValueError`
naming the field (in `__post_init__`):

| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `method` | `str` | `"fcfs"` | how each snapshot is solved: `"fcfs"`, `"ga"`, or `"hybrid"` (brute force when `count_codes(snapshot) <= hybrid_max_codes`, GA otherwise) | in `METHODS` |
| `objective` | `str` | `"clearing_time"` | objective passed to GA / brute force | in `OBJECTIVES` |
| `switch_time` | `float` | `SWITCH_TIME` (`1.0`) | switch time passed to `schedule`, GA and brute force (s) | finite and `>= 0` |
| `seed` | `int` | `0` | base seed (GA replan `k` uses `seed + k`; stored in the run log) | `int` |
| `ga_config` | `GAConfig \| None` | `None` | GA settings when `method` is `"ga"` or `"hybrid"`; `None` uses `GAConfig()` (the controller overrides its `objective`, `switch_time` and `seed`) | `None` or `GAConfig` |
| `hybrid_max_codes` | `int` | `HYBRID_MAX_CODES` (`10_000`) | largest `count_codes(snapshot)` that `"hybrid"` solves exactly with brute force (also passed to `brute_force` as `max_codes`); above it, `"hybrid"` uses the GA | `>= 1` |
| `release_lead_time` | `float` | `RELEASE_LEAD_TIME` (`3.0`) | seconds before `arrival_time` when an eligible car is released | finite and `>= 0` |
| `switch_clearance_s` | `float` | `SWITCH_CLEARANCE` (`0.0`) | extra wait after the last conflicting car exits `J` before switching lanes (s) | finite and `>= 0` |
| `max_steps` | `int` | `MAX_STEPS` (`100_000`) | hard limit on simulation steps | `>= 1` |
| `run_id` | `str \| None` | `None` | identifier written into every log; `None` resolves to `f"{method}-s{seed}"` | `None`, or non-empty `str` with no `/` or `\` |
| `arrival_rate` | `float \| None` | `None` | demand metadata (veh/s/lane) copied into the run log | `None`, or finite and `> 0` |

## Result and log records
All three are frozen dataclasses in `src/aim/controller.py`, matching the raw
log schema of [kpis.md](kpis.md#raw-data-sumo-must-log):

### `DecisionRecord`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the row to the run log |
| `time` | `float` | simulation time when the optimizer was called (s) |
| `n_cars` | `int` | number of uncommitted vehicles in the snapshot |
| `solver` | `str` | algorithm that made this decision, in `SOLVERS`; equal to the run's `method` except in `"hybrid"` runs (`"brute_force"` or `"ga"`) |
| `code` | `str` | passing-order code returned by the solver |
| `decision_time_s` | `float` | wall-clock duration of the optimizer call (s) |

### `VehicleLogRow`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the row to the run log |
| `id` | `str` | vehicle ID |
| `lane` | `str` | lane label (`"L"` or `"U"`) |
| `movement` | `str` | `"straight"` |
| `arrival_time` | `float` | free-flow estimate from `SumoEnv` (s) |
| `crossing_time` | `float` | value given to the optimizer (s) |
| `planned_entry_time` | `float \| None` | entry time predicted by the last plan before the car was released (s) |
| `entry_time` | `float \| None` | actual junction entry time from `SumoEnv` (s) |
| `exit_time` | `float \| None` | actual junction exit time from `SumoEnv` (s) |

### `RunResult`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | effective run identifier |
| `method` | `str` | `"fcfs"`, `"ga"` or `"hybrid"` |
| `seed` | `int` | base seed from `ControllerConfig` |
| `arrival_rate` | `float \| None` | metadata from `ControllerConfig` |
| `n_vehicles` | `int` | `len(vehicle_log)` |
| `duration_s` | `float` | final simulation time (s; `0.0` if 0 steps ran) |
| `steps_run` | `int` | number of simulation steps executed |
| `collisions` | `int` | `env.total_collisions` |
| `teleports` | `int` | `env.total_teleports` |
| `objective` | `str` | from `ControllerConfig` |
| `switch_time` | `float` | from `ControllerConfig` |
| `crossing_time` | `float \| None` | `crossing_time` of the vehicles (`None` if `n_vehicles == 0`) |
| `ga_config` | `dict \| None` | `dataclasses.asdict` of the effective base `GAConfig` when `method` is `"ga"` or `"hybrid"`, else `None` |
| `vehicle_log` | `list[VehicleLogRow]` | one row per vehicle, sorted by `(arrival_time, id)` |
| `queue_log` | `list[tuple[float, str, int]]` | `(time, lane, queue_length)` samples from `env.queue_records()` |
| `decision_log` | `list[DecisionRecord]` | one row per optimizer call, in chronological order |

## Ready times
In `src/aim/controller.py`:

`schedule`, the GA and brute force ([fitness.md](fitness.md)) only see a list
of cars. They assume an empty junction and a clock that starts at the first
arrival, which is right for offline batches but not live: held cars may have
arrival times in the past, and committed cars may still occupy the junction.
So at each replan the controller hands them **copies** of the uncommitted
cars whose `arrival_time` is replaced by their **ready time**: the earliest
time each car can really enter.

`ready_vehicles(vehicles: list[Vehicle], now: float, last_lane: str | None, free_at: float | None, switch_time: float) -> list[Vehicle]`

Pure function (no SUMO):
1. For each vehicle: `ready = max(v.arrival_time, now)`; if `free_at` is not
   `None`, also `ready = max(ready, free_at + gap)`, with `gap = 0.0` if
   `v.lane == last_lane`, else `switch_time`.
2. **Tie rule:** within each lane, in the order of `lane_queues(vehicles)`
   (original arrival times), each ready time must be strictly greater than the
   previous car's; if it is not, it becomes `previous + TIE_STEP`.
3. Returns `dataclasses.replace(v, arrival_time=ready)` for each vehicle, in
   the input order.

Inputs:
- `now`: the current simulation time.
- `last_lane`, `free_at`: the lane of the last committed car (the one that
  releases last) and its model release time `entry + crossing_time`. A
  same-lane car may follow from `free_at`; the other lane waits
  `free_at + switch_time`. Both `None` when no car has crossed yet.

Rules:
- `now` finite and `>= 0`; `last_lane` and `free_at` both `None` or both set,
  with `free_at` finite; `switch_time` finite and `>= 0`; otherwise
  `ValueError` naming the parameter.
- Never modifies `vehicles`. The original cars and `SumoEnv`'s records keep
  their `arrival_time`, so the logs and `waiting_time` count the time a car
  spent held.
- `schedule` on the ready copies gives the same entry times as planning the
  same order from the real junction state. `clearing_time` is computed on
  those real timings, and `average_waiting_time` only shifts by a per-car
  constant (`ready - arrival_time`), so both objectives rank orders as they
  would with the real state.
- `TIE_STEP` never changes an entry time (a car behind another enters at least
  `crossing_time` after it); it only keeps lane order, because `lane_queues`
  breaks equal arrival times by `id` as strings (`"L10"` before `"L9"`).

## Snapshot solver
In `src/aim/controller.py`:

`solve_snapshot(vehicles: list[Vehicle], config: ControllerConfig, decision_index: int = 0, ready: list[Vehicle] | None = None) -> tuple[str, str, list[Vehicle], float]`

Pure function (no SUMO); returns `(code, solver, order, decision_time_s)`.
`vehicles` are the snapshot's cars with their original arrival times;
`ready` are their ready copies from `ready_vehicles` (`None` uses `vehicles`).
FCFS ranks cars by their original arrival times, while the GA and brute force
optimize the real situation (`ready`); `order` is decoded on `ready`.
1. Picks the solver from `config.method`:
   - `"fcfs"` → `"fcfs"`;
   - `"ga"` → `"ga"`;
   - `"hybrid"` → `"brute_force"` if `count_codes(vehicles) <= config.hybrid_max_codes`
     ([brute_force.md](brute_force.md)), else `"ga"`.
2. If `vehicles` is empty, returns `("", solver, [], 0.0)` (an empty snapshot
   has 1 code, so `"hybrid"` picks `"brute_force"`).
3. Validates `decision_index >= 0` (else `ValueError` naming `decision_index`),
   and that `ready` (if given) has the same `id`s and lanes as `vehicles` (else
   `ValueError` naming `ready`).
4. Starts `t0 = time.perf_counter()` and runs the solver:
   - `"fcfs"`: `code = fcfs(vehicles)`.
   - `"ga"`: builds `eff = dataclasses.replace(config.ga_config or GAConfig(), objective=config.objective, switch_time=config.switch_time, seed=config.seed + decision_index)` and runs `code = run_ga(ready, eff).best_code`.
   - `"brute_force"`: runs `code = brute_force(ready, objective=config.objective, switch_time=config.switch_time, max_codes=config.hybrid_max_codes).best_code`.
5. Computes `decision_time_s = time.perf_counter() - t0`.
6. Decodes `order = decode(code, ready)` and returns `(code, solver, order, decision_time_s)`.

Rules:
- Never modifies `vehicles` or `ready`.
- Same `vehicles`, `ready`, `config` and `decision_index` always produce the
  same `code`, `solver` and `order`.
- `"hybrid"` never raises because a snapshot is too large: above
  `hybrid_max_codes` it uses the GA.

## Control loop
In `src/aim/controller.py`:

`run_controller(env: SumoEnv, config: ControllerConfig | None = None) -> RunResult`

Drives an already-started `SumoEnv` (or compatible test double) until
`env.is_done()` or `steps_run == config.max_steps`. (`config = None` uses
`ControllerConfig()`.)

### Concepts
- **Committed vehicle:** a vehicle that has already been released to cross (or
  for which `env.hold_vehicle` returned `False` because it was already too
  close to brake before the stop line). Once committed, a vehicle is **never
  held again** and **never re-ordered** by later replans; it leaves the
  committed set once it has physically exited junction `J`.
- **Uncommitted vehicle:** a vehicle in `env.waiting_vehicles()` that is not
  committed. All uncommitted vehicles are held by default until the controller
  releases them in the planned passing order.
- **Safety interlock (zero collisions):** at stage 1, `L` and `U` conflict.
  Every currently committed vehicle and every vehicle inside `J` always belong
  to the same `active_lane`. Consecutive cars of `active_lane` may be released
  together (platooning; SUMO's car-following keeps safe intra-lane gaps), but a
  car from the **other** lane is never released until both the committed set
  and `env.junction_vehicles()` are empty and `switch_clearance_s` has elapsed.
- **Junction state and ready times:** every replan plans from the real
  situation (current time, committed cars) through
  [ready times](#ready-times). The plan is made of ready copies; the original
  vehicles are never modified.

### Step-by-step algorithm
Initialize `run_id = config.run_id or f"{config.method}-s{config.seed}"`,
`committed_order: list[Vehicle] = []`, `active_lane: str | None = None`,
`last_cleared_lane: str | None = None`, `last_clear_time: float | None = None`,
`plan_order: list[Vehicle] = []`, `known_ids: set[str] = set()`,
`planned_entry_times: dict[str, float] = {}`, `decision_log: list[DecisionRecord] = []`,
`last_crossed: tuple[str, float] | None = None` (lane and model release time of
the last car that crossed), `steps_run = 0`, `duration_s = 0.0`.

While `not env.is_done()` and `steps_run < config.max_steps`:
1. **Advance:** `step_info = env.step()`, `t = step_info.time`,
   `duration_s = t`, `steps_run += 1`.
2. **Observe:** `waiting = env.waiting_vehicles()`,
   `waiting_by_id = {v.id: v for v in waiting}`,
   `in_junction = set(env.junction_vehicles())`,
   `entries = {r.id: r.entry_time for r in env.vehicle_records()}`.
3. **Retire exited committed vehicles:** keep only vehicles in `committed_order`
   whose `id` is still in `waiting_by_id` or `in_junction`. For each retired
   vehicle `c` with a known entry, its release is
   `entries[c.id] + c.crossing_time`; keep in `last_crossed` the lane and
   release of the latest one. If
   `committed_order` just became empty and `in_junction` is empty, record
   `last_cleared_lane = active_lane`, `last_clear_time = t`, and set
   `active_lane = None`.
4. **Register and hold newly detected vehicles:** for each `v` in `waiting` with
   `v.id not in known_ids`:
   - add `v.id` to `known_ids`;
   - call `held = env.hold_vehicle(v.id)`;
   - if `not held`: append `v` to `committed_order` and set `active_lane = v.lane`.
5. **Filter uncommitted vehicles:**
   `committed_ids = {v.id for v in committed_order}`,
   `uncommitted = [v for v in waiting if v.id not in committed_ids]`,
   and drop from `plan_order` any vehicle no longer in `uncommitted`.
6. **Event-driven replan:** if at least one newly detected vehicle from step 4
   is in `uncommitted`:
   - **junction state:** for each `c` in `committed_order`, its release is
     `entry + c.crossing_time`, with `entry` = `entries[c.id]` if it has
     entered, else `planned_entry_times.get(c.id, c.arrival_time)`. If
     `committed_order` is non-empty, `(last_lane, free_at)` = the lane and
     release of the committed vehicle with the largest release; otherwise
     `(last_lane, free_at) = last_crossed`, or `(None, None)` if no car has
     crossed yet;
   - `ready = ready_vehicles(uncommitted, now=t, last_lane=last_lane, free_at=free_at, switch_time=config.switch_time)`;
   - call `code, solver, plan_order, decision_time_s = solve_snapshot(uncommitted, config, decision_index=len(decision_log), ready=ready)`
     (`plan_order` is made of ready copies);
   - append `DecisionRecord(run_id=run_id, time=t, n_cars=len(uncommitted), solver=solver, code=code, decision_time_s=decision_time_s)`;
   - compute `passages = schedule(plan_order, switch_time=config.switch_time)`
     (the ready times already account for the committed cars, so they are not
     scheduled again) and, for each `p`, update
     `planned_entry_times[p.vehicle.id] = p.entry_time`.
7. **Enforce passing order (release eligible head cars):** while `plan_order`
   is non-empty:
   - let `head = plan_order[0]`;
   - **junction safety check:**
     - if `committed_order` or `in_junction` is non-empty: safe only if
       `active_lane == head.lane` and every vehicle in `in_junction` belongs to
       `head.lane`;
     - else (intersection empty): safe if `last_cleared_lane is None`, or
       `last_cleared_lane == head.lane`, or
       `t >= last_clear_time + config.switch_clearance_s`;
     - if not safe, `break`;
   - **lead-time check:** if `t < head.arrival_time - config.release_lead_time`,
     `break` (`head` is a ready copy, so this uses its ready time);
   - **release and commit:** call `env.release_vehicle(head.id)`, pop `head`
     from `plan_order`, append `head` to `committed_order`, and set
     `active_lane = head.lane`.

After the loop:
- Build `vehicle_log` by joining each `VehicleRecord` from
  `env.vehicle_records()` with `planned_entry_times.get(rec.id)`.
- Return `RunResult(...)`.

Rules:
- `run_controller` does not start or close `env` (the caller manages
  `with SumoEnv(...) as env:`).
- If `env` is not running when called, `env.is_done()` raises `SumoError`.
- `control_zone_length` on `SumoEnvConfig` (if set) should be well above a
  car's braking distance (e.g. `>= 50 m`, or `None`) so `hold_vehicle` succeeds
  on every newly detected car.

## Saving run logs
In `src/aim/controller.py`:

`save_run_logs(result: RunResult, out_dir: str | Path = "sumo_output") -> dict[str, Path]`

Writes the four raw KPI files defined in [kpis.md](kpis.md#raw-data-sumo-must-log)
into `run_dir = Path(out_dir) / result.run_id` (creating `run_dir` if needed),
using only the Python standard library (`csv`, `json`):

| Key | File | Format & columns / keys |
|---|---|---|
| `"vehicles"` | `<run_dir>/vehicles.csv` | `run_id,id,lane,movement,arrival_time,crossing_time,planned_entry_time,entry_time,exit_time` |
| `"queues"` | `<run_dir>/queues.csv` | `run_id,time,lane,queue_length` |
| `"decisions"` | `<run_dir>/decisions.csv` | `run_id,time,n_cars,solver,code,decision_time_s` |
| `"run"` | `<run_dir>/run.json` | JSON object with `run_id`, `method`, `seed`, `arrival_rate`, `n_vehicles`, `duration_s`, `collisions`, `teleports`, `objective`, `switch_time`, `crossing_time`, `ga_config` |

Rules:
- Missing optional floats (`None`) are written as empty cells `""` in CSV (read
  back as `NaN` by pandas) and `null` in `run.json`.
- Overwrites existing files in `run_dir` so re-running the same `run_id` never
  appends duplicate rows.
- Returns `{"vehicles": ..., "queues": ..., "decisions": ..., "run": ...}`.

## Worked example
Three cars (`crossing_time = 2.0` s) spawn early on a 200 m network with
`ControllerConfig(method="ga", switch_time=1.0, release_lead_time=3.0, switch_clearance_s=0.0)`:
`L1` (`arrival_time = 10.0`), `U1` (`arrival_time = 10.5`) and `L2`
(`arrival_time = 11.0`).

| Step `t` (s) | Event | Controller action |
|---|---|---|
| `0.4` | `L1` detected | held; replan on `[L1]` → `"L"` (`planned_entry_time["L1"] = 10.0`); `0.4 < 7.0`, stays held |
| `0.7` | `U1` detected | held; replan on `[L1, U1]` → `"LU"` (`L1=10.0`, `U1=13.0`); both stay held |
| `1.0` | `L2` detected | held; GA replans on `[L1, U1, L2]` → `"LLU"` (`L1=10.0`, `L2=12.0`, `U1=15.0`, beating FCFS `"LUL"` which gives `L1=10.0`, `U1=13.0`, `L2=16.0`) |
| `7.0` | `t >= 10.0 - 3.0` | `release_vehicle("L1")`; `committed = [L1]`, `active_lane = "L"` (`L1` cruises without braking) |
| `8.0` | `t >= 11.0 - 3.0`, same lane `"L"` | `release_vehicle("L2")`; `committed = [L1, L2]`, `active_lane = "L"` (`L2` platoons behind `L1`; `U1` stays held) |
| `13.4` | `L2` rear bumper clears `J` (`committed` and `in_junction` empty) | `active_lane = None`; `13.4 >= 10.5 - 3.0` → `release_vehicle("U1")`; `committed = [U1]`, `active_lane = "U"` |

All three cars cross in the GA's `"LLU"` order with zero collisions, and
`decision_log` has 3 rows (`n_cars = 1, 2, 3`).

With `method="hybrid"`, the three snapshots have 1, 2 and 3 codes (all
`<= hybrid_max_codes`), so brute force makes every decision
(`solver = "brute_force"`) and finds the same `"LLU"`.

**Mid-run replan (ready times).** At `t = 20.0`, `L1` is committed and inside
`J` (it entered at `19.0`, so it releases at `19.0 + 2.0 = 21.0`). `U1`
(`arrival_time = 20.5`) and `L2` (`arrival_time = 21.0`) are held, and
`switch_time = 1.0`. The junction state is `last_lane = "L"`,
`free_at = 21.0`, so the ready times are
`U1: max(20.5, 20.0, 21.0 + 1.0) = 22.0` and
`L2: max(21.0, 20.0, 21.0 + 0.0) = 21.0`:

| Code | Planned on ready times | Clearing |
|---|---|---|
| `"UL"` | `U1` 22-24, then `L2` 25-27 (two switches since `L1`) | 27 |
| `"LU"` | `L2` 21-23 (follows `L1`), then `U1` 24-26 | **26** |

`"ga"` and `"hybrid"` pick `"LU"` (`planned_entry_time`: `L2 = 21.0`,
`U1 = 24.0`). `"fcfs"` ranks by original arrival times (`U1` at 20.5 first)
and picks `"UL"`. Planned on the original arrival times, ignoring `L1`, the
GA would also have picked `"UL"` (25.5 against 26), which really gives 27.

## Properties (useful for tests)
Without SUMO installed (pure tests and a fake `SumoEnv`):
- Invalid `ControllerConfig` fields raise `ValueError` naming the field.
- `solve_snapshot` returns `("", solver, [], 0.0)` on an empty list, never
  mutates its input, and is deterministic for a fixed `seed` and
  `decision_index`.
- With `method="hybrid"`, `solve_snapshot` uses brute force when
  `count_codes(vehicles) <= hybrid_max_codes` and the GA otherwise (e.g.
  `hybrid_max_codes=2` on the 3-car snapshot `L1, U1, L2`, which has 3 codes,
  gives `solver == "ga"`), and never raises for a large snapshot.
- In `"fcfs"` and `"ga"` runs, every `DecisionRecord.solver` equals the run's
  `method`.
- During `run_controller`, two vehicles from different lanes are never released
  at the same time, and a vehicle from the other lane is never released while
  `committed_order` or `env.junction_vehicles()` is non-empty.
- Once released, a vehicle is never passed to `hold_vehicle` again even when
  new vehicles trigger replans.
- Replanning happens only when a new uncommitted vehicle appears (no redundant
  optimizer calls on quiet steps).
- `planned_entry_time` matches the last plan computed before the vehicle was
  released, and is `>=` the time of the replan that produced it.
- `ready_vehicles` never modifies its input; every ready time is `>= now` and
  `>= arrival_time`, and `>= free_at + gap` when `free_at` is set; ready times
  are strictly increasing within each lane, in lane order (e.g. `L9` and `L10`,
  both held since before `now`, keep `L9` first).
- With every arrival `>= now`, `free_at = None` and strictly increasing
  arrivals per lane, `ready_vehicles` returns the original times.
- In the mid-run worked example, `"ga"` and `"hybrid"` pick `"LU"` and
  `"fcfs"` picks `"UL"`.
- `save_run_logs` writes all 4 files with the exact column names of
  [kpis.md](kpis.md#raw-data-sumo-must-log) and overwrites cleanly on repeat
  calls.

With SUMO installed (`@pytest.mark.sumo`):
- Running `run_controller` with `method="fcfs"`, `method="ga"` and
  `method="hybrid"` on a
  stage-1 scenario built by [sumo_network.md](sumo_network.md) completes with
  `collisions == 0`, `teleports == 0`, every vehicle having
  `entry_time is not None` and `exit_time is not None`, and `save_run_logs`
  producing non-empty CSV/JSON files.

## Storage and dependencies
- Standard library only (`csv`, `dataclasses`, `json`, `math`, `pathlib`,
  `time`) plus existing `aim` modules (`model`, `encoding`, `fcfs`, `fitness`,
  `ga`, `brute_force`, `sumo_env`). No `traci` import and no `pandas` required.
- Raw logs go to `sumo_output/<run_id>/`, which is already ignored by git
  (`sumo_output/` in `.gitignore`).

## Suggested tickets
1. Config, records, ready times and snapshot solver: constants,
   `ControllerConfig`, `DecisionRecord`, `VehicleLogRow`, `RunResult`,
   `ready_vehicles`, `solve_snapshot`.
   Files: `src/aim/controller.py`, `tests/test_controller.py`.
   Spec: `specs/controller.md#constants-and-configuration`,
   `#result-and-log-records`, `#ready-times`, `#snapshot-solver`.
   Depends on: `model`, `encoding`, `fcfs`, `fitness`, `ga`, `brute_force`.
   Runs without SUMO.
2. Control loop and run log writer: `run_controller`, `save_run_logs`, unit
   tests with a fake `SumoEnv`, and `@pytest.mark.sumo` integration tests
   (FCFS, GA and hybrid).
   Files: `src/aim/controller.py`, `tests/test_controller.py`.
   Spec: `specs/controller.md#control-loop`, `#saving-run-logs`.
   Depends on: ticket 1 and `sumo_env` (plus `sumo_network` for SUMO tests).

## Not in this spec
- Measuring calibrated `crossing_time` and `switch_time` from SUMO runs:
  `calibration.md`.
- Fixed-time / actuated traffic-light baseline (`method = "traffic_lights"`):
  `baseline_lights.md`.
- Speed-advisory trajectory smoothing (computing continuous target speeds with
  `set_vehicle_speed` before the stop line): optional future improvement once
  the hold-and-release controller is calibrated and verified.
- Batch experiment runner, KPI aggregation (`src/aim/kpis.py`) and statistical
  tests: `experiments.md`.
- Stage 2 compatible-lane concurrent release (e.g. `L` and `R` crossing
  together): stage 2 update of this spec.
- Pure brute force as a live method: brute force is used only inside
  `"hybrid"`, and offline as the reference optimum ([dataset.md](dataset.md)).
