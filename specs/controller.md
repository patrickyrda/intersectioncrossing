# Controller: passing-order loop and raw KPI logs

Runs FCFS, the GA, the hybrid (brute force on small snapshots, GA otherwise)
or Seq2Seq on live snapshots from `SumoEnv`, enforces the
chosen passing order with zero collisions, and writes the raw KPI logs required
by [kpis.md](kpis.md) to `sumo_output/`. Covers Stage 2 (two-way roads, where
compatible cars cross together) and Stage 1 (one-way roads). Stage 3 (one controller
per intersection) is in [its own section](#two-intersections-stage-3). The controller needs
no `two_way` setting: each car carries its lane and movement, which is enough to
know who conflicts. Builds on [model.md](model.md), [encoding.md](encoding.md),
[compatibility.md](compatibility.md), [fitness.md](fitness.md), [ga.md](ga.md),
[brute_force.md](brute_force.md), [seq2seq.md](seq2seq.md), [kpis.md](kpis.md)
and [sumo_env.md](sumo_env.md).

All code lives in `src/aim/controller.py`. It never imports `traci` or `torch`:
it talks to SUMO exclusively through `SumoEnv`'s public methods and to Seq2Seq
through an injected `Seq2SeqPredictorFn` callable, so the control loop can be
unit-tested with a fake environment and fake predictor without SUMO or PyTorch
installed.

## Constants and configuration
In `src/aim/controller.py`:

- `METHODS: tuple[str, ...] = ("fcfs", "ga", "hybrid", "seq2seq")` (how a run
  solves its snapshots; pure brute force is not a live method, see
  [Snapshot solver](#snapshot-solver))
- `SOLVERS: tuple[str, ...] = ("fcfs", "ga", "brute_force", "seq2seq")` (the
  algorithm that actually made one decision: the values of
  `DecisionRecord.solver`)
- `Seq2SeqPredictorFn = Callable[[list[Vehicle], float], str]` (callable taking
  `(ready, switch_time)` and returning a passing-order code; keeps
  `controller.py` free of any `torch` import)
- `HYBRID_MAX_CODES: int = 10_000` (largest `count_codes(snapshot)` that
  `"hybrid"` solves exactly with brute force; at about 35-40 microseconds per
  code this keeps a brute-force decision around 0.4 s at most, and it covers every
  2-lane snapshot of up to 15 cars and every 4-lane snapshot of up to 9)
- `TIE_STEP: float = 0.01` (s; keeps ready times strictly increasing within a
  lane, the same convention as the instance generator; see
  [Ready times](#ready-times))
- `RELEASE_LEAD_TIME: float = 3.0` (s before a vehicle's `arrival_time` at
  which it may be released when eligible; at `13.89 m/s`, `3.0 s` ≈ `41.7 m`,
  well ahead of the `~21.4 m` braking distance so unobstructed cars never brake)
- `SWITCH_CLEARANCE: float = 0.0` (s extra margin after a conflicting car's rear
  bumper clears `J` before releasing a car)
- `MAX_STEPS: int = 100_000` (safety step limit against infinite loops)

`ControllerConfig` is a frozen dataclass; an invalid field raises `ValueError`
naming the field (in `__post_init__`):

| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `method` | `str` | `"fcfs"` | how each snapshot is solved: `"fcfs"`, `"ga"`, `"hybrid"` (brute force when `count_codes(snapshot) <= hybrid_max_codes`, GA otherwise), or `"seq2seq"` | in `METHODS` |
| `objective` | `str` | `"clearing_time"` | objective passed to GA / brute force | in `OBJECTIVES` |
| `switch_time` | `float` | `SWITCH_TIME` (`1.0`) | switch time passed to `schedule`, GA and brute force (s) | finite and `>= 0` |
| `seed` | `int` | `0` | base seed (GA replan `k` uses `seed + k`; stored in the run log) | `int` |
| `ga_config` | `GAConfig \| None` | `None` | GA settings when `method` is `"ga"` or `"hybrid"`; `None` uses `GAConfig()` (the controller overrides its `objective`, `switch_time` and `seed`) | `None` or `GAConfig` |
| `hybrid_max_codes` | `int` | `HYBRID_MAX_CODES` (`10_000`) | largest `count_codes(snapshot)` that `"hybrid"` solves exactly with brute force (also passed to `brute_force` as `max_codes`); above it, `"hybrid"` uses the GA | `>= 1` |
| `release_lead_time` | `float` | `RELEASE_LEAD_TIME` (`3.0`) | seconds before `arrival_time` when an eligible car is released | finite and `>= 0` |
| `switch_clearance_s` | `float` | `SWITCH_CLEARANCE` (`0.0`) | extra wait after a conflicting car exits `J` before releasing a car (s) | finite and `>= 0` |
| `max_steps` | `int` | `MAX_STEPS` (`100_000`) | hard limit on simulation steps | `>= 1` |
| `run_id` | `str \| None` | `None` | identifier written into every log; `None` resolves to `f"{method}-s{seed}"` | `None`, or non-empty `str` with no `/` or `\` |
| `arrival_rate` | `float \| None` | `None` | demand metadata (veh/s/lane) copied into the run log | `None`, or finite and `> 0` |
| `record_snapshots` | `bool` | `False` | record one `SnapshotRecord` per replan at step 6 ([snapshot_dataset.md](snapshot_dataset.md)); never alters decisions, release timing or RNG state | `bool` |
| `two_way` | `bool \| None` | `None` | network-mode metadata copied into `RunResult` and `run.json` (never alters controller logic) | `None` or `bool` |
| `seq2seq_predictor` | `Seq2SeqPredictorFn \| None` | `None` | callable `(ready, switch_time) -> code` used when `method == "seq2seq"`; never serialized into `RunResult` or `run.json` ([seq2seq.md](seq2seq.md)) | required callable when `method == "seq2seq"`, else `None` or callable |
| `seq2seq_model_id` | `str \| None` | `None` | checkpoint identifier metadata copied into `RunResult` and `run.json` | `None`, or non-empty `str` with no `/` or `\` |
| `hold_when_full` | `bool` | `False` | **stage 3 only, added by T56:** hold the cars that go to the other intersection while the connecting road is full ([below](#hold_when_full-the-connecting-road-is-full)) | `bool` |

## Result and log records
All four are frozen dataclasses in `src/aim/controller.py`, matching the raw
log schema of [kpis.md](kpis.md#raw-data-sumo-must-log) and
[snapshot_dataset.md](snapshot_dataset.md):

### `DecisionRecord`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the row to the run log |
| `time` | `float` | simulation time when the optimizer was called (s) |
| `n_cars` | `int` | number of uncommitted vehicles in the snapshot |
| `solver` | `str` | algorithm that made this decision, in `SOLVERS`; equal to the run's `method` except in `"hybrid"` runs (`"brute_force"` or `"ga"`) |
| `code` | `str` | passing-order code returned by the solver |
| `decision_time_s` | `float` | wall-clock duration of the optimizer call (s) |

### `SnapshotRecord`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the snapshot to the run and decision logs |
| `decision_index` | `int` | 0-based replan index within the run (`len(decision_log)` before append) |
| `time` | `float` | simulation time of the replan (s) |
| `switch_time` | `float` | `config.switch_time` used for `ready_vehicles` and the solver (s) |
| `objective` | `str` | `config.objective` used by the live solver |
| `uncommitted` | `tuple[Vehicle, ...]` | uncommitted vehicles with their original frozen `arrival_time`s |
| `ready` | `tuple[Vehicle, ...]` | exact output of `ready_vehicles(uncommitted, ...)` passed to the solver |
| `solver` | `str` | live solver that ran, in `SOLVERS` |
| `code` | `str` | passing-order code returned by the live solver |
| `decision_time_s` | `float` | wall-clock duration of the live solver call (s) |

### `VehicleLogRow`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the row to the run log |
| `id` | `str` | vehicle ID |
| `lane` | `str` | lane label, in `LANES` |
| `movement` | `str` | in `MOVEMENTS` |
| `arrival_time` | `float` | free-flow estimate from `SumoEnv` (s) |
| `crossing_time` | `float` | value given to the optimizer (s) |
| `planned_entry_time` | `float \| None` | entry time predicted by the last plan before the car was released (s) |
| `entry_time` | `float \| None` | actual junction entry time from `SumoEnv` (s) |
| `exit_time` | `float \| None` | actual junction exit time from `SumoEnv` (s) |

### `RunResult`
| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | effective run identifier |
| `method` | `str` | `"fcfs"`, `"ga"`, `"hybrid"` or `"seq2seq"` |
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
| `two_way` | `bool \| None` | network-mode metadata from `ControllerConfig` (default `None`) |
| `snapshot_log` | `list[SnapshotRecord]` | one record per replan when `record_snapshots=True`, else `[]` (default empty list via `field(default_factory=list)`) |
| `seq2seq_model_id` | `str \| None` | Seq2Seq checkpoint identifier metadata from `ControllerConfig` (default `None`; only this string is serialized in `run.json`, never the callable `seq2seq_predictor`) |
| `connecting_length` | `float \| None` | length (m) of the connecting road, set by `run_two_intersections`; `None` with one intersection (default `None`) |
| `hold_when_full` | `bool` | from `ControllerConfig` (default `False`; always `False` with traffic lights) |

## Ready times
In `src/aim/controller.py`:

`schedule`, the GA and brute force ([fitness.md](fitness.md)) only see a list
of cars. They assume an empty junction and a clock that starts at the first
arrival, which is right for offline batches but not live: held cars may have
arrival times in the past, and other cars may still occupy the junction.
So at each replan the controller hands them **copies** of the uncommitted
cars whose `arrival_time` is replaced by their **ready time**: the earliest
time each car can really enter.

`ready_vehicles(vehicles: list[Vehicle], now: float, passages: list[Passage], switch_time: float) -> list[Vehicle]`

Pure function (no SUMO):
1. For each vehicle `v`: `ready = max(v.arrival_time, now)`. Then, for **every** `p`
   in `passages`, with the same rules as
   [schedule](fitness.md#schedule):
   - same lane (`p.vehicle.lane == v.lane`): `ready = max(ready, p.release_time)`;
   - else if `vehicles_conflict(p.vehicle, v)`:
     `ready = max(ready, p.release_time + switch_time)`;
   - else (compatible): `p` does not delay `v`.
2. **Tie rule:** within each lane, in the order of `lane_queues(vehicles)`
   (original arrival times), each ready time must be strictly greater than the
   previous car's; if it is not, it becomes `previous + TIE_STEP`.
3. Returns `dataclasses.replace(v, arrival_time=ready)` for each vehicle, in
   the input order.

Inputs:
- `now`: the current simulation time.
- `passages`: one [Passage](fitness.md#schedule) for each car that is already
  released, or that crossed recently (built in step 6 of the
  [algorithm](#step-by-step-algorithm)); `[]` when no car has crossed yet. The
  order does not matter. One car is not enough at Stage 2: several cars cross at the
  same time, and the last one to release may be compatible with `v` while an
  earlier one conflicts with it.

Rules:
- `now` and `switch_time` finite and `>= 0`, and every `p.release_time` finite;
  otherwise `ValueError` naming the parameter (`now`, `switch_time` or `passages`).
- Never modifies `vehicles`. The original cars and `SumoEnv`'s records keep
  their `arrival_time`, so the logs and `waiting_time` count the time a car
  spent held.
- `schedule` on the ready copies gives the same entry times as scheduling the
  same order after `passages`, that is from the real junction state. `clearing_time` is computed on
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
     ([brute_force.md](brute_force.md)), else `"ga"`;
   - `"seq2seq"` → `"seq2seq"`.
2. If `vehicles` is empty, returns `("", solver, [], 0.0)` (an empty snapshot
   has 1 code, so `"hybrid"` picks `"brute_force"`).
3. Validates `decision_index >= 0` (else `ValueError` naming `decision_index`),
   and that `ready` (if given) has the same `id`s and lanes as `vehicles` (else
   `ValueError` naming `ready`).
4. Starts `t0 = time.perf_counter()` and runs the solver:
   - `"fcfs"`: `code = fcfs(vehicles)`.
   - `"ga"`: builds `eff = dataclasses.replace(config.ga_config or GAConfig(), objective=config.objective, switch_time=config.switch_time, seed=config.seed + decision_index)` and runs `code = run_ga(ready, eff).best_code`.
   - `"brute_force"`: runs `code = brute_force(ready, objective=config.objective, switch_time=config.switch_time, max_codes=config.hybrid_max_codes).best_code`.
   - `"seq2seq"`: runs `code = config.seq2seq_predictor(ready, config.switch_time)`
     and decodes `order = decode(code, ready)`. If `decode` raises `ValueError`
     (only possible with an unconstrained or buggy custom predictor), logs a
     warning and falls back identically to the `"fcfs"` branch: `solver = "fcfs"`,
     `code = fcfs(vehicles)` (on original `vehicles`), and
     `order = decode(code, ready)`.
5. Computes `decision_time_s = time.perf_counter() - t0`.
6. Decodes `order = decode(code, ready)` (if not already decoded above) and
   returns `(code, solver, order, decision_time_s)`.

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
- **Safety interlock (zero collisions):** a car is released only when it conflicts
  with no committed car of another lane, using `vehicles_conflict`
  ([compatibility.md](compatibility.md)). A committed car counts until its rear
  bumper has left `J`, and `switch_clearance_s` more seconds if it is set. Compatible
  cars may cross together. Cars of the same lane may be released one behind the other
  (platooning; SUMO's car-following keeps safe intra-lane gaps), but each one is
  still checked against the other lanes: `L2` turning left behind `L1` waits for `R1`
  going straight, even if `L1` did not have to. At stage 1, `L` and `U` always
  conflict, so this means one lane at a time.
- **Release order:** a car does not have to be the first of the plan to be released.
  It only has to conflict with no car that is before it in the plan and still held.
  This is what `schedule` assumes, so the real run follows the plan. Releasing only
  the first car would hold cars that could go: in SUMO (`"hybrid"`, 40 cars, 3 seeds)
  the mean wait rose from 2.9 to 6.5 s at rate 0.1 and from 8.7 to 11.3 s at rate 0.2.
- **Junction state and ready times:** every replan plans from the real
  situation (current time, committed cars) through
  [ready times](#ready-times). The plan is made of ready copies; the original
  vehicles are never modified.

### Step-by-step algorithm
Initialize `run_id = config.run_id or f"{config.method}-s{config.seed}"`,
`committed_order: list[Vehicle] = []`,
`crossed: list[tuple[Passage, float]] = []` (the cars that left `J` recently, each
with the simulation time `t` at which its rear bumper cleared `J`),
`plan_order: list[Vehicle] = []`, `known_ids: set[str] = set()`,
`planned_entry_times: dict[str, float] = {}`, `decision_log: list[DecisionRecord] = []`,
`snapshot_log: list[SnapshotRecord] = []`, `steps_run = 0`, `duration_s = 0.0`.

While `not env.is_done()` and `steps_run < config.max_steps`:
1. **Advance:** `step_info = env.step()`, `t = step_info.time`,
   `duration_s = t`, `steps_run += 1`.
2. **Observe:** `waiting = env.waiting_vehicles()`,
   `waiting_by_id = {v.id: v for v in waiting}`,
   `in_junction = set(env.junction_vehicles())`,
   `entries = {r.id: r.entry_time for r in env.vehicle_records()}`.
3. **Retire crossed vehicles:** a vehicle `c` of `committed_order` whose `id` is in
   neither `waiting_by_id` nor `in_junction` has left `J`:
   - remove it from `committed_order` and, if it has a known entry
     (`entry = entries[c.id]`), append
     `(Passage(c, entry, entry + c.crossing_time), t)` to `crossed`;
   - then drop from `crossed` each `(p, left)` that cannot delay anyone any more:
     `t >= max(p.release_time + config.switch_time, left + config.switch_clearance_s)`;
   - a car of `in_junction` that is not in `committed_order` entered without being
     released. This should not happen, but to stay safe append it to
     `committed_order`, as a `Vehicle` built from its `VehicleRecord`.
4. **Register and hold newly detected vehicles:** for each `v` in `waiting` with
   `v.id not in known_ids`:
   - add `v.id` to `known_ids`;
   - call `held = env.hold_vehicle(v.id)`;
   - if `not held`: append `v` to `committed_order`.
5. **Filter uncommitted vehicles:**
   `committed_ids = {v.id for v in committed_order}`,
   `uncommitted = [v for v in waiting if v.id not in committed_ids]`,
   and drop from `plan_order` any vehicle no longer in `uncommitted`.
6. **Event-driven replan:** if at least one newly detected vehicle from step 4
   is in `uncommitted`:
   - **junction state:** `passages` is the `Passage` of every pair in `crossed`, plus
     `Passage(c, entry, entry + c.crossing_time)` for each `c` in `committed_order`,
     with `entry` = `entries[c.id]` if it has entered, else
     `planned_entry_times.get(c.id, c.arrival_time)`;
   - `ready = ready_vehicles(uncommitted, now=t, passages=passages, switch_time=config.switch_time)`;
   - call `code, solver, plan_order, decision_time_s = solve_snapshot(uncommitted, config, decision_index=len(decision_log), ready=ready)`
     (`plan_order` is made of ready copies);
   - append `DecisionRecord(run_id=run_id, time=t, n_cars=len(uncommitted), solver=solver, code=code, decision_time_s=decision_time_s)`;
   - if `config.record_snapshots` is `True`, append
     `SnapshotRecord(run_id=run_id, decision_index=len(decision_log) - 1, time=t, switch_time=config.switch_time, objective=config.objective, uncommitted=tuple(uncommitted), ready=tuple(ready), solver=solver, code=code, decision_time_s=decision_time_s)`
     to `snapshot_log`;
   - for each `p` in `schedule(plan_order, switch_time=config.switch_time)`, update
     `planned_entry_times[p.vehicle.id] = p.entry_time` (the ready times already
     account for the committed cars, so they are not scheduled again).
7. **Release every car that conflicts with nobody ahead of it:** start with
   `waiting_ahead = []` and go through `plan_order` once, in order. Release `v` only if
   **all** of these are true:
   - **lead time:** `t >= v.arrival_time - config.release_lead_time` (`v` is a ready
     copy, so this uses its ready time);
   - **cars still held ahead:** no `w` in `waiting_ahead` has
     `vehicles_conflict(w, v)`. Two cars of the same lane always conflict, so this
     also keeps the lane order;
   - **committed cars:** no `c` in `committed_order` has `c.lane != v.lane` and
     `vehicles_conflict(c, v)`;
   - **clearance:** no `(p, left)` in `crossed` has `p.vehicle.lane != v.lane`,
     `vehicles_conflict(p.vehicle, v)` and `t < left + config.switch_clearance_s`.

   To release `v`, call `env.release_vehicle(v.id)` and append `v` to
   `committed_order` (so the next cars of the plan are checked against it);
   otherwise append `v` to `waiting_ahead`. At the end, `plan_order = waiting_ahead`.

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
| `"run"` | `<run_dir>/run.json` | JSON object with `run_id`, `method`, `seed`, `arrival_rate`, `two_way`, `n_vehicles`, `duration_s`, `collisions`, `teleports`, `objective`, `switch_time`, `crossing_time`, `ga_config`, `seq2seq_model_id` (only `seq2seq_model_id` is serialized, never `seq2seq_predictor`), `connecting_length`, `hold_when_full` |
| `"snapshots"` *(optional)* | `<run_dir>/snapshots.jsonl` | written **only** when `result.snapshot_log` is non-empty: one JSON object per `SnapshotRecord` ([snapshot_dataset.md](snapshot_dataset.md#1-raw-snapshots-recorded-during-sumo-runs)) |

Rules:
- Missing optional floats (`None`) are written as empty cells `""` in CSV (read
  back as `NaN` by pandas) and `null` in `run.json`.
- Overwrites existing files in `run_dir` so re-running the same `run_id` never
  appends duplicate rows.
- Returns `{"vehicles": ..., "queues": ..., "decisions": ..., "run": ...}`, plus
  `"snapshots": ...` if and only if `result.snapshot_log` is non-empty (when
  empty, `snapshots.jsonl` is not created).

## Two intersections (stage 3)
> **Stage 3 only.** Do not code this section unless your ticket is about two intersections
> (T53 to T58).

There is one controller per intersection. Each one has its own `SumoEnv`
([sumo_env.md](sumo_env.md#two-intersections-stage-3)), its own plan and its own logs.
They never talk to each other: a car that leaves A is simply a new car for B. The solver,
the ready times and the logs do not change.

### `run_controllers`: taking turns
`run_controllers(runs: list[tuple[SumoEnv, ControllerConfig | None]]) -> list[RunResult]`

The loop of `run_controller` runs until the end, so B would never get its turn. The loop
must be able to pause:

1. The whole body of `run_controller` moves to a generator,
   `control_steps(env: SumoEnv, config: ControllerConfig | None = None) -> Generator[None, None, RunResult]`.
   Only one line is added: a `yield` at the start of each iteration, just before step 1.
   There, the loop pauses until its next turn.
2. `run_controllers` creates one `control_steps` per pair, then calls `next()` on each of
   them in turn, in the order of the list, until all are finished. A finished loop is not
   called again. It returns their results in the same order.
3. `run_controller(env, config)` becomes `run_controllers([(env, config)])[0]` and gives
   exactly the same results as before.

One turn is one whole iteration (steps 1 to 7). A must be **first** in the list, because
its `SumoEnv` is the one that moves the simulation:

| Turn | What happens | Simulation time |
|---|---|---|
| A | `step()` moves SUMO, then A decides | 10.1 s |
| B | `step()` only reads, then B decides | 10.1 s |
| A | `step()` moves SUMO, then A decides | 10.2 s |

Both stop when the whole network is empty, after the same number of steps.

### `hold_when_full`: the connecting road is full
**Why:** a released car does not enter the intersection if there is no room after it. It
waits at the line, but it is committed, so no conflicting car can go. If the same happens
at the other intersection, both are stuck. Measured with FCFS, 120 cars, rate 0.6 and a
100 m connecting road (runs stopped after 400 s):

| Seed | `hold_when_full=False` | `hold_when_full=True` |
|---|---|---|
| 1 | stuck, 107 crossings of 157 | 157 of 157, last exit at 208 s |
| 2 | stuck, 93 of 159 | 159 of 159, at 208 s |
| 3 | stuck, 69 of 161 | 161 of 161, at 254 s |

**The rule:** with `hold_when_full=True`, step 7 also keeps a list `no_room = []`. For each
`v` of `plan_order`, before the four usual conditions:

- if `v` respects the lead time and `env.has_room(v, committed_order)` is `False`, `v` goes
  into `no_room`;
- if a car of `no_room` is in the same lane as `v`, `v` also goes into `no_room`: it is
  behind a car that cannot move.

The cars of `no_room` stay held, but they do **not** go into `waiting_ahead`: they do not
hold the other lanes. At the end, `plan_order` is every car that was not released, in the
order of the plan. The cars of `no_room` are checked again at the next step, so they leave
as soon as there is room.

With `hold_when_full=False`, `env.has_room` is never called and step 7 does not change.

**Example** at A: every car respects its lead time and none is committed yet. `A_D1` and
`A_L1` want to go to B.

| Plan | Movement | Road with room | Road full |
|---|---|---|---|
| `A_D1` | `D` right | released | held: no room |
| `A_D2` | `D` left | released, behind `A_D1` | held: behind `A_D1` |
| `A_U1` | `U` straight | held: conflicts with `A_D2` | **released** |
| `A_L1` | `L` straight | held: conflicts with the three cars above | held: no room |
| `B_R1` | `R` right | released | **released** |

## Worked example (Stage 1)
Three cars (`crossing_time = 2.0` s) spawn early on a 200 m network with
`ControllerConfig(method="ga", switch_time=1.0, release_lead_time=3.0, switch_clearance_s=0.0)`:
`L1` (`arrival_time = 10.0`), `U1` (`arrival_time = 10.5`) and `L2`
(`arrival_time = 11.0`).

| Step `t` (s) | Event | Controller action |
|---|---|---|
| `0.4` | `L1` detected | held; replan on `[L1]` → `"L"` (`planned_entry_time["L1"] = 10.0`); `0.4 < 7.0`, stays held |
| `0.7` | `U1` detected | held; replan on `[L1, U1]` → `"LU"` (`L1=10.0`, `U1=13.0`); both stay held |
| `1.0` | `L2` detected | held; GA replans on `[L1, U1, L2]` → `"LLU"` (`L1=10.0`, `L2=12.0`, `U1=15.0`, beating FCFS `"LUL"` which gives `L1=10.0`, `U1=13.0`, `L2=16.0`) |
| `7.0` | `t >= 10.0 - 3.0` | `release_vehicle("L1")`; `committed = [L1]` (`L1` cruises without braking) |
| `8.0` | `t >= 11.0 - 3.0`, same lane as `L1` | `release_vehicle("L2")`; `committed = [L1, L2]` (`L2` platoons behind `L1`; `U1` conflicts with them and stays held) |
| `13.4` | `L2` rear bumper clears `J` (`committed` empty) | `13.4 >= 10.5 - 3.0` and no conflict left → `release_vehicle("U1")`; `committed = [U1]` |

All three cars cross in the GA's `"LLU"` order with zero collisions, and
`decision_log` has 3 rows (`n_cars = 1, 2, 3`).

With `method="hybrid"`, the three snapshots have 1, 2 and 3 codes (all
`<= hybrid_max_codes`), so brute force makes every decision
(`solver = "brute_force"`) and finds the same `"LLU"`.

**Mid-run replan (ready times).** At `t = 20.0`, `L1` is committed and inside
`J` (it entered at `19.0`, so it releases at `19.0 + 2.0 = 21.0`). `U1`
(`arrival_time = 20.5`) and `L2` (`arrival_time = 21.0`) are held, and
`switch_time = 1.0`. The junction state is `passages = [L1: 19.0 -> 21.0]`, so the
ready times are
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

## Worked example (Stage 2)
Three cars on two-way roads (`crossing_time = 2.0` s) with
`ControllerConfig(method="fcfs")`: `L1` straight (`arrival_time = 10.0`), `U1`
straight (`10.5`) and `R1` turning right (`11.0`). `L1` and `U1` conflict; `R1` is
compatible with both.

| Step `t` (s) | Event | Controller action |
|---|---|---|
| `0.4`, `0.7`, `1.0` | `L1`, `U1`, `R1` detected | all held; the last replan gives `"LUR"`, with planned entries `L1 = 10.0`, `U1 = 13.0`, `R1 = 11.0` |
| `7.0` | `t >= 10.0 - 3.0` | `release_vehicle("L1")`; `committed = [L1]` |
| `7.5` | `t >= 10.5 - 3.0` | `U1` conflicts with `L1`: stays held |
| `8.0` | `t >= 11.0 - 3.0` | `R1` conflicts neither with `U1` (held ahead) nor with `L1` (committed): `release_vehicle("R1")`, before `U1`; `committed = [L1, R1]` |
| `11.4` | `L1` rear bumper clears `J` | `U1` has no conflict left (`R1` is compatible, even inside `J`): `release_vehicle("U1")` |

**Mid-run ready times.** At `t = 20.0`, `L1` (straight) is inside `J`: it entered at
`19.0`, so `passages = [L1: 19.0 -> 21.0]`. Three cars are held (`switch_time = 1.0`):

| Car | `arrival_time` | Against `L1` | Ready time |
|---|---|---|---|
| `U1` straight | `20.5` | conflicts | `21.0 + 1.0 = 22.0` |
| `R1` straight | `20.2` | compatible | `20.2` (not delayed) |
| `L2` left | `21.0` | same lane | `21.0` |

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
- During `run_controller`, a vehicle is never released while a committed vehicle, or
  a vehicle of `env.junction_vehicles()`, of another lane conflicts with it, nor
  while a conflicting vehicle that is before it in the plan is still held.
- With a fake environment, the Stage-2 worked example releases `L1` at `7.0`, `R1` at
  `8.0` and `U1` at `11.4`.
- On Stage-1 vehicles, the release times and logs are the same as before the two-way
  update.
- Once released, a vehicle is never passed to `hold_vehicle` again even when
  new vehicles trigger replans.
- Replanning happens only when a new uncommitted vehicle appears (no redundant
  optimizer calls on quiet steps).
- `planned_entry_time` matches the last plan computed before the vehicle was
  released, and is `>=` the time of the replan that produced it.
- `ready_vehicles` never modifies its input; every ready time is `>= now` and
  `>= arrival_time`, and respects every car of `passages`; ready times
  are strictly increasing within each lane, in lane order (e.g. `L9` and `L10`,
  both held since before `now`, keep `L9` first).
- With every arrival `>= now`, `passages = []` and strictly increasing
  arrivals per lane, `ready_vehicles` returns the original times.
- For any `passages` and any valid order of `vehicles`, `schedule` on the ready copies
  gives the same entry times as `schedule` on the cars of `passages` followed by that
  order.
- In the Stage-1 mid-run worked example, `"ga"` and `"hybrid"` pick `"LU"` and
  `"fcfs"` picks `"UL"`.
- `save_run_logs` writes all 4 files with the exact column names of
  [kpis.md](kpis.md#raw-data-sumo-must-log) and overwrites cleanly on repeat
  calls; when `record_snapshots=True`, `run_controller` produces identical
  `vehicle_log`, `queue_log` and `decision_log`, populates `snapshot_log` with
  one `SnapshotRecord` per decision, and `save_run_logs` also writes
  `snapshots.jsonl`.
- With `method="seq2seq"` and a fake `seq2seq_predictor`, `solve_snapshot` and
  `run_controller` run without PyTorch installed; if the predictor returns an
  invalid code, `solve_snapshot` logs a warning and falls back identically to
  the `"fcfs"` branch (`code == fcfs(vehicles)`, `solver == "fcfs"`, decoded on
  `ready`). `run.json` records `seq2seq_model_id` and never serializes
  `seq2seq_predictor`.

With SUMO installed (`@pytest.mark.sumo`):
- Running `run_controller` with `method="fcfs"`, `method="ga"` and
  `method="hybrid"` on a
  stage-1 scenario built by [sumo_network.md](sumo_network.md) completes with
  `collisions == 0`, `teleports == 0`, every vehicle having
  `entry_time is not None` and `exit_time is not None`, and `save_run_logs`
  producing non-empty CSV/JSON files.
- The same on a two-way scenario (`two_way=True`, all three movements), and at every
  step no two cars of `env.junction_vehicles()` from different lanes conflict. The test
  must check this itself: `collisions == 0` does not prove it. With
  `SPEED_MODE_V2I`, SUMO still brakes for cars that are already inside `J`, so a run
  can report 0 collisions even if the controller's conflict check is broken.

Two intersections:
- With a fake environment, the two columns of the `hold_when_full` example.
- With SUMO (`@pytest.mark.sumo`), `run_controllers` on `generate_trips(40, seed=0, arrival_rate=0.3)`,
  a 100 m connecting road, `"fcfs"` and `hold_when_full=True`: the 53 crossings are all
  finished, both results have the same `steps_run`, 0 collisions, 0 teleports, and at every
  step no two cars from different lanes conflict inside the same intersection.

## Storage and dependencies
- Standard library only (`csv`, `dataclasses`, `json`, `math`, `pathlib`,
  `time`) plus existing `aim` modules (`model`, `encoding`, `compatibility`,
  `fcfs`, `fitness`, `ga`, `brute_force`, `sumo_env`). No `traci`, `torch` or
  `pandas` import.
- Raw logs go to `sumo_output/<run_id>/`, which is already ignored by git
  (`sumo_output/` in `.gitignore`).

## Suggested tickets
The Stage-1 module already exists. For Stage 2, in this order:
1. Ready times from every crossing car: the new `ready_vehicles` and, in
   `run_controller`, `crossed` and `passages` (steps 3 and 6) instead of
   `last_crossed` and `(last_lane, free_at)`. The release rule does not change yet.
   Files: `src/aim/controller.py`, `tests/test_controller.py`.
   Spec: `specs/controller.md#ready-times`, `#step-by-step-algorithm`.
   Depends on: `compatibility` and the Stage-2 `fitness`. Runs without SUMO.
   Existing tests: only those that call `ready_vehicles` change (the new parameter;
   the checks of `last_lane` and `free_at` are replaced by checks of `passages`).
2. Release of compatible cars: the interlock and step 7, instead of `active_lane`,
   `last_cleared_lane` and `last_clear_time`, with the Stage-2 worked example on the
   fake environment and the two-way SUMO test.
   Files: `src/aim/controller.py`, `tests/test_controller.py`.
   Spec: `specs/controller.md#control-loop`.
   Depends on: ticket 1; for the SUMO test, the two-way network of
   [sumo_network.md](sumo_network.md) and the two-way `SumoEnv` of
   [sumo_env.md](sumo_env.md).
   Every existing `run_controller` test keeps passing unchanged.

For Stage 3, in this order. The new tests of both tickets go in
`tests/test_two_intersection_network.py`, not in `tests/test_controller.py`:
3. Taking turns: `control_steps` and `run_controllers`.
   Files: `src/aim/controller.py`, `tests/test_two_intersection_network.py`.
   Depends on: the stage-3 tickets of
   [two_intersection_network.md](two_intersection_network.md#suggested-ticket) and
   [sumo_env.md](sumo_env.md#suggested-tickets).
   Every existing test keeps passing unchanged.
4. Holding cars when the connecting road is full: `hold_when_full`.
   Files: `src/aim/controller.py`, `tests/test_two_intersection_network.py`,
   `tests/test_controller.py`.
   Depends on: ticket 3.
   Every existing test keeps passing unchanged, except one assert:
   `test_constants_and_frozen_dataclasses_match_spec`, where the fields of
   `ControllerConfig` end with `hold_when_full`.

## Not in this spec
- One plan for both intersections together, or a plan that knows the connecting road is
  full: possible later improvements.
- The `run_id` and the log folders of the two intersections: [run.md](run.md).
- Measuring calibrated `crossing_time` and `switch_time` from SUMO runs:
  `calibration.md`.
- Fixed-time / actuated traffic-light baseline (`method = "traffic_lights"`):
  `baseline_lights.md`.
- Speed-advisory trajectory smoothing (computing continuous target speeds with
  `set_vehicle_speed` before the stop line): optional future improvement once
  the hold-and-release controller is calibrated and verified.
- Batch experiment runner, KPI aggregation (`src/aim/kpis.py`) and statistical
  tests: `experiments.md`.
- Passing `two_way` from `run_one` and the command line: Stage-2 update of
  [run.md](run.md).
- Pure brute force as a live method: brute force is used only inside
  `"hybrid"`, and offline as the reference optimum ([dataset.md](dataset.md)).
- Offline filtering, normalization and labelling of recorded snapshots for
  Seq2Seq training: [snapshot_dataset.md](snapshot_dataset.md).
