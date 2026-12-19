# Traffic-light baseline

The reference model required by the methodology (and promised in Deliverable 1):
the same stage-1 scenario, but junction `J` is controlled by a classic
fixed-time traffic light instead of our controller. It writes the same raw logs
as FCFS, GA and hybrid, with `method = "traffic_lights"`, so every KPI of
[kpis.md](kpis.md) compares one to one. Stage 1 only. Builds on
[sumo_network.md](sumo_network.md), [sumo_env.md](sumo_env.md),
[controller.md](controller.md) (`RunResult`, `save_run_logs`, `MAX_STEPS`) and
[kpis.md](kpis.md). It only uses what these specs already define: no other spec
changes.

All code lives in `src/aim/trafficlight_baseline.py`: `run_baseline`, which steps SUMO and
returns the run's records (no `traci` import, testable with a fake `SumoEnv`).
Launching a run from the command line belongs to the run script spec, which
calls `run_baseline` for `--method traffic_lights`.

## What the light does
- Junction `J` is built with `NetworkConfig(junction_type="traffic_light")`
  (already allowed by [sumo_network.md](sumo_network.md)). `netconvert` gives
  it SUMO's default fixed-time program: a 90 s cycle, the green time split
  equally between the two approaches, a yellow after each green, no all-red
  phase. No `netconvert` option is passed, so `build_network` is used as it is.
- Cars obey the light with SUMO's normal driving rules: the environment uses
  `SumoEnvConfig(disable_right_of_way=False)`. Nothing is held, released or
  planned.
- Same scenarios as our methods (same `generate_batch` seeds and demands) and
  the same `arrival_time` (free-flow estimate at detection), so `waiting_time`
  means the same thing for every method.
- Decision: fixed-time only for now. An actuated light or another cycle length
  needs `netconvert` options, so a `sumo_network` update; it is added only if
  step 2 shows the fixed light is too easy to beat.

## `run_baseline`
In `src/aim/trafficlight_baseline.py`:

`run_baseline(env: SumoEnv, seed: int = 0, arrival_rate: float | None = None, run_id: str | None = None, max_steps: int = MAX_STEPS) -> RunResult`

Drives an already-started `SumoEnv` (or a fake test double):
1. `method = "traffic_lights"`; `run_id = run_id or f"traffic_lights-s{seed}"`.
2. While `not env.is_done()` and `steps_run < max_steps`: `step_info = env.step()`,
   `steps_run += 1`, `duration_s = step_info.time`.
3. Builds `vehicle_log` from `env.vehicle_records()` as `run_controller` does,
   with `planned_entry_time = None` for every car, sorted by
   `(arrival_time, id)`.
4. Returns `RunResult` with `run_id`, `method`, `seed`, `arrival_rate`,
   `n_vehicles`, `duration_s`, `steps_run`, `collisions = env.total_collisions`,
   `teleports = env.total_teleports`, `crossing_time` as in `run_controller`,
   `objective = None`, `switch_time = None`, `ga_config = None`,
   `queue_log = env.queue_records()` and `decision_log = []`.

Rules:
- Does not start or close `env`; if `env` is not running, `env.is_done()`
  raises `SumoError`.
- The caller builds the environment with `disable_right_of_way=False`;
  otherwise cars ignore the light.
- `max_steps >= 1`, otherwise `ValueError` naming `max_steps`.
- `objective` and `switch_time` are `None` because a light has neither.
  `controller.md` types them `str` and `float`, but nothing checks types at
  run time, and `save_run_logs` already writes `None` as `""` (CSV) and `null`
  (JSON).

## Worked example
- `run_baseline(env, seed=3)` gives `method == "traffic_lights"`,
  `run_id == "traffic_lights-s3"`, `decision_log == []`, `objective is None`,
  and `planned_entry_time is None` for every row.

## Properties (useful for tests)
Without SUMO (fake `SumoEnv`):
- `run_baseline` never calls `hold_vehicle`, `release_vehicle` or
  `set_vehicle_speed`; respects `max_steps`; with 0 steps or 0 cars gives
  `duration_s == 0.0`, `n_vehicles == 0` and `crossing_time is None`.

With SUMO (`@pytest.mark.sumo`):
- A scenario built with `build_network(dir, NetworkConfig(junction_type="traffic_light"))`
  has a `<tlLogic>` for `J` with `type="static"` in its `.net.xml`, and every
  green phase is followed by a yellow one.
- On that scenario (20 cars from `generate_batch`), `run_baseline` inside
  `with SumoEnv(SumoEnvConfig(sumocfg=..., disable_right_of_way=False)) as env:`
  ends with `collisions == 0`, `teleports == 0` and every car with `entry_time`
  and `exit_time`; `save_run_logs` then writes the four files, with
  `"method": "traffic_lights"` in `run.json`.

## Suggested tickets
1. Baseline: `run_baseline` and its tests.
   Files: `src/aim/trafficlight_baseline.py`, `tests/test_trafficlight_baseline.py`.
   Depends on: T13 (#29), T14 (#30), T16 (#32), T17 (#33, `RunResult`,
   `MAX_STEPS`), T18 (#34, `save_run_logs`).

## Not in this spec
- An actuated light or other timings: a `sumo_network` update, only if step 2
  asks for it.
- One command for every method (`--method fcfs | ga | hybrid | traffic_lights`):
  the run script spec. For `traffic_lights` it builds the network with
  `junction_type="traffic_light"`, uses `disable_right_of_way=False` and calls
  `run_baseline`; its `run_id` must contain the demand (e.g.
  `traffic_lights-r0.2-s3`), so runs with the same seed at different demands
  never overwrite each other.
- Comparing the methods (statistics, tables, plots): `experiments.md`.
- Lights for two-way roads or two intersections: stage 2 and 3 updates.