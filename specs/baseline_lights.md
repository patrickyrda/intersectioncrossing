# Traffic-light baseline

The reference model required by the methodology (and promised in Deliverable 1):
the same scenario, but junction `J` is controlled by a classic
fixed-time traffic light instead of our controller. It writes the same raw logs
as FCFS, GA and hybrid, with `method = "traffic_lights"`, so every KPI of
[kpis.md](kpis.md) compares one to one. Covers Stage 2 (two-way roads) and
Stage 1 (one-way roads): `run_baseline` is the same for both. Stage 3 (one light per
intersection) is in [its own section](#two-intersections-stage-3). Builds on
[sumo_network.md](sumo_network.md), [sumo_env.md](sumo_env.md),
[controller.md](controller.md) (`RunResult`, `save_run_logs`, `MAX_STEPS`) and
[kpis.md](kpis.md). It only uses what these specs already define: no other spec
changes.

All code lives in `src/aim/trafficlight_baseline.py`: `run_baseline`, which steps SUMO and
returns the run's records (no `traci` import, testable with a fake `SumoEnv`).
Launching a run from the command line belongs to the run script spec, which
calls `run_baseline` for `--method traffic_lights`.

## What the light does
- Junction `J` is built with `NetworkConfig(junction_type="traffic_light")`, plus
  `two_way=True` for two-way roads ([sumo_network.md](sumo_network.md)).
  `netconvert` gives it SUMO's default fixed-time program: a 90 s cycle, the green
  time split equally in two, a yellow after each green, no all-red phase. No
  `netconvert` option is passed, so `build_network` is used as it is.
- On one-way roads, `L` and `U` take turns. On two-way roads, the two opposite lanes
  are green together and all three movements are allowed:

  | Phase | Duration (s) | Green | Yellow |
  |---|---|---|---|
  | 1 | 42 | `U` and `D` | |
  | 2 | 3 | | `U` and `D` |
  | 3 | 42 | `L` and `R` | |
  | 4 | 3 | | `L` and `R` |

  A car turning left must give way to the oncoming cars (SUMO's normal rule); there
  is no separate phase for left turns.
- Cars obey the light with SUMO's normal driving rules: the environment uses
  `SumoEnvConfig(disable_right_of_way=False)`, with the same `two_way` as the
  network. Nothing is held, released or planned.
- Same scenarios as our methods (same `generate_batch` seeds, demands and `two_way`) and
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

## Two intersections (stage 3)
> **Stage 3 only.** Do not code this section unless your ticket is about two intersections
> (T53 to T58).

There is one light at A and one at B, with the same default program as above. The network
is built with `NetworkConfig(two_way=True, junction_type="traffic_light")`
([two_intersection_network.md](two_intersection_network.md)).

### A small delay between the two lights
A turns green 2 s before B: each phase starts 2 s later at B. This is `light_offset`
(default `2.0` s), set when the network is built:

| Light | Lanes `U` and `D` turn green at |
|---|---|
| A | 0, 90, 180 s... |
| B | 2, 92, 182 s... |

The delay does not make the reference weaker or stronger. Time lost per car (SUMO's
`timeLoss`), mean of 8 seeds, 100 cars, rate 0.1:

| Connecting road | 0 s | **2 s** | Travel time from A to B | 45 s (half a cycle) |
|---|---|---|---|---|
| 400 m | 27.9 | **28.1** | 31.0 (29 s) | 30.7 |
| 100 m | 30.1 | **30.1** | 30.6 (7 s) | 27.8 |

A delay equal to the travel time (a "green wave" from A to B) is not better here: it helps
the cars going from A to B, but not those going from B to A.

### `run_baselines`
In `src/aim/trafficlight_baseline.py`:

`run_baselines(envs: list[SumoEnv], run_ids: list[str], seed: int = 0, arrival_rate: float | None = None, max_steps: int = MAX_STEPS) -> list[RunResult]`

1. While `not envs[0].is_done()` and `steps_run < max_steps`: calls `step()` on each
   environment, in the order of the list. A must be first: its `SumoEnv` moves the
   simulation ([sumo_env.md](sumo_env.md#two-intersections-stage-3)).
2. Builds one `RunResult` per environment, as `run_baseline` does (its steps 3 and 4), and
   returns them in the same order.

A light decides nothing, so there are no turns to take: a simple loop is enough, without
the `yield` of [run_controllers](controller.md#run_controllers-taking-turns).

`run_baseline(env, ...)` becomes `run_baselines([env], [run_id], ...)[0]` and gives exactly
the same result as before. The rules are the same.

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
- The same two properties hold with `two_way=True` (network, `generate_batch`,
  `write_routes` and `SumoEnvConfig`), and the program has the four phases above.
- Two intersections: `run_two_intersections("traffic_lights", ...)` with 20 cars and seed 0
  returns two results with 12 and 13 cars, all with an `exit_time`, `collisions == 0` and
  `teleports == 0`; in the `.net.xml`, the `<tlLogic>` of `B_J` has an offset of 2 s and
  the one of `A_J` has 0.

## Suggested tickets
`run_baseline` already exists and does not change. For Stage 2:
1. The two-way SUMO test. Small enough to be part of the ticket of
   [run.md](run.md).
   Files: `tests/test_trafficlight_baseline.py`.
   Depends on: the two-way network ([sumo_network.md](sumo_network.md)), generator
   ([dataset.md](dataset.md)) and `SumoEnv` ([sumo_env.md](sumo_env.md)).

For Stage 3, after the ticket of `run_two_intersections` ([run.md](run.md#suggested-ticket)):
2. Lights for two intersections: `run_baselines`, `light_offset`, and `"traffic_lights"` in
   `run_two_intersections`.
   Files: `src/aim/trafficlight_baseline.py`, `src/aim/two_intersection_network.py`,
   `src/aim/runner.py`, `tests/test_two_intersection_network.py`.
   Every existing test keeps passing unchanged.

## Not in this spec
- An actuated light or other timings: a `sumo_network` update, only if step 2
  asks for it.
- One command for every method (`--method fcfs | ga | hybrid | traffic_lights`):
  [run.md](run.md). For `traffic_lights` it builds the network with
  `junction_type="traffic_light"`, uses `disable_right_of_way=False` and calls
  `run_baseline` with the `run_id` defined there.
- Comparing the methods (statistics, tables, plots): `experiments.md`.
- Finding the best delay between the two lights: only if an experiment needs it.