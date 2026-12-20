# Run: one SUMO run for any method

One stage-1 SUMO run for a given method, seed and demand, with its raw logs
saved. It is the single way to launch our methods and the traffic-light
baseline, from the command line now and from `experiments.md` later. Stage 1
only. Builds on [sumo_network.md](sumo_network.md),
[dataset.md](dataset.md) (`generate_batch`), [sumo_env.md](sumo_env.md),
[controller.md](controller.md), [baseline_lights.md](baseline_lights.md) and
[calibration.md](calibration.md). No other spec changes.

Code: `src/aim/runner.py` (`run_one`) and `scripts/run_sumo.py` (the command
line, the only part that reads `results/calibration.json`).

## What changes with the method
The same `(n_cars, seed, arrival_rate)` always gives the same cars
(`generate_batch`), so runs of different methods are paired. Only the setup
differs:

| | `"fcfs"`, `"ga"`, `"hybrid"` | `"traffic_lights"` |
|---|---|---|
| Junction type | `"priority"` | `"traffic_light"` |
| `disable_right_of_way` | `True` | `False` |
| Runs | `run_controller(env, ControllerConfig(method=..., switch_time=...))` | `run_baseline(env)` |

`run_id = f"{method}-r{arrival_rate}-s{seed}"` (e.g. `"ga-r0.2-s3"`): it
contains the demand, so runs never overwrite each other.

## `run_one`
In `src/aim/runner.py`:

`run_one(method: str, seed: int, arrival_rate: float, crossing_time: float, switch_time: float, n_cars: int = 60, gui: bool = False) -> RunResult`
1. `run_id` as above; the scenario goes to `sumo/runs/<run_id>/`.
2. Builds it: `build_network(dir, NetworkConfig(junction_type=...))`,
   `write_routes(generate_batch(n_cars, seed, arrival_rate), dir / "crossing.rou.xml")`,
   `write_sumocfg(net, rou, dir / "crossing.sumocfg")`.
3. Inside `with SumoEnv(SumoEnvConfig(sumocfg=..., gui=gui, crossing_time=crossing_time, disable_right_of_way=..., seed=seed)) as env:`
   runs `run_controller(env, ControllerConfig(method=method, switch_time=switch_time, seed=seed, arrival_rate=arrival_rate, run_id=run_id))`
   for our methods, or `run_baseline(env, seed=seed, arrival_rate=arrival_rate, run_id=run_id)`
   ([baseline_lights.md](baseline_lights.md), `src/aim/trafficlight_baseline.py`).
4. `save_run_logs(result, "sumo_output")` (logs in `sumo_output/<run_id>/`)
   and returns `result`.

A method other than `"fcfs"`, `"ga"`, `"hybrid"` or `"traffic_lights"` raises
`ValueError` naming `method`. Collisions and teleports are not raised: they are
in the result and the logs.

## Command line
`scripts/run_sumo.py`, with `main(argv: list[str] | None = None) -> int`:
- `--method` (required, one of the four methods), `--seed` (default `0`),
  `--arrival-rate` (default `0.2`, cars/s per lane), `--n-cars` (default `60`);
- `--placeholder-values`: use `DEFAULT_CROSSING_TIME` and `SWITCH_TIME`;
  otherwise the values come from `load_calibration()` (a missing file stops
  with its message);
- `--gui`: open `sumo-gui` to watch the run (passed to `run_one(gui=True)`).

It calls `run_one`, then prints a short summary and returns `0`:
```
run_id:        ga-r0.2-s3
method:        ga   seed: 3   arrival_rate: 0.2   cars: 60
values:        crossing_time 1.75, switch_time 0.65 (results/calibration.json)
duration:      212.4 s simulated, 2124 steps
collisions:    0   teleports: 0
scenario:      sumo/runs/ga-r0.2-s3/
logs:          sumo_output/ga-r0.2-s3/ (vehicles.csv, queues.csv, decisions.csv, run.json)
```
The `values` line says `(placeholders)` with `--placeholder-values`. The
numbers above are only an illustration of the layout.

Example: `python scripts/run_sumo.py --method ga --seed 3 --arrival-rate 0.2`
writes `sumo_output/ga-r0.2-s3/`; the same with `--method traffic_lights`
runs the same 60 cars under the light and writes
`sumo_output/traffic_lights-r0.2-s3/`.

## Tests (`@pytest.mark.sumo`)
- For each of the four methods, `run_one` with 20 cars (placeholder values)
  ends with `collisions == 0` and `teleports == 0`, writes the four log files,
  and `run.json` has the right `method`.
- The four runs of the same `(n_cars, seed, arrival_rate)` log the same car
  ids.
- An unknown method raises `ValueError` naming `method` (no SUMO needed).

## Suggested ticket
1. `run_one`, the command line and their tests.
   Files: `src/aim/runner.py`, `scripts/run_sumo.py`, `tests/test_runner.py`.
   Depends on: T07 (#9), T13 (#29), T14 (#30), T16 (#32), T17 (#33), T18 (#34),
   the baseline ticket and calibration ticket 1 (`load_calibration`).

## Not in this spec
- Many runs over seeds and demands, statistics and plots: `experiments.md`
  (it calls `run_one` in a loop).
- Other GA settings from the command line: later, if needed.
- Seq2Seq as a method, two-way roads, two intersections: later updates.