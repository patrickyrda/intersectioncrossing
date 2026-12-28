# Run: one SUMO run for any method

One SUMO run for a given method, seed and demand, with its raw logs
saved. It is the single way to launch our methods and the traffic-light
baseline, from the command line now and from `experiments.md` later. Covers
Stage 2 (two-way roads, `two_way=True`) and Stage 1 (one-way roads,
`two_way=False`, the default). Stage 3 is in
[its own section](#two-intersections-stage-3). Builds on [sumo_network.md](sumo_network.md),
[dataset.md](dataset.md) (`generate_batch`), [sumo_env.md](sumo_env.md),
[controller.md](controller.md), [baseline_lights.md](baseline_lights.md) and
[calibration.md](calibration.md).

Code: `src/aim/runner.py` (`run_one`) and `scripts/run_sumo.py` (the command
line, the only part that reads the calibration files).

## What changes with the method
The same `(n_cars, seed, arrival_rate, two_way)` always gives the same cars
(`generate_batch`), so runs of different methods are paired. Only the setup
differs:

| | `"fcfs"`, `"ga"`, `"hybrid"`, `"seq2seq"` | `"traffic_lights"` |
|---|---|---|
| Junction type | `"priority"` | `"traffic_light"` |
| `disable_right_of_way` | `True` | `False` |
| Runs | `run_controller(env, ControllerConfig(method=..., switch_time=...))` | `run_baseline(env)` |

All five methods run on both networks, one-way and two-way.

## `run_id`
`run_id = f"{method}-r{arrival_rate}-n{n_cars}-ct{crossing_time:g}-st{switch_time:g}-s{seed}"`,
with `"two_way-"` in front when `two_way` is `True`. For `method == "seq2seq"`,
`model_id` (from `predictor.model_id`, see [seq2seq.md](seq2seq.md#5-training-and-checkpoint-persistence-lightweight-mlops))
is inserted right after `"seq2seq-"`:
`f"{prefix}seq2seq-{model_id}-r{arrival_rate}-n{n_cars}-ct{crossing_time:g}-st{switch_time:g}-s{seed}"`.

| Run | `run_id` |
|---|---|
| GA, one-way, rate 0.2, 60 cars, `crossing_time` 1.75, `switch_time` 0.65, seed 3 | `ga-r0.2-n60-ct1.75-st0.65-s3` |
| the same on two-way roads | `two_way-ga-r0.2-n60-ct1.75-st0.65-s3` |
| the first one with the placeholder values (2.0 and 1.0) | `ga-r0.2-n60-ct2-st1-s3` |
| Seq2Seq (`models/v1` or `models/v1/weights.pt`), two-way, rate 0.2, 60 cars, placeholders, seed 3 | `two_way-seq2seq-v1-r0.2-n60-ct2-st1-s3` |

- Two runs that differ in any input of `run_one` except `gui` (which only opens the
  window) and `record_snapshots` (which only logs per-replan snapshots) never
  overwrite each other. In particular, a new calibration keeps the runs made with
  the old values.
- `:g` writes the times without rounding noise (`0.6499999999999999` gives `0.65`).
- The rule is the same for `"traffic_lights"`, although a light does not use the two
  times.

## `run_one`
In `src/aim/runner.py`:

`run_one(method: str, seed: int, arrival_rate: float, crossing_time: float, switch_time: float, n_cars: int = 60, gui: bool = False, two_way: bool = False, record_snapshots: bool = False, model_path: str | Path | None = None) -> RunResult`
1. Validates `method` (in `RUN_METHODS`), `record_snapshots` (must be a `bool`,
   and cannot be `True` when `method == "traffic_lights"`, else `ValueError`
   naming `record_snapshots`), and `model_path` (required when
   `method == "seq2seq"`, must be `None` when `method != "seq2seq"`, else
   `ValueError` naming `model_path`) before building anything.
2. When `method == "seq2seq"`: lazily imports `load_seq2seq_predictor` from
   `aim.seq2seq` (so top-level `aim.runner` never imports `torch`) and loads
   `predictor = load_seq2seq_predictor(model_path)`. Uses
   `model_id = predictor.model_id` (not `Path(model_path).name`), so passing
   `models/v1` or `models/v1/weights.pt` both produce `"v1"`.
3. `run_id = make_run_id(..., model_id=model_id)` as above; the scenario goes
   to `sumo/runs/<run_id>/`.
4. Builds it: `build_network(dir, NetworkConfig(junction_type=..., two_way=two_way))`,
   `write_routes(generate_batch(n_cars, seed, arrival_rate, two_way=two_way), dir / "crossing.rou.xml", two_way=two_way)`,
   `write_sumocfg(net, rou, dir / "crossing.sumocfg")`.
5. Inside `with SumoEnv(SumoEnvConfig(sumocfg=..., gui=gui, crossing_time=crossing_time, disable_right_of_way=..., seed=seed, two_way=two_way)) as env:`
   runs `run_controller(env, ControllerConfig(method=method, switch_time=switch_time, seed=seed, arrival_rate=arrival_rate, run_id=run_id, record_snapshots=record_snapshots, two_way=two_way, seq2seq_predictor=predictor, seq2seq_model_id=model_id))`
   for our methods (`predictor` and `model_id` are `None` except for `"seq2seq"`),
   or `run_baseline(env, seed=seed, arrival_rate=arrival_rate, run_id=run_id)`
   ([baseline_lights.md](baseline_lights.md), `src/aim/trafficlight_baseline.py`).
6. `save_run_logs(result, "sumo_output")` (logs in `sumo_output/<run_id>/`, plus
   `snapshots.jsonl` when `record_snapshots=True`) and returns `result`.

`two_way` is set here only, so the network, the cars and the environment always
agree. `run_controller` receives `two_way` only as metadata for `run.json` (it
never alters controller logic), and `run_baseline` does not take it.

On two-way roads the three movements are equally likely (the default weights of
[generate_batch](dataset.md)).

A method other than `"fcfs"`, `"ga"`, `"hybrid"`, `"seq2seq"` or
`"traffic_lights"` raises `ValueError` naming `method`. Collisions and
teleports are not raised: they are in the result and the logs.

## Command line
`scripts/run_sumo.py`, with `main(argv: list[str] | None = None) -> int`:
- `--method` (required, one of the five methods), `--seed` (default `0`),
  `--arrival-rate` (default `0.2`, cars/s per lane), `--n-cars` (default `60`);
- `--model-path`: path to a Seq2Seq checkpoint directory (or its `weights.pt`
  file), required when `--method seq2seq` and passed to `run_one(model_path=...)`;
- `--two-way`: two-way roads (passed to `run_one(two_way=True)`);
- `--placeholder-values`: use `DEFAULT_CROSSING_TIME` and `SWITCH_TIME`;
  otherwise the values come from `load_calibration(path)` (a missing file stops
  with its message), with one file per network, because the two times differ:

  | | `path` |
  |---|---|
  | without `--two-way` | `CALIBRATION_PATH` (`results/calibration.json`) |
  | with `--two-way` | `CALIBRATION_TWO_WAY_PATH` (`results/calibration_two_way.json`) |

  Both constants are in `src/aim/calibration.py`;
- `--gui`: open `sumo-gui` to watch the run (passed to `run_one(gui=True)`);
- `--record-snapshots`: record per-replan snapshots into `snapshots.jsonl`
  (passed to `run_one(record_snapshots=True)`; see
  [snapshot_dataset.md](snapshot_dataset.md)).

It calls `run_one`, then prints a short summary and returns `0`:
```
run_id:        ga-r0.2-n60-ct1.75-st0.65-s3
method:        ga   seed: 3   arrival_rate: 0.2   cars: 60   two_way: no
values:        crossing_time 1.75, switch_time 0.65 (results/calibration.json)
duration:      212.4 s simulated, 2124 steps
collisions:    0   teleports: 0
scenario:      sumo/runs/ga-r0.2-n60-ct1.75-st0.65-s3/
logs:          sumo_output/ga-r0.2-n60-ct1.75-st0.65-s3/ (vehicles.csv, queues.csv, decisions.csv, run.json)
```
The `values` line gives the calibration file that was read, or `(placeholders)`
with `--placeholder-values`. The numbers above are only an illustration of the layout.

Example: `python scripts/run_sumo.py --method ga --seed 3 --arrival-rate 0.2`
writes `sumo_output/ga-r0.2-n60-ct1.75-st0.65-s3/` (with these calibrated values); the
same with `--method traffic_lights` runs the same 60 cars under the light and writes
`sumo_output/traffic_lights-r0.2-n60-ct1.75-st0.65-s3/`. Adding `--two-way` runs on
two-way roads, with other cars and the values of the other file.

## Two intersections (stage 3)
> **Stage 3 only.** Do not code this section unless your ticket is about two intersections
> (T53 to T58).

`run_one` does not change. Two intersections have their own function, because a run gives
two results, one per intersection.

### `run_two_intersections`
In `src/aim/runner.py`:

`run_two_intersections(method: str, seed: int, arrival_rate: float, crossing_time: float, switch_time: float, n_cars: int = 60, gui: bool = False, connecting_length: float = CONNECTING_LENGTH, hold_when_full: bool = False) -> list[RunResult]`

1. Before building anything, validates `method`: `"fcfs"`, `"ga"`, `"hybrid"` or
   `"traffic_lights"`, otherwise `ValueError` naming `method`. With `"traffic_lights"`,
   `hold_when_full=True` raises `ValueError` naming `hold_when_full`: a light holds no car.
2. Builds the scenario in `sumo/runs/<run_id>/`
   ([two_intersection_network.md](two_intersection_network.md)):
   `build_two_intersection_network(dir, connecting_length=connecting_length)`,
   `write_trips(generate_trips(n_cars, seed, arrival_rate), dir / "crossing.rou.xml")`,
   `write_sumocfg(net, rou, dir / "crossing.sumocfg")`.
3. Opens the two environments with the same `SumoEnvConfig` (`two_way=True`):
   `with SumoEnv(env_config, "A_") as env_a, SumoEnv(env_config, "B_", main=env_a) as env_b:`
4. Runs `run_controllers`, A first, with the same `ControllerConfig` for both except
   `run_id`: `f"{run_id}-A"` and `f"{run_id}-B"`. It passes `method`, `switch_time`,
   `seed`, `arrival_rate`, `hold_when_full` and `two_way=True`.
5. Writes `connecting_length` into both results (`dataclasses.replace`), saves them with
   `save_run_logs` and returns them: `[A, B]`.

With `"traffic_lights"`, three things change, as in `run_one`: the network is built with
`NetworkConfig(two_way=True, junction_type="traffic_light")`, the environments use
`disable_right_of_way=False`, and step 4 calls
`run_baselines([env_a, env_b], [f"{run_id}-A", f"{run_id}-B"], seed, arrival_rate)`
([baseline_lights.md](baseline_lights.md#two-intersections-stage-3)).

So each intersection has its own folder, `sumo_output/<run_id>-A/` and
`sumo_output/<run_id>-B/`, with the usual files. Each `run.json` holds `connecting_length`
and `hold_when_full`, whatever the method. The `run_id` column says which intersection a
row comes from. The KPIs of the two together are computed from both
folders ([kpis.md](kpis.md#two-intersections-stage-3)).

The same `(n_cars, seed, arrival_rate)` always gives the same cars, whatever the method,
`connecting_length` or `hold_when_full`, so these runs are paired.

### `run_id` of the two intersections
`f"two_intersections-c{connecting_length:g}-"`, then `"hold-"` if `hold_when_full` is
`True`, then the usual `run_id` without `"two_way-"`:

| Run | `run_id` |
|---|---|
| FCFS, 400 m, rate 0.2, 20 cars, `crossing_time` 2.2, `switch_time` 1.8, seed 0 | `two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0` |
| the same on 100 m, holding cars when the road is full | `two_intersections-c100-hold-fcfs-r0.2-n20-ct2.2-st1.8-s0` |

### Command line
Three new options of `scripts/run_sumo.py`:
- `--two-intersections`: calls `run_two_intersections` instead of `run_one`. The roads are
  always two-way, so `--two-way` is not needed, and the values come from
  `CALIBRATION_TWO_WAY_PATH`;
- `--connecting-length` (default `400`, in m);
- `--hold-when-full`.

The last two need `--two-intersections`. `--record-snapshots` and `--model-path` do not
work with it. In both cases, the script stops with a clear message (`parser.error`).

The summary is the same, with the length of the connecting road and the two log folders:
```
run_id:        two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0
method:        fcfs   seed: 0   arrival_rate: 0.2   cars: 20   two intersections: 400 m
values:        crossing_time 2.2, switch_time 1.8 (results/calibration_two_way.json)
duration:      80.0 s simulated, 800 steps
collisions:    0   teleports: 0
scenario:      sumo/runs/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0/
logs:          sumo_output/two_intersections-c400-fcfs-r0.2-n20-ct2.2-st1.8-s0-A/ and -B/
```

Example: `python scripts/run_sumo.py --method hybrid --two-intersections --connecting-length 100 --hold-when-full --gui`

## Tests (`@pytest.mark.sumo`)
- For each of the four methods, with `two_way=False` and `two_way=True`, `run_one`
  with 20 cars (placeholder values) ends with `collisions == 0` and `teleports == 0`, writes the four log files,
  and `run.json` has the right `method`.
- The four runs of the same `(n_cars, seed, arrival_rate, two_way)` log the same car
  ids, lanes and movements.
- An unknown method raises `ValueError` naming `method` (no SUMO needed).
- `run_id` matches the table above, and changing only `two_way`, `n_cars`,
  `crossing_time` or `switch_time` changes it (no SUMO needed).
- With `run_one` and `load_calibration` replaced by fakes, `--two-way` passes
  `two_way=True` and reads `CALIBRATION_TWO_WAY_PATH`; without it, `two_way=False` and
  `CALIBRATION_PATH` (no SUMO needed).
- `record_snapshots=True` with `method="traffic_lights"` raises `ValueError`
  naming `record_snapshots` before building anything; for controller methods it
  forwards `record_snapshots=True` and `two_way` to `ControllerConfig` without
  changing `run_id`, and `--record-snapshots` forwards `record_snapshots=True`
  (no SUMO needed).
- `model_path` validation: missing `model_path` with `method="seq2seq"` or
  non-`None` `model_path` with any other method raises `ValueError` naming
  `model_path` before building anything; with a mocked loader,
  `method="seq2seq"` uses `predictor.model_id` in `run_id` and
  `ControllerConfig.seq2seq_model_id` (even when `model_path` points to
  `models/v1/weights.pt`), `--model-path` forwards `model_path`, and importing
  `aim.runner` never imports `torch` (no SUMO or PyTorch needed).

Two intersections:
- `run_two_intersections("fcfs", seed=0, arrival_rate=0.2, crossing_time=2.2, switch_time=1.8, n_cars=20)`
  returns two results with 12 and 13 cars, `collisions == 0` and `teleports == 0`, and
  writes the four log files in each of the two folders, with `connecting_length` 400 and
  `hold_when_full` `false` in both `run.json`.
- With `run_two_intersections` replaced by a fake, the command line passes the two new
  options, and `--hold-when-full` without `--two-intersections` stops (no SUMO needed).

## Suggested ticket
`run_one` and the command line already exist for one-way roads. For Stage 2:
1. `two_way` in `run_one`, `--two-way`, the new `run_id` and the constant
   `CALIBRATION_TWO_WAY_PATH`.
   Files: `src/aim/runner.py`, `src/aim/calibration.py` (the constant only),
   `scripts/run_sumo.py`, `tests/test_runner.py`.
   Depends on: the two-way network ([sumo_network.md](sumo_network.md)), generator
   ([dataset.md](dataset.md)), `SumoEnv` ([sumo_env.md](sumo_env.md)) and controller
   ([controller.md](controller.md)). It does not need a calibration file: the tests use
   the placeholder values.
   The new `run_id` also changes the one-way folder names, which
   `tests/adversarial/test_runner_adv.py` hardcodes (e.g. `"fcfs-r0.2-s5"`): the
   team adapts it by hand when the ticket starts, not the implementer.

For Stage 3:
2. `run_two_intersections` and its command-line options.
   Files: `src/aim/runner.py`, `scripts/run_sumo.py`,
   `tests/test_two_intersection_network.py` (all the stage-3 tests go in this file, not in
   `tests/test_runner.py`).
   Depends on: the stage-3 tickets of
   [two_intersection_network.md](two_intersection_network.md#suggested-ticket),
   [sumo_env.md](sumo_env.md#suggested-tickets) and
   [controller.md](controller.md#suggested-tickets), and the `two_way` field of
   `ControllerConfig` (snapshot recording ticket).
   `"traffic_lights"` comes with the next ticket, in
   [baseline_lights.md](baseline_lights.md#suggested-tickets).
   Every existing test keeps passing unchanged.

## Not in this spec
- Many runs over seeds and demands, statistics and plots: `experiments.md`
  (it calls `run_one` in a loop).
- Other GA settings from the command line: later, if needed.
- Choosing the share of straight, left and right turns: only if an experiment needs
  it. The weights would then also go into the `run_id`.
- Measuring the two-way values and writing `results/calibration_two_way.json`:
  Stage-2 update of [calibration.md](calibration.md).
- Two intersections with `"seq2seq"` or with snapshot recording: later updates.
- Batch snapshot collection and offline labelling for Seq2Seq:
  [snapshot_dataset.md](snapshot_dataset.md).
- Seq2Seq training and checkpoint format: [seq2seq.md](seq2seq.md); offline and
  SUMO evaluation: [seq2seq_eval.md](seq2seq_eval.md).