# Calibration: `crossing_time` and `switch_time` from SUMO

Measures the two times of the model ([fitness.md](fitness.md)) in SUMO and
stores them in **one file per network**, which every run and dataset script reads:
`results/calibration.json` for one-way roads (Stage 1, the default) and
`results/calibration_two_way.json` for two-way roads (Stage 2, `--two-way`).
Builds on [fitness.md](fitness.md), [compatibility.md](compatibility.md),
[sumo_network.md](sumo_network.md), [sumo_env.md](sumo_env.md),
[controller.md](controller.md) and [kpis.md](kpis.md).

Code is split by concern:
- `src/aim/calibration.py`: three pure functions (no SUMO): compute the values
  from the vehicle logs, save them, load them;
- `scripts/calibrate.py`: runs SUMO and writes the file of one network.

## What is measured
The two values, as [fitness.md](fitness.md) uses them:
- **`crossing_time`:** how long a car must wait after the car in front of it
  **in the same lane** entered, before it can enter. Measured between two
  cars: `entry_time(next) - entry_time(previous)`.
- **`switch_time`:** how much longer a **conflicting** car from **another lane** must
  wait, compared with a car from the same lane, to enter safely. The model plans it at
  `entry_time(previous) + crossing_time + switch_time`. It is estimated after
  `crossing_time`: the median gap between two conflicting cars of different
  lanes, minus the calibrated `crossing_time`.

`entry_time` is the real entry into the junction, from the vehicle log of a
controller run ([kpis.md](kpis.md#raw-data-sumo-must-log)). In a run, the cars
are sorted by `entry_time`, and each car is paired with its **front car**: the last
car that entered before it and **conflicts** with it (`vehicles_conflict`,
[compatibility.md](compatibility.md)). The pair gives one sample of the first value
(same lane) or of the second (different lanes).

Two cars of the same lane always conflict, so a car is never paired with a car that
entered before its lane leader. On one-way roads every car conflicts with every other,
so the front car is simply the previous entry. On two-way roads it often is not: the
previous entry may be a compatible car, which held nobody back. On the 4,500 two-way
cars of the [notebook](../analysis/calibration_two_way.ipynb), pairing each car with
the previous entry gave a `switch_time` of 0.7 s instead of 1.8 s.

`crossing_time` is not `passing_time`. `passing_time = exit_time - entry_time`
is the time **one** car spends inside the junction; `crossing_time` is the
spacing between the entries of **two** cars, and a follower does not wait for
its leader to leave. `passing_time` is not measured separately here: a switch
gap already contains it, since a conflicting car from another lane enters after
(1) the front car leaves the junction (its `passing_time`), (2) the
controller sees that it has left (one step), and (3) the released car drives
from where it is to the junction. Step (1) is guaranteed by the controller's
safety interlock ([controller.md](controller.md#concepts)): a car is released only
once every conflicting car of another lane has left the junction. On two-way roads, a
car that stopped enters about 0.9 s after its front car has left. `passing_time` stays
in the logs: it matters if option 2 (two times per car) is adopted.

### Which pairs count
A gap measures the physics only if the next car was really held back.
Otherwise it measures the demand (a car arriving 10 s later gives a 10 s gap).
The next car (the follower) is one of three kinds:

| Follower | What happened | Sample? |
|---|---|---|
| Stopped | waited at the line, then started from 0 | yes |
| Slowed | held back by the car in front or by the junction clearing, but never reached 0 (e.g. a moving platoon) | yes |
| Free | never held back: entered at its own `arrival_time` | no |

Rule: a pair counts only if the follower waited,
`waiting_time = entry_time - arrival_time > min_waiting_time`. The default
`0.3` s is above the `0.1` s step, because a free car released while
approaching enters within one step of its `arrival_time`. This is also where
the model uses the values: a car enters at
`max(arrival_time, previous release + gap)`, so they only matter when they hold
a car back. The rule looks at the follower only: the leader may be a free car.

### Decisions
- **One value each, for all cars and all movements** (one vehicle type): the
  controller needs a car's value when it detects it, before it crosses. The
  value is the **median** of the samples. One value per movement of the front car was
  measured on two-way roads and rejected: the average error of the predicted gap would
  only go from 0.19 to 0.18 s (same lane) and from 0.45 to 0.38 s (different lanes),
  for more parameters in the model, in `run_one` and in the `run_id`.
- **Measured with our controller, method `"fcfs"`.** `switch_time` models how
  our controller hands the junction to the other lane, so traffic lights or
  SUMO's own right of way would measure something else. The order does not
  change the physics, and FCFS switches lanes often (many switch samples).
- **Demand like the experiments.** Stopped and slowed followers give different
  gaps (a stopped car must accelerate first), and the median mixes them: heavy
  demand gives mostly stopped cars and a larger value. So calibration runs at
  the demands the experiments use. On two-way roads, `switch_time` is 1.8 s at both
  0.1 and 0.2 cars/s per lane, but 0.8 s at 0.05, where most cars keep moving.
- **The runs use the placeholder values** (`2.0` and `1.0`). They do not bias
  the gaps. The controller releases a car when both hold: (A) the interlock
  allows it, and (B) `t >= ready time - release_lead_time` (`3.0` s). Only (B)
  uses the model's values, and with `2.0 + 1.0 <= 3.0` it is always already
  true when a waiting car could physically go. So (A) sets the release, and the
  gaps come from the interlock and SUMO's physics (car-following within a
  lane).
- **The values belong to one setup.** Road, speed limit, vehicle type, step
  length and `stop_margin` (a car held further from the line takes longer to
  reach it) all change them. The file records the setup; if it changes, run
  the calibration again.

## Functions
In `src/aim/calibration.py`:
- `CALIBRATION_PATH: Path = Path("results/calibration.json")` (one-way roads)
- `CALIBRATION_TWO_WAY_PATH: Path = Path("results/calibration_two_way.json")` (two-way
  roads)
- `MIN_WAITING_TIME: float = 0.3` (s)
- `MIN_SAMPLES: int = 30`

The input is the raw vehicle log each run already produces
(`RunResult.vehicle_log`, one `VehicleLogRow` per car, the content of
`vehicles.csv`). No new data and no new data structure.

### `compute_calibration`
`compute_calibration(logs: list[list[VehicleLogRow]], min_waiting_time: float = MIN_WAITING_TIME, min_samples: int = MIN_SAMPLES) -> dict`

`logs` holds one list of rows per run (cars of different runs are never
paired).
1. For each run: keep the rows with `entry_time is not None`, sorted by
   `(entry_time, id)`. For each row `b` where
   `b.entry_time - b.arrival_time > min_waiting_time`, its front car `a` is the last
   row before `b` for which `vehicles_conflict(a, b)` is true (no such row: no
   sample). Add `gap = b.entry_time - a.entry_time` to the same-lane gaps if
   `a.lane == b.lane`, else to the switch gaps. `vehicles_conflict` only reads `lane`
   and `movement`, which a `VehicleLogRow` has.
2. `crossing_time = statistics.median(same-lane gaps)`.
3. `switch_time = max(0.0, statistics.median(switch gaps) - crossing_time)`.
4. Returns `{"crossing_time": ..., "switch_time": ..., "n_crossing_samples": ..., "n_switch_samples": ...}`.

Rules: fewer than `min_samples` gaps of either kind raises `ValueError` naming
`logs` (with both counts); `min_waiting_time` finite and `>= 0` and
`min_samples >= 1`, otherwise `ValueError` naming the parameter. Never modifies
`logs`.

### `save_calibration` and `load_calibration`
`save_calibration(values: dict, path: str | Path = CALIBRATION_PATH) -> Path`:
creates the parent folder if needed, writes `values` as JSON (`indent=2`),
returns `path`.

`load_calibration(path: str | Path = CALIBRATION_PATH) -> dict`: a missing file
raises `FileNotFoundError` whose message says to run
`python scripts/calibrate.py`; `crossing_time` must be finite and `> 0` and
`switch_time` finite and `>= 0`, otherwise `ValueError` naming the key.

**Single source rule:** the calibrated values live only in the two files of
`results/`, which are committed so both machines use the same
values. Library code (`src/aim/`) never reads them: scripts call
`load_calibration` and pass the values in (`SumoEnvConfig(crossing_time=...)`,
`ControllerConfig(switch_time=...)`, `generate_batch(..., crossing_time=...)`,
`GAConfig(switch_time=...)`). The defaults in the code stay as placeholders for
unit tests.

## Calibration script
`scripts/calibrate.py`, with `main(argv: list[str] | None = None) -> int` and
arguments `--arrival-rates` (default `0.1 0.2`, cars/s per lane as in
`generate_batch`; align them with `experiments.md` once it exists), `--seeds`
(default `0 1 2 3 4`), `--n-cars` (default `60`), `--two-way` (two-way roads; without
it, one-way roads) and `--out` (default `None`: `CALIBRATION_TWO_WAY_PATH` with
`--two-way`, `CALIBRATION_PATH` without it).

For each rate and seed:
1. build the scenario in `sumo/calibration/r<rate>-s<seed>/`
   (`sumo/calibration/two_way-r<rate>-s<seed>/` with `--two-way`) with the defaults
   of [sumo_network.md](sumo_network.md#build-script) (`build_network`,
   `write_routes(generate_batch(n_cars, seed, rate), ...)`, `write_sumocfg`);
2. run `run_controller` inside `with SumoEnv(SumoEnvConfig(sumocfg=..., seed=seed)) as env:`
   with `ControllerConfig(method="fcfs", seed=seed, arrival_rate=rate, run_id=f"calib-r{rate}-s{seed}")`
   (`f"two_way-calib-r{rate}-s{seed}"` with `--two-way`);
3. if `collisions > 0`, `teleports > 0` or a car has no `entry_time`, stop with
   `RuntimeError` naming the `run_id`;
4. `save_run_logs(result, "sumo_output/calibration")` (raw logs for the step 2
   analysis) and keep `result.vehicle_log`.

`--two-way` passes `two_way=True` to `NetworkConfig`, `generate_batch`, `write_routes`
and `SumoEnvConfig`, as `run_one` does ([run.md](run.md#run_one)).

Then `values = compute_calibration(all vehicle logs)`, add
`values["setup"]` (information only: network and vehicle type settings, step
length, `stop_margin`, method, rates, seeds, `n_cars`, date; `two_way` is one of the
network settings), save it with
`save_calibration` and print the two values with their sample counts.

## Worked example (one-way)
`compute_calibration([rows])` on one run, `min_waiting_time = 0.3`,
`min_samples = 1`:

| Car | Lane | `arrival_time` | `entry_time` |
|---|---|---|---|
| `L1` | `L` | 10.0 | 10.0 |
| `L2` | `L` | 10.5 | 11.6 |
| `U1` | `U` | 11.0 | 14.0 |
| `U2` | `U` | 12.4 | 15.9 |
| `L3` | `L` | 30.0 | 30.0 |

| Pair | Kind | `gap` | follower waited | Counts? |
|---|---|---|---|---|
| `L1`, `L2` | `same_lane` | 1.6 | 1.1 | yes |
| `L2`, `U1` | `switch` | 2.4 | 3.0 | yes |
| `U1`, `U2` | `same_lane` | 1.9 | 3.5 | yes |
| `U2`, `L3` | `switch` | 14.1 | 0.0 | no (free) |

`crossing_time = median(1.6, 1.9) = 1.75`;
`switch_time = max(0, 2.4 - 1.75) = 0.65` (within `1e-9`);
`n_crossing_samples = 2`, `n_switch_samples = 1`.

## Worked example (two-way)
Same parameters. `R1` enters between `L1` and `U1`, but it is compatible with `U1`:

| Car | Movement | `arrival_time` | `entry_time` | Front car | Kind | `gap` | Counts? |
|---|---|---|---|---|---|---|---|
| `L1` | straight | 10.0 | 10.0 | none | | | no |
| `R1` | right | 11.0 | 11.0 | none (compatible with `L1`) | | | no |
| `U1` | straight | 10.5 | 14.0 | `L1` | `switch` | 4.0 | yes |
| `U2` | left | 12.0 | 16.2 | `U1` | `same_lane` | 2.2 | yes |

`crossing_time = 2.2`; `switch_time = 4.0 - 2.2 = 1.8` (within `1e-9`). Pairing `U1`
with `R1`, the previous entry, would give `3.0 - 2.2 = 0.8`.

## Properties (useful for tests)
- `crossing_time > 0` and `switch_time >= 0`; a run with `n` entered cars adds
  at most `n - 1` samples in total; `compute_calibration` never modifies `logs`.
- Adding the same constant to every time of a run never changes the result
  (only differences between times are used).
- `load_calibration(save_calibration(v)) == v`.
- On one-way roads, the front car is always the previous entry.
- With SUMO (`@pytest.mark.sumo`): a small `main` run (one rate, one seed, 20
  cars, `min_samples = 1`, temporary `--out`), with and without `--two-way`, writes a
  file that `load_calibration` reads, with `crossing_time > 0`.

## Changes to other specs (to agree first)
1. [fitness.md](fitness.md): its table says `crossing_time` will be computed by
   `sumo_env` "from speed and length"; replace with "measured by
   `calibration.md`, passed in by the scripts".
2. The run script ([controller.md](controller.md), still to specify) and the
   dataset script read the values with `load_calibration`.
3. Suggestion: a test that `DEFAULT_CROSSING_TIME` equals the default
   `crossing_time` of `generate_batch`, so the placeholders never drift apart.

## Suggested tickets
The functions and the script already exist for one-way roads. For Stage 2:
1. Two-way calibration: the front car in `compute_calibration`, and `--two-way` in the
   script.
   Files: `src/aim/calibration.py`, `scripts/calibrate.py`,
   `tests/test_calibration.py`, `tests/test_calibrate_script.py`.
   Depends on: `compatibility`, and the two-way network, generator, `SumoEnv` and
   controller, as in [run.md](run.md).
   Every existing test keeps passing unchanged, except in
   `tests/test_calibrate_script.py`:
   - `test_calibrate_cli_defaults_and_custom_args`: the parsed defaults now have
     `"out": None` and `"two_way": False`;
   - the fakes of `generate_batch` and `write_routes` accept `two_way`.
2. Then the team runs `python scripts/calibrate.py` and
   `python scripts/calibrate.py --two-way`, and commits the two files of `results/`.

## Not in this spec
- **The analysis of the two-way samples:** stopped and moving cars, every pair of
  movements, histograms:
  [calibration_two_way.ipynb](../analysis/calibration_two_way.ipynb). Still to do: the
  model error `entry_time - planned_entry_time` in runs with the calibrated values.
- Several vehicle types.
- Traffic-light baseline: `baseline_lights.md`.
