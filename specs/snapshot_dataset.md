# Snapshot dataset: recording and labelling live SUMO snapshots

Records live decision snapshots during SUMO controller runs, filters out trivial
ones, labels each snapshot with the exact optimum (brute force) or the GA, and
saves a JSONL table directly usable to train and evaluate the Seq2Seq model.
Covers Stage 2 (two-way roads, `two_way=True`) and Stage 1 (one-way roads,
`two_way=False`). Builds on [model.md](model.md), [encoding.md](encoding.md),
[fitness.md](fitness.md), [ga.md](ga.md), [brute_force.md](brute_force.md),
[dataset.md](dataset.md), [controller.md](controller.md), [kpis.md](kpis.md)
and [run.md](run.md).

Why live snapshots instead of only [dataset.md](dataset.md)'s synthetic batches:
in a live SUMO run, replanning happens mid-run with already-held vehicles and
committed vehicles occupying junction `J`. `ready_vehicles` shifts and clusters
ready times in ways that empty-junction `t = 0` Poisson batches do not match.
Training on live snapshots matches the exact input distribution Seq2Seq will see
inside `solve_snapshot`.

Code is split by concern:
- `src/aim/controller.py` (logging-only extension of
  [controller.md](controller.md)): `SnapshotRecord`,
  `ControllerConfig.record_snapshots`, `ControllerConfig.two_way`,
  `RunResult.two_way`, `RunResult.snapshot_log`, and writing
  `<run_dir>/snapshots.jsonl` in `save_run_logs`;
- `src/aim/runner.py` and `scripts/run_sumo.py` (logging-only extension of
  [run.md](run.md)): `record_snapshots` flag and `two_way` metadata forwarded
  to `ControllerConfig`;
- `src/aim/snapshot_dataset.py`: reads raw `snapshots.jsonl` + `run.json`,
  normalizes times, filters, deduplicates, labels (brute force vs GA), and
  builds the JSONL dataset (reusing `save_dataset` and `load_dataset` from
  `src/aim/dataset.py`);
- `scripts/collect_snapshots.py`: lightweight CLI running `run_one` over a grid
  of methods, seeds and arrival rates with `record_snapshots=True`, then
  building the labelled JSONL file.

## 1. Raw snapshots recorded during SUMO runs
In `src/aim/controller.py` (see also [controller.md](controller.md)):

### `SnapshotRecord`
Frozen dataclass representing the exact input and live decision of one replan
(step 6 of `run_controller`):

| Field | Type | Meaning |
|---|---|---|
| `run_id` | `str` | links the snapshot to `run.json` and `decisions.csv` |
| `decision_index` | `int` | 0-based replan index within the run (`len(decision_log)` before append) |
| `time` | `float` | simulation time `t` of the replan (s) |
| `switch_time` | `float` | `config.switch_time` used for `ready_vehicles` and the solver (s) |
| `objective` | `str` | `config.objective` used by the live solver |
| `uncommitted` | `tuple[Vehicle, ...]` | uncommitted cars with their original frozen `arrival_time`s |
| `ready` | `tuple[Vehicle, ...]` | exact output of `ready_vehicles(uncommitted, ...)` passed to the solver |
| `solver` | `str` | live solver that ran (`"fcfs"`, `"ga"` or `"brute_force"`) |
| `code` | `str` | passing-order code returned by the live solver |
| `decision_time_s` | `float` | wall-clock duration of the live solver call (s) |

### Recording and saving rules
- `ControllerConfig` gains two optional fields at the end:
  - `record_snapshots: bool = False` (must be `bool`, else `ValueError` naming
    `record_snapshots`);
  - `two_way: bool | None = None` (metadata copied into `RunResult` and
    `run.json`, never alters controller logic; must be `None` or `bool`, else
    `ValueError` naming `two_way`).
- `RunResult` gains two optional fields at the end with defaults (preserving
  compatibility with `run_baseline` and existing callers):
  - `two_way: bool | None = None`;
  - `snapshot_log: list[SnapshotRecord] = field(default_factory=list)`.
- In `run_controller` step 6: when `cfg.record_snapshots` is `True`, append one
  `SnapshotRecord` right after `solve_snapshot`. Recording **never** changes
  `ready`, `plan_order`, `decision_log`, release timing, or RNG state.
- In `save_run_logs`:
  - always writes the 4 existing files (`vehicles.csv`, `queues.csv`,
    `decisions.csv`, `run.json`, with `"two_way": result.two_way` added to
    `run.json`);
  - if `result.snapshot_log` is non-empty, also writes
    `<run_dir>/snapshots.jsonl` (one JSON object per line, UTF-8, overwriting
    any existing file) and includes `"snapshots": snapshots_path` in the
    returned dict;
  - if `result.snapshot_log` is empty, does **not** create `snapshots.jsonl` and
    returns only the original 4 keys (`vehicles`, `queues`, `decisions`, `run`).
- Each JSON line in `snapshots.jsonl` serializes `uncommitted` and `ready` as
  lists of vehicle dicts
  (`{"id", "lane", "movement", "arrival_time", "crossing_time"}`), using
  standard `json.dumps` (Python floats retain full IEEE-754 precision).
- `run_one` ([run.md](run.md)) gains `record_snapshots: bool = False`:
  - validates `isinstance(record_snapshots, bool)`, else raises `ValueError`
    naming `record_snapshots`;
  - raises `ValueError` naming `record_snapshots` if `record_snapshots=True` is
    passed with `method="traffic_lights"` (a traffic light makes no decisions);
  - forwards `record_snapshots=record_snapshots` and `two_way=two_way` to
    `ControllerConfig` for controller methods;
  - does **not** alter `run_id` (same rule as `gui`).

## 2. Relative-time normalization
In `src/aim/snapshot_dataset.py`:

`normalize_snapshot_vehicles(ready: list[Vehicle], snapshot_time: float) -> list[Vehicle]`

Shifts every ready vehicle's `arrival_time` by `-snapshot_time` so the snapshot
starts at `t_rel = 0.0`:
1. Validates `snapshot_time` is finite and `>= 0.0` (else `ValueError` naming
   `snapshot_time`).
2. For each `v` in `ready`:
   - `rel = v.arrival_time - snapshot_time`;
   - if `rel < -1e-9`, raises `ValueError` naming `ready` (in a valid snapshot,
     `ready_vehicles` guarantees every ready time is `>= snapshot_time`);
   - clamps tiny floating-point noise with `max(0.0, rel)` and builds
     `dataclasses.replace(v, arrival_time=max(0.0, rel))`.
3. Returns the shifted copies in FCFS order of the shifted vehicles
   (`decode(fcfs(shifted), shifted)`), matching [dataset.md](dataset.md#records).

Why relative times:
- Shifting every car by the same constant `-snapshot_time` shifts every
  scheduled `entry_time` and `release_time` by `-snapshot_time`, leaves every
  `waiting_time` unchanged, and preserves the **exact ranking** of all valid
  codes for both `"clearing_time"` and `"average_waiting_time"`.
- `clearing_time` becomes the actual time to clear the snapshot from `now`, so
  `gain_pct` is not diluted by how late in the simulation the snapshot occurred
  (e.g. `t = 200 s`), and feature magnitudes match [dataset.md](dataset.md).
- Because `snapshot_time` is stored in every row, the original absolute ready
  times remain recoverable as `v["arrival_time"] + row["snapshot_time"]`.

## 3. Reading raw run snapshots
In `src/aim/snapshot_dataset.py`:

`load_raw_snapshots(run_dir: str | Path) -> tuple[dict[str, Any], list[SnapshotRecord]]`

Reads `<run_dir>/run.json` and `<run_dir>/snapshots.jsonl`:
- raises `FileNotFoundError` if either file is missing;
- parses `run.json` into `run_meta` and reconstructs each non-empty JSONL line
  into a `SnapshotRecord` (converting each vehicle dict back into a `Vehicle`);
- validates that every `Vehicle` is valid and `decision_index >= 0` (else
  `ValueError`).

## 4. Labelling one snapshot (GA vs brute force)
In `src/aim/snapshot_dataset.py`:

Constants:
- `LABEL_MODES: tuple[str, ...] = ("hybrid", "both")`
- `DEFAULT_BRUTE_FORCE_MAX_CODES: int = HYBRID_MAX_CODES` (`10_000`, imported
  from `aim.controller`)
- `DEFAULT_MIN_CARS: int = 2`
- `DEFAULT_MIN_CODES: int = 2`

`label_snapshot(snapshot: SnapshotRecord, run_meta: dict[str, Any], *, objective: str | None = None, switch_time: float | None = None, ga_config: GAConfig | None = None, brute_force_max_codes: int = DEFAULT_BRUTE_FORCE_MAX_CODES, label_mode: str = "hybrid", ga_seed: int | None = None) -> dict[str, Any]`

Always relabels offline from `snapshot.ready` (never copies `snapshot.code`
as the training label) so labels are homogeneous across source controllers and
reproducible from a fixed configuration.

Steps:
1. Validate inputs:
   - `label_mode` in `LABEL_MODES`, else `ValueError` naming `label_mode`;
   - `brute_force_max_codes` is an `int >= 1` (not `bool`), else `ValueError`
     naming `brute_force_max_codes`;
   - `eff_objective = snapshot.objective if objective is None else objective`
     (must be in `OBJECTIVES`, else `ValueError` naming `objective`);
   - `eff_switch_time = snapshot.switch_time if switch_time is None else switch_time`
     (must be finite and `>= 0`, else `ValueError` naming `switch_time`);
   - `ga_seed` is `None` or an `int` (not `bool`), else `ValueError` naming
     `ga_seed`.
2. Normalize vehicles:
   `vehicles = normalize_snapshot_vehicles(list(snapshot.ready), snapshot.time)`.
3. Compute `n_cars = len(vehicles)` and `n_codes = count_codes(vehicles)`.
4. Compute FCFS on `vehicles`:
   `fcfs_code = fcfs(vehicles)` and
   `fcfs_fitness = evaluate(fcfs_code, vehicles, eff_objective, eff_switch_time)`.
5. Determine effective GA config (used whenever the GA runs):
   - deterministic seed: if `ga_seed is None`,
     `eff_seed = int(run_meta.get("seed", 0)) * 100_000 + snapshot.decision_index`;
     else `eff_seed = ga_seed`;
   - `eff_ga = dataclasses.replace(ga_config or GAConfig(), objective=eff_objective, switch_time=eff_switch_time, seed=eff_seed)`.
6. Solve according to `label_mode` and `use_bf = (n_codes <= brute_force_max_codes)`:
   - If `label_mode == "hybrid"`:
     - when `use_bf`: time `bf = brute_force(vehicles, eff_objective, eff_switch_time, max_codes=brute_force_max_codes)`.
       Set `label_source = "brute_force"`, `best_code = optimal_code = bf.best_code`,
       `best_fitness = optimal_fitness = bf.best_fitness`,
       `ga_is_optimal = None` (the GA did not run, aligned with
       [dataset.md](dataset.md#records)), `ga_config_out = None`,
       `label_runtime_s = bf_runtime_s`.
     - when not `use_bf`: run `ga = run_ga(vehicles, eff_ga)`.
       Set `label_source = "ga"`, `best_code = ga.best_code`,
       `best_fitness = ga.best_fitness`, `optimal_code = None`,
       `optimal_fitness = None`, `ga_is_optimal = None`,
       `ga_config_out = dataclasses.asdict(eff_ga)`,
       `label_runtime_s = ga.runtime_s`.
   - If `label_mode == "both"`:
     - always run `ga = run_ga(vehicles, eff_ga)` and set
       `ga_config_out = dataclasses.asdict(eff_ga)`;
     - when `use_bf`: also time
       `bf = brute_force(vehicles, eff_objective, eff_switch_time, max_codes=brute_force_max_codes)`.
       Set `label_source = "brute_force"`,
       `best_code = optimal_code = bf.best_code`,
       `best_fitness = optimal_fitness = bf.best_fitness` (the training target
       is always the exact optimum when known),
       `ga_is_optimal = abs(ga.best_fitness - bf.best_fitness) <= 1e-9`,
       `label_runtime_s = ga.runtime_s + bf_runtime_s`.
     - when not `use_bf`: set `label_source = "ga"`,
       `best_code = ga.best_code`, `best_fitness = ga.best_fitness`,
       `optimal_code = None`, `optimal_fitness = None`,
       `ga_is_optimal = None`, `label_runtime_s = ga.runtime_s`.
7. Infer `two_way`:
   - `bool(run_meta["two_way"])` if `"two_way"` is present and not `None` in
     `run_meta`;
   - otherwise `True` if `snapshot.run_id.startswith("two_way-")` or any vehicle
     has `lane in ("R", "D")` or `movement != "straight"`, else `False`.
8. Compute
   `gain_pct = 0.0 if fcfs_fitness == 0 else 100.0 * (fcfs_fitness - best_fitness) / fcfs_fitness`.
9. Return one record dict with the columns below.

### Dataset schema and backward compatibility with `dataset.md`
Every core column name and type matches [dataset.md](dataset.md#records) so
`seq2seq.md` can read synthetic (`dataset.md`) and live (`snapshot_dataset.md`)
JSONL files with the same loader (`load_dataset` from `src/aim/dataset.py`):

| Column | Type | Shared with `dataset.md`? | Meaning |
|---|---|---|---|
| `id` | `str` | yes | `f"{snapshot.run_id}-d{snapshot.decision_index}"` (unique across runs) |
| `source` | `str` | snapshot-specific | `"sumo_snapshot"` |
| `run_id` | `str` | snapshot-specific | source SUMO run identifier (grouping key for train/val/test split) |
| `source_method` | `str` | snapshot-specific | `run_meta["method"]` (`"fcfs"`, `"ga"`, `"hybrid"`) |
| `seed` | `int` | yes | scenario seed from `run_meta["seed"]` |
| `decision_index` | `int` | snapshot-specific | 0-based replan index within the run |
| `snapshot_time` | `float` | snapshot-specific | simulation time `t` of the snapshot (s) |
| `n_cars` | `int` | yes | number of uncommitted cars in the snapshot |
| `n_codes` | `int` | snapshot-specific | `count_codes(vehicles)` |
| `two_way` | `bool` | yes (Stage 2) | `True` for two-way (Stage 2), `False` for one-way (Stage 1) |
| `arrival_rate` | `float \| None` | yes | demand metadata from `run_meta["arrival_rate"]` |
| `crossing_time` | `float \| None` | yes | `vehicles[0].crossing_time` (`None` if empty) |
| `switch_time` | `float` | yes | effective `switch_time` used for labelling (s) |
| `objective` | `str` | yes | effective `objective` used for labelling |
| `vehicles` | `list[dict]` | yes | relative-time `ready` vehicles in FCFS order (`{"id", "lane", "movement", "arrival_time", "crossing_time"}`) |
| `fcfs_code` | `str` | yes | `fcfs(vehicles)` on the normalized ready snapshot |
| `fcfs_fitness` | `float` | yes | fitness of `fcfs_code` |
| `best_code` | `str` | yes | **training target**: exact optimum when `label_source == "brute_force"`, else GA `best_code` |
| `best_fitness` | `float` | yes | fitness of `best_code` |
| `gain_pct` | `float` | yes | `100 * (fcfs_fitness - best_fitness) / fcfs_fitness` (`0.0` if `fcfs_fitness == 0`) |
| `label_source` | `str` | snapshot-specific | `"brute_force"` or `"ga"` |
| `optimal_code` | `str \| None` | yes | brute-force `best_code` when `n_codes <= brute_force_max_codes`, else `None` |
| `optimal_fitness` | `float \| None` | yes | brute-force `best_fitness`, else `None` |
| `ga_is_optimal` | `bool \| None` | yes | `None` when either the GA or brute force did not run (always `None` in `"hybrid"` mode); `abs(ga.best_fitness - optimal_fitness) <= 1e-9` in `"both"` mode when brute force ran |
| `live_solver` | `str` | snapshot-specific | solver that actually ran during SUMO (`snapshot.solver`) |
| `live_code` | `str` | snapshot-specific | code returned live during SUMO (`snapshot.code`) |
| `label_runtime_s` | `float` | snapshot-specific | wall-clock time spent labelling this snapshot (s) |
| `ga_config` | `dict \| None` | yes | effective GA config dict when the GA ran, else `None` |

`SNAPSHOT_COLUMNS: tuple[str, ...]` defines this exact column order.

Note on `dataset.md` compatibility:
- Reading either file with `aim.dataset.load_dataset(path)` works identically.
- `vehicles` has the exact same list-of-dicts format
  (`[Vehicle(**v) for v in row["vehicles"]]`).
- `best_code` is always a valid target code for `vehicles`, and `optimal_code`
  is non-null whenever exact brute force ran.
- Stage-1 snapshots (`two_way=False`) have lanes in `STAGE1_LANES` and
  `movement="straight"`; Stage-2 snapshots (`two_way=True`) have lanes in
  `LANES` and all three movements.

## 5. Building, filtering and saving the snapshot dataset
In `src/aim/snapshot_dataset.py`:

`build_snapshot_dataset(run_dirs: Sequence[str | Path], *, min_cars: int = DEFAULT_MIN_CARS, max_cars: int | None = None, min_codes: int = DEFAULT_MIN_CODES, deduplicate: bool = True, objective: str | None = None, switch_time: float | None = None, ga_config: GAConfig | None = None, brute_force_max_codes: int = DEFAULT_BRUTE_FORCE_MAX_CODES, label_mode: str = "hybrid") -> pd.DataFrame`

Steps:
1. Validate parameters:
   - `min_cars` is an `int >= 0` (not `bool`), else `ValueError` naming
     `min_cars`;
   - `max_cars` is `None` or an `int >= min_cars` (not `bool`), else
     `ValueError` naming `max_cars`;
   - `min_codes` is an `int >= 1` (not `bool`), else `ValueError` naming
     `min_codes`;
   - `deduplicate` is `bool`, else `ValueError` naming `deduplicate`;
   - `objective` (if not `None`), `switch_time` (if not `None`), `label_mode`,
     and `brute_force_max_codes` validated as in `label_snapshot`.
2. Initialize `seen_keys: set[tuple[Any, ...]] = set()` and `rows: list[dict[str, Any]] = []`.
3. For each `run_dir` in `run_dirs` (in caller order):
   - call `run_meta, snapshots = load_raw_snapshots(run_dir)`;
   - for each `snap` in `snapshots`:
     - normalize ready vehicles:
       `vehicles = normalize_snapshot_vehicles(list(snap.ready), snap.time)`;
     - skip if `len(vehicles) < min_cars`, or
       (`max_cars is not None` and `len(vehicles) > max_cars`), or
       `count_codes(vehicles) < min_codes` (with default `min_codes=2`,
       single-lane and 1-car trivial snapshots are dropped);
     - resolve effective `eff_objective`, `eff_switch_time`, and `two_way` (same
       rules as `label_snapshot`);
     - if `deduplicate` is `True`: build the canonical key
       `(two_way, round(eff_switch_time, 9), eff_objective, tuple((v.lane, v.movement, round(v.arrival_time, 2), round(v.crossing_time, 4)) for v in vehicles))`
       (in FCFS order, ignoring vehicle IDs, and scoped by
       `(two_way, switch_time, objective)` so runs with different settings are
       never merged); if already in `seen_keys`, skip; otherwise add it;
     - call `label_snapshot(snap, run_meta, objective=objective, switch_time=switch_time, ga_config=ga_config, brute_force_max_codes=brute_force_max_codes, label_mode=label_mode)`
       and append the row to `rows`.
4. Return `pd.DataFrame(rows, columns=list(SNAPSHOT_COLUMNS))` (empty DataFrame
   with `SNAPSHOT_COLUMNS` if no snapshot passes filters).

Saving and loading reuse `save_dataset` and `load_dataset` from
`src/aim/dataset.py` (JSONL with `double_precision=15`, `dtype=False`,
`precise_float=True`).

## 6. Lightweight collection script
In `scripts/collect_snapshots.py`, with
`main(argv: Sequence[str] | None = None) -> int`:

Follows [specs/README.md](README.md): launches every SUMO simulation through
`run_one(..., record_snapshots=True)` — never calls `build_network`, `SumoEnv`,
or `run_controller` directly.

CLI arguments:
- `--methods`: `nargs="+"`, choices `("fcfs", "ga", "hybrid")`, default
  `["hybrid"]` (e.g. `--methods hybrid` or `--methods hybrid fcfs`);
- `--arrival-rates`: `nargs="+"`, `type=float`, default `[0.1, 0.15, 0.2, 0.25]`;
- `--seeds`: `nargs="+"`, `type=int`, default `[0, 1, 2, 3, 4]`;
- `--n-cars`: `type=int`, default `60`;
- `--two-way`: `action="store_true"` (same calibration file lookup as
  `scripts/run_sumo.py`: `CALIBRATION_TWO_WAY_PATH` vs `CALIBRATION_PATH`);
- `--placeholder-values`: `action="store_true"` (use `DEFAULT_CROSSING_TIME`
  and `SWITCH_TIME`, useful before `calibration_two_way.json` is generated);
- `--min-cars`: `type=int`, default `2`;
- `--max-cars`: `type=int`, default `None`;
- `--min-codes`: `type=int`, default `2`;
- `--no-deduplicate`: `action="store_true"` (passes `deduplicate=False`);
- `--brute-force-max-codes`: `type=int`, default `10_000`;
- `--label-mode`: choices `("hybrid", "both")`, default `"hybrid"`;
- `--strict`: `action="store_true"` (raise `RuntimeError` naming `run_id` if
  any run reports `collisions > 0` or `teleports > 0`; without `--strict`, log
  a warning and exclude the corrupted run from `run_dirs`);
- `--out`: `type=Path`, default `None` (resolves to
  `Path("data/snapshots_two_way.jsonl")` when `--two-way` is set, else
  `Path("data/snapshots_one_way.jsonl")`).

Steps:
1. Resolve `(crossing_time, switch_time)` identically to `scripts/run_sumo.py`
   (`--placeholder-values` or `load_calibration(...)`), and resolve `out_path`.
2. For each `method` in `--methods`, `rate` in `--arrival-rates`, `seed` in
   `--seeds`:
   - call
     `result = run_one(method, seed=seed, arrival_rate=rate, crossing_time=crossing_time, switch_time=switch_time, n_cars=n_cars, two_way=two_way, record_snapshots=True)`;
   - if `result.collisions > 0 or result.teleports > 0`:
     - if `--strict`, raise `RuntimeError` naming `result.run_id`;
     - else log a warning and skip this run;
   - otherwise append `Path(LOGS_DIR) / result.run_id` to `run_dirs`.
3. Call `df = build_snapshot_dataset(run_dirs, min_cars=..., max_cars=..., min_codes=..., deduplicate=not args.no_deduplicate, brute_force_max_codes=..., label_mode=...)`
   and `save_dataset(df, out_path)`.
4. Print a concise summary: runs executed / kept, snapshots kept, brute-force vs
   GA label counts, `n_cars` min/max, mean `gain_pct`, and `out_path`. Return
   `0`.

## 7. Rules
- `record_snapshots=True` must **never** alter the simulation trajectory,
  `decision_log`, `vehicle_log`, `queue_log`, or `run_id`.
- `label_snapshot` and `build_snapshot_dataset` never mutate their inputs and
  never import `traci` or SUMO.
- Invalid arguments always raise `ValueError` naming the parameter.
- Missing files raise `FileNotFoundError`.
- Empty `run_dirs` returns an empty DataFrame with
  `list(df.columns) == list(SNAPSHOT_COLUMNS)`.
- **Data-leakage rule for `seq2seq.md`:** consecutive snapshots from the same
  SUMO run share overlapping vehicles. Train / validation / test splits **must**
  be grouped by `run_id` (or by `seed` when multiple methods share the same
  scenarios), never split randomly across rows.

## 8. Worked example (Stage 2)
Run `two_way-hybrid-r0.2-n60-ct2-st1-s3` (`two_way=True`, `crossing_time=2.0`,
`switch_time=1.0`, `objective="clearing_time"`).

At `t = 20.0` (`decision_index = 5`), `L1` (`L straight`) is inside junction `J`
(`entry = 19.0`, `release = 21.0`). Four uncommitted cars are waiting:

| Car | Lane | Movement | Original `arrival_time` | `ready` at `t = 20.0` | Shifted (`ready - 20.0`) |
|---|---|---|---|---|---|
| `R1` | `R` | `straight` | `20.2` | `20.2` (compatible with `L1`) | `0.2` |
| `L2` | `L` | `straight` | `20.8` | `21.0` (same lane as `L1`) | `1.0` |
| `U1` | `U` | `straight` | `20.5` | `22.0` (conflicts with `L1`: `21.0 + 1.0`) | `2.0` |
| `R2` | `R` | `straight` | `22.5` | `22.5` (compatible with `L1`, behind `R1`) | `2.5` |

Labelling this snapshot with `label_mode="hybrid"`,
`brute_force_max_codes=10_000`:
- `n_cars = 4`, `n_codes = 4! / (2! * 1! * 1!) = 12 <= 10_000` -> brute force
  runs.
- `vehicles` (FCFS order of shifted ready times):
  `[R1 (0.2), L2 (1.0), U1 (2.0), R2 (2.5)]`.
- `fcfs_code = "RLUR"`, `fcfs_fitness = 9.0`
  (`R1: 0.2-2.2`, `L2: 1.0-3.0`, `U1: 4.0-6.0`, `R2: 7.0-9.0`).
- Brute force finds `"LRRU"`
  (`L2: 1.0-3.0`, `R1: 0.2-2.2`, `R2: 2.5-4.5`, `U1: 5.5-7.5`), tying `"RLRU"`
  and `"RRLU"` at `7.5` and winning alphabetically:
  - `label_source = "brute_force"`
  - `best_code = optimal_code = "LRRU"`
  - `best_fitness = optimal_fitness = 7.5`
  - `ga_is_optimal = None` (the GA did not run in `"hybrid"` mode)
  - `ga_config = None`
  - `gain_pct = 100 * (9.0 - 7.5) / 9.0 = 16.6667` (`16.666666...`)
  - `id = "two_way-hybrid-r0.2-n60-ct2-st1-s3-d5"`, `snapshot_time = 20.0`,
    `two_way = True`.

Shifting by `-20.0` keeps `gain_pct = 16.67%` meaningful (without shifting,
`clearing_time` would be `29.0` vs `27.5`, diluting `gain_pct` to `5.17%`),
while producing the exact same optimal code `"LRRU"`.

## 9. Properties (useful for tests)
Without SUMO installed:
- Running `run_controller` on a fake `SumoEnv` with `record_snapshots=True` vs
  `record_snapshots=False` produces identical `vehicle_log`, `queue_log` and
  `decision_log`; `len(snapshot_log) == len(decision_log)` when enabled, and
  `snapshot_log == []` when disabled.
- `save_run_logs` writes `snapshots.jsonl` if and only if `snapshot_log` is
  non-empty, writes `"two_way"` in `run.json`, and `load_raw_snapshots`
  round-trips every `SnapshotRecord` exactly.
- `normalize_snapshot_vehicles` never mutates `ready`; every output
  `arrival_time >= 0.0`; `evaluate(code, shifted, obj, st)` equals
  `evaluate(code, ready, obj, st) - snapshot_time` for `"clearing_time"` and
  equals `evaluate(code, ready, obj, st)` for `"average_waiting_time"`, for
  every valid code.
- `label_snapshot` guarantees `best_code` is valid for `vehicles`,
  `best_fitness <= fcfs_fitness + 1e-9`, `gain_pct >= 0.0`, and
  `label_source == "brute_force"` iff
  `count_codes(vehicles) <= brute_force_max_codes`.
- In `"hybrid"` mode, `ga_is_optimal is None` always, and `ga_config is None`
  iff `label_source == "brute_force"`. In `"both"` mode, `ga_config` is always
  populated and `ga_is_optimal` is a `bool` iff brute force ran.
- Same snapshot + config always produces the exact same `best_code` and
  `best_fitness` (deterministic).
- `build_snapshot_dataset` filters out all snapshots with `n_cars < min_cars`,
  `n_cars > max_cars`, or `n_codes < min_codes`; with `deduplicate=True`, no
  two rows share the same
  `(two_way, switch_time, objective, rounded vehicle sequence)` key, while two
  snapshots with the same vehicles under different `switch_time` or `objective`
  are both kept.
- Round-trip `load_dataset(save_dataset(df, path))` preserves all columns,
  types, `vehicles` dicts, codes, and floats within `1e-9`.
- `scripts/collect_snapshots.py` tested with mocked `run_one` and
  `load_calibration` (no SUMO required): checks `--methods`, `--strict`,
  default `--out` with and without `--two-way`, and `--no-deduplicate`.

With SUMO installed (`@pytest.mark.sumo`):
- `run_one("hybrid", seed=0, arrival_rate=0.2, crossing_time=2.0, switch_time=1.0, n_cars=20, two_way=True, record_snapshots=True)`
  writes `snapshots.jsonl` with `len(snapshot_log) == len(decision_log)` and
  `"two_way": true` in `run.json`, and `build_snapshot_dataset([run_dir])`
  produces a non-empty valid DataFrame.

## 10. Storage and dependencies
- Raw per-run snapshots: `sumo_output/<run_id>/snapshots.jsonl` (already ignored
  by git via `sumo_output/`).
- Labelled datasets: `data/<name>.jsonl` (already ignored by git via `data/`).
- Typical size: ~1-2 KB per snapshot; 50 runs x ~50 non-trivial snapshots ~=
  2,500 snapshots ~= 4 MB JSONL, labelled in ~1-2 minutes on CPU.
- Dependencies: Python standard library + `pandas` (already in
  `requirements.txt`). No new dependency required.

## 11. Suggested tickets
1. **Controller snapshot recording:** `SnapshotRecord`,
   `ControllerConfig.record_snapshots`, `ControllerConfig.two_way`,
   `RunResult.two_way`, `RunResult.snapshot_log`, passive capture in
   `run_controller`, optional `snapshots.jsonl` and `"two_way"` in
   `save_run_logs`.
   Files: `src/aim/controller.py`, `tests/test_controller.py`.
   Spec: `specs/snapshot_dataset.md#1-raw-snapshots-recorded-during-sumo-runs`
   and [controller.md](controller.md).
   Existing test impact: `test_constants_and_frozen_dataclasses_match_spec`
   gains `("record_snapshots", False)` and `("two_way", None)` on
   `ControllerConfig`, and `("two_way", None)` and `snapshot_log` on
   `RunResult`; `run.json` tests gain `"two_way"`.
2. **Runner `record_snapshots` plumbing:** `record_snapshots` and `two_way`
   metadata forwarding in `run_one`, and `--record-snapshots` in
   `scripts/run_sumo.py`.
   Files: `src/aim/runner.py`, `scripts/run_sumo.py`, `tests/test_runner.py`.
   Spec: [run.md](run.md).
   Depends on: ticket 1.
3. **Snapshot dataset builder & labeller:** `normalize_snapshot_vehicles`,
   `load_raw_snapshots`, `label_snapshot`, `build_snapshot_dataset`.
   Files: `src/aim/snapshot_dataset.py`, `tests/test_snapshot_dataset.py`.
   Spec: `specs/snapshot_dataset.md#2-relative-time-normalization` through
   `#5-building-filtering-and-saving-the-snapshot-dataset`.
   Depends on: ticket 1. Runs without SUMO.
4. **Lightweight snapshot collection CLI:** `scripts/collect_snapshots.py` and
   its unit + `@pytest.mark.sumo` tests.
   Files: `scripts/collect_snapshots.py`, `tests/test_collect_snapshots.py`.
   Spec: `specs/snapshot_dataset.md#6-lightweight-collection-script`.
   Depends on: tickets 2 and 3.

## 12. Not in this spec
- Train/validation/test grouped split, feature encoding, neural architecture,
  training loop, constrained decoding, and live `"seq2seq"` controller method:
  [seq2seq.md](seq2seq.md).
- Offline & SUMO evaluation of Seq2Seq (exact match, valid-code rate, gap vs
  GA/optimal, inference latency, SUMO KPIs): [seq2seq_eval.md](seq2seq_eval.md).
- Large-scale final benchmark runs and statistical tests for the report:
  `experiments.md`.
- Stage-2 synthetic `src/aim/dataset.py` update (ticket 2 of
  [dataset.md](dataset.md)): independent ticket, out of scope here.
