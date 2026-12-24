# Dataset: random instances and their solutions

Builds many random instances (batches of cars), each solved by FCFS, the GA
and, when small enough, brute force: the offline evaluation of the GA and the
labelling pipeline. Live snapshots recorded in SUMO are the main source of
Seq2Seq training data ([snapshot_dataset.md](snapshot_dataset.md)). One
instance becomes one row of a table, saved as a JSONL file.

Covers Stage 2 (two-way roads: 4 lanes and turns, `two_way=True`) and Stage 1
(one-way roads, straight only, `two_way=False`, the default). Builds on
[model.md](model.md), [fitness.md](fitness.md), [ga.md](ga.md) and
[brute_force.md](brute_force.md).

Code is split by concern:
- `src/aim/generator.py`: creates random instances (plain Python, no pandas);
- `src/aim/dataset.py`: turns instances into rows, builds the table, saves and
  loads it (pandas, used only here).

## Instance generator
`generate_batch(n_cars: int, seed: int, arrival_rate: float = 0.2, crossing_time: float = 2.0, two_way: bool = False, straight: float = 1.0, left: float = 1.0, right: float = 1.0) -> list[Vehicle]`
in `src/aim/generator.py`.

| Parameter | `two_way=False` (Stage 1) | `two_way=True` (Stage 2) |
|---|---|---|
| lanes used | `STAGE1_LANES` | `LANES` |
| movements | always `"straight"` | drawn at random with the weights `straight`, `left`, `right` |

`straight`, `left` and `right` are the relative weights of the three movements,
the same for every lane. The defaults make them equally likely. They do not have
to sum to 1: `rng.choices` normalizes them, as for the GA's
[MutationWeights](ga.md#mutationweights-and-make_mutation). For example,
`straight=60, left=20, right=20` gives 60 % straight, 20 % left and 20 % right.

Arrivals follow a **Poisson process**: cars arrive at random, independently of
each other, on average `arrival_rate` cars per second **per lane** (0.2 means one
car every 5 s per lane, so 0.4 cars per second in total with 2 lanes and 0.8 with
4 lanes). The gaps between cars are random: often short, sometimes long. At
Stage 1, with 2 s crossings and 1 s switches, 0.2 is close to what the
intersection can absorb, so queues form and the order matters.

Steps, with one `rng = random.Random(seed)` and
`lanes = LANES if two_way else STAGE1_LANES`:
1. start at `t = 0.0`; for each car, in this order:
   - add a random gap: `t += rng.expovariate(arrival_rate * len(lanes))`;
   - pick its lane: `lane = rng.choice(lanes)`;
   - pick its movement: if `two_way`,
     `movement = rng.choices(MOVEMENTS, weights=(straight, left, right))[0]`;
     otherwise `movement = "straight"` **without using `rng`**, so a Stage-1 seed
     keeps giving the same cars as before;
2. its `arrival_time` is `t` rounded to 0.01 s; if that is not later than the
   previous car of the **same lane** (possible after rounding), use that car's
   time + 0.01 instead, so times strictly increase within each lane;
3. its id is the lane label plus its rank in that lane: `L1, L2, ...`, `U1, ...`;
4. every car gets the given `crossing_time`, whatever its movement.

Returns the cars in arrival order.

Rules:
- `n_cars` must be `>= 0`, `arrival_rate` finite and `> 0`, `crossing_time` finite
  and `> 0`; otherwise `ValueError` naming the parameter;
- `two_way` must be a `bool`; otherwise `ValueError` naming `two_way`;
- `straight`, `left` and `right` must each be finite and `>= 0`, otherwise
  `ValueError` naming the parameter; their sum must be `> 0`, otherwise
  `ValueError` naming all three. They are checked even when `two_way` is `False`,
  where they have no other effect;
- the same arguments always give the same cars.

Examples (all with `crossing_time = 2.0`):

| Call | Cars, in arrival order |
|---|---|
| `generate_batch(5, seed=1)` | `L1` at 0.36, `U1` at 1.10, `U2` at 4.67, `L2` at 7.31, `L3` at 7.56, all straight |
| `generate_batch(5, seed=1, two_way=True)` | `L1` straight at 0.18, `D1` left at 1.04, `R1` straight at 1.63, `D2` left at 1.67, `L2` right at 3.46 |

Exact values depend on the steps above being followed exactly; tests should
mostly check the properties below.

Properties (useful for tests):
- exactly `n_cars` cars; unique ids; arrival times `>= 0` and strictly increasing
  within each lane; same seed gives the same batch;
- over many cars, the average gap between two cars of the same lane is close to
  `1 / arrival_rate`;
- `two_way=False`: lanes only from `STAGE1_LANES`, every movement `"straight"`;
- `two_way=True`: lanes only from `LANES`; over many cars, the share of each
  movement is close to its weight divided by the sum of the three; a movement
  with weight 0 never appears;
- the weights change only the movements: with the same seed, ids, lanes and
  arrival times stay the same.

## Records
`make_record(vehicles: list[Vehicle], seed: int, arrival_rate: float, crossing_time: float, ga_config: GAConfig | None = None, brute_force_max: int | None = None, two_way: bool = False, straight: float = 1.0, left: float = 1.0, right: float = 1.0) -> dict`
in `src/aim/dataset.py` solves one instance and returns one row:
1. `config` is `ga_config` (or `GAConfig()`) with its `seed` replaced by `seed`
   (`dataclasses.replace`), so every row can be reproduced;
2. FCFS: `fcfs(vehicles)` and its fitness with `evaluate`;
3. GA: `run_ga(vehicles, config)`;
4. brute force, only if `len(vehicles) <= brute_force_max`:
   `brute_force(vehicles, config.objective, config.switch_time)`.

The `objective` and `switch_time` used everywhere are those of `config`.

`brute_force_max = None` means 14 cars when `two_way` is `False` and 10 when it is
`True`. With 4 lanes there are many more codes
([brute_force.md](brute_force.md#how-many-codes-there-are)): at most 25,200 for 10
cars (about 1 s), but up to 1,201,200 for 13 cars, above the `max_codes` limit of
`brute_force`. A larger value given by the caller is used as is, and the
`ValueError` of `brute_force` is not caught.

`arrival_rate`, `crossing_time`, `two_way`, `straight`, `left` and `right` are the
arguments the batch was generated with: they are stored, not checked against
`vehicles`.

| Column | Type | Meaning |
|---|---|---|
| `id` | `str` | `"n<n_cars>-s<seed>"`, e.g. `"n8-s42"` |
| `seed` | `int` | the instance seed (also the GA seed) |
| `n_cars` | `int` | number of cars |
| `arrival_rate` | `float` | generator parameter |
| `crossing_time` | `float` | generator parameter |
| `two_way` | `bool` | generator parameter |
| `movement_weights` | `dict` | generator parameters `{"straight", "left", "right"}`, as given (not normalized); no effect when `two_way` is `False` |
| `switch_time` | `float` | from `config` |
| `objective` | `str` | from `config` |
| `vehicles` | `list[dict]` | the cars in FCFS order, each `{"id", "lane", "movement", "arrival_time", "crossing_time"}` |
| `fcfs_code` | `str` | FCFS code |
| `fcfs_fitness` | `float` | its fitness |
| `best_code` | `str` | GA `best_code` |
| `best_fitness` | `float` | GA `best_fitness` |
| `gain_pct` | `float` | `100 * (fcfs_fitness - best_fitness) / fcfs_fitness`; `0.0` if `fcfs_fitness` is 0 |
| `optimal_code` | `str` or `None` | brute-force `best_code`; `None` above `brute_force_max` cars |
| `optimal_fitness` | `float` or `None` | brute-force `best_fitness`; `None` above `brute_force_max` cars |
| `ga_is_optimal` | `bool` or `None` | `abs(best_fitness - optimal_fitness) <= 1e-9`; `None` above `brute_force_max` cars |
| `top_codes` | `list[list]` | GA `top_codes`, each as `[code, fitness]` |
| `history` | `list[float]` | GA `history` |
| `generations_run` | `int` | from the GA |
| `stop_reason` | `str` | from the GA |
| `runtime_s` | `float` | GA run time |
| `ga_config` | `dict` | `config` as a dict (`dataclasses.asdict`) |

The vehicles are stored inside the row, so a row is a complete example: the
`vehicles` list is the model's input, `best_code` (or `optimal_code`) its target.
Rebuild the cars with `[Vehicle(**v) for v in row["vehicles"]]`, or generate the
same batch again with
`generate_batch(row["n_cars"], row["seed"], row["arrival_rate"], row["crossing_time"], row["two_way"], **row["movement_weights"])`.

Properties (useful for tests): `best_fitness <= fcfs_fitness`; the
`optimal_*` columns and `ga_is_optimal` are `None` exactly when
`n_cars > brute_force_max` (after `None` is replaced by 14 or 10); when present,
`optimal_fitness <= best_fitness`
(within `1e-9`); `ga_config["seed"] == seed`; `gain_pct >= 0`.

## The table
In `src/aim/dataset.py`:

`build_dataset(n_instances: int, n_cars_range: tuple[int, int] = (4, 16), first_seed: int = 0, arrival_rate: float = 0.2, crossing_time: float = 2.0, ga_config: GAConfig | None = None, brute_force_max: int | None = None, two_way: bool = False, straight: float = 1.0, left: float = 1.0, right: float = 1.0) -> pandas.DataFrame`:
- instance `i` (from 0 to `n_instances - 1`) uses `seed = first_seed + i` and
  `n_cars = low + i % (high - low + 1)`, where `(low, high) = n_cars_range`; so
  the sizes cycle 4, 5, ..., 16, 4, ... and every size gets the same number of
  instances;
- each instance: `generate_batch(n_cars, seed, arrival_rate, crossing_time, two_way, straight, left, right)`,
  then `make_record(...)` with the same generator parameters, `ga_config` and
  `brute_force_max`;
- one row per instance, columns in the order of the table above;
- `n_instances >= 0` and `0 <= low <= high`, otherwise `ValueError` naming the
  parameter.

`save_dataset(df: pandas.DataFrame, path: str | Path) -> None`:
- creates the parent folder if needed;
- writes JSONL with `df.to_json(path, orient="records", lines=True, double_precision=15)`.
  The default (10 digits) silently rounds numbers, e.g. `3.141592653589793`
  becomes `3.1415926536`.

`load_dataset(path: str | Path) -> pandas.DataFrame`:
- reads with `pandas.read_json(path, lines=True, dtype=False, precise_float=True)`.
  Without `dtype=False`, pandas changes column types on its own (a column of
  `2.0` comes back as the integer `2`).

After `save_dataset` then `load_dataset`: same columns and rows; strings, ints,
booleans and lists come back unchanged; floats are equal within `1e-9` (compare
with `pytest.approx`); a missing value (`None`) comes back as `NaN`, so test it
with `pandas.isna`, not `is None`.

## For the Seq2Seq model
- **Input:** the `vehicles` list (one step per car). **Target:** `best_code`
  (or `optimal_code` when specified via `target_col` in
  [seq2seq.md](seq2seq.md)). Live SUMO snapshot datasets
  ([snapshot_dataset.md](snapshot_dataset.md)) share these core columns
  (`vehicles`, `best_code`, `optimal_code`, `n_cars`, `two_way`, `switch_time`,
  `objective`) so both sources use the same loader.
- **Split:** not stored here. [seq2seq.md](seq2seq.md#2-grouped-train--validation--test-split)
  splits the table into train, validation and test with pure-Python
  `split_dataset` (grouped by `seed` by default, with a fixed seed; no
  `scikit-learn` required).
- Once a dataset file is used for training, do not change it: build a new file
  instead, so the split stays the same.

## Storage and dependencies
- Dataset files go to `data/<name>.jsonl`, and `data/` is in `.gitignore`.
- About 2 KB per instance and 35 ms per instance with the default settings (a
  reference run): 10,000 instances take about 6 minutes and 20 MB.
- `pandas` must be in `requirements.txt` and installed before the table ticket
  (agents cannot install packages).

## Suggested tickets
The Stage-1 generator, records and table already exist. For Stage 2:
1. Two-way generator: add `two_way`, `straight`, `left` and `right` to
   `generate_batch`. Files: `src/aim/generator.py`, `tests/test_generator.py`.
   Spec: `specs/dataset.md#instance-generator`. Depends on the Stage-2 model.
   Every existing test keeps passing unchanged, except
   `test_generator_reads_stage1_lanes_from_model`: its assert that the generator
   has no `LANES` no longer holds.
2. Two-way dataset: add the same parameters to `make_record` and `build_dataset`,
   the columns `two_way` and `movement_weights`, and `brute_force_max=None`.
   Files: `src/aim/dataset.py`, `tests/test_dataset.py`. Spec:
   `specs/dataset.md#records` and `specs/dataset.md#the-table`. Depends on
   ticket 1 and the Stage-2 fitness. Every existing test keeps passing unchanged,
   except the `COLUMNS` list of `tests/test_dataset.py`, which gets the two new
   columns.

## Not in this spec
- A command-line script to generate big datasets (with the experiments, later).
- Using `two_way=True` batches in SUMO: Stage-2 updates of
  [sumo_network.md](sumo_network.md) (build script) and [run.md](run.md).
- Different movement weights per lane, or a `crossing_time` per movement
  ([calibration.md](calibration.md)).
- The split and the Seq2Seq model ([seq2seq.md](seq2seq.md)).
- Datasets built from live SUMO snapshots
  ([snapshot_dataset.md](snapshot_dataset.md)).
  