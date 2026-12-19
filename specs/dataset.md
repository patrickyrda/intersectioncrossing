# Dataset: random instances and their solutions

Builds many random instances (batches of cars), each solved by FCFS, the GA
and, when small enough, brute force: the offline evaluation of the GA and the
labelling pipeline. Live snapshots recorded in SUMO are the main source of
Seq2Seq training data (snapshot-dataset spec, later). One instance becomes one
row of a table, saved as a JSONL file. Stage 1 only.

Code is split by concern:
- `src/aim/generator.py`: creates random instances (plain Python, no pandas);
- `src/aim/dataset.py`: turns instances into rows, builds the table, saves and
  loads it (pandas, used only here).

## Instance generator
`generate_batch(n_cars: int, seed: int, arrival_rate: float = 0.2, crossing_time: float = 2.0) -> list[Vehicle]`
in `src/aim/generator.py`.

Arrivals follow a **Poisson process**: cars arrive at random, independently of
each other, on average `arrival_rate` cars per second **per lane** (0.2 means one
car every 5 s per lane, so 0.4 cars per second in total). The gaps between cars
are random: often short, sometimes long. With 2 s crossings and 1 s switches,
0.2 is close to what the intersection can absorb, so queues form and the order
matters.

Steps, with one `rng = random.Random(seed)`:
1. start at `t = 0.0`; for each car, in this order:
   - add a random gap: `t += rng.expovariate(arrival_rate * len(LANES))`;
   - pick its lane: `lane = rng.choice(LANES)`;
2. its `arrival_time` is `t` rounded to 0.01 s; if that is not later than the
   previous car of the **same lane** (possible after rounding), use that car's
   time + 0.01 instead, so times strictly increase within each lane;
3. its id is the lane label plus its rank in that lane: `L1, L2, ...`, `U1, ...`;
4. `movement = "straight"` and the given `crossing_time` for every car.

Returns the cars in arrival order.

Rules:
- `n_cars` must be `>= 0`, `arrival_rate` finite and `> 0`, `crossing_time` finite
  and `> 0`; otherwise `ValueError` naming the parameter;
- the same arguments always give the same cars.

Example: `generate_batch(5, seed=1)` gives `L1` at 0.36, `U1` at 1.10, `U2` at
4.67, `L2` at 7.31 and `L3` at 7.56 (all with `crossing_time = 2.0`). Exact values
depend on the steps above being followed exactly; tests should mostly check the
properties below.

Properties (useful for tests): exactly `n_cars` cars; unique ids; lanes only from
`LANES`; arrival times `>= 0` and strictly increasing within each lane; same seed
gives the same batch; over many cars, the average gap between two cars of the
same lane is close to `1 / arrival_rate`.

## Records
`make_record(vehicles: list[Vehicle], seed: int, arrival_rate: float, crossing_time: float, ga_config: GAConfig | None = None, brute_force_max: int = 14) -> dict`
in `src/aim/dataset.py` solves one instance and returns one row:
1. `config` is `ga_config` (or `GAConfig()`) with its `seed` replaced by `seed`
   (`dataclasses.replace`), so every row can be reproduced;
2. FCFS: `fcfs(vehicles)` and its fitness with `evaluate`;
3. GA: `run_ga(vehicles, config)`;
4. brute force, only if `len(vehicles) <= brute_force_max`:
   `brute_force(vehicles, config.objective, config.switch_time)`.

The `objective` and `switch_time` used everywhere are those of `config`.

| Column | Type | Meaning |
|---|---|---|
| `id` | `str` | `"n<n_cars>-s<seed>"`, e.g. `"n8-s42"` |
| `seed` | `int` | the instance seed (also the GA seed) |
| `n_cars` | `int` | number of cars |
| `arrival_rate` | `float` | generator parameter |
| `crossing_time` | `float` | generator parameter |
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
Rebuild the cars with `[Vehicle(**v) for v in row["vehicles"]]`.

Properties (useful for tests): `best_fitness <= fcfs_fitness`; the
`optimal_*` columns and `ga_is_optimal` are `None` exactly when
`n_cars > brute_force_max`; when present, `optimal_fitness <= best_fitness`
(within `1e-9`); `ga_config["seed"] == seed`; `gain_pct >= 0`.

## The table
In `src/aim/dataset.py`:

`build_dataset(n_instances: int, n_cars_range: tuple[int, int] = (4, 16), first_seed: int = 0, arrival_rate: float = 0.2, crossing_time: float = 2.0, ga_config: GAConfig | None = None, brute_force_max: int = 14) -> pandas.DataFrame`:
- instance `i` (from 0 to `n_instances - 1`) uses `seed = first_seed + i` and
  `n_cars = low + i % (high - low + 1)`, where `(low, high) = n_cars_range`; so
  the sizes cycle 4, 5, ..., 16, 4, ... and every size gets the same number of
  instances;
- each instance: `generate_batch(n_cars, seed, arrival_rate, crossing_time)`,
  then `make_record(...)`;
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

## For the Seq2Seq model (later)
- **Input:** the `vehicles` list (one step per car). **Target:** `best_code`, or
  `optimal_code` when it exists (to decide in `seq2seq.md`).
- **Split:** not stored here. The Seq2Seq code splits the table into train,
  validation and test with scikit-learn's `train_test_split`, stratified by
  `n_cars`, with a fixed `random_state`.
- Once a dataset file is used for training, do not change it: build a new file
  instead, so the split stays the same.

## Storage and dependencies
- Dataset files go to `data/<name>.jsonl`, and `data/` is in `.gitignore`.
- About 2 KB per instance and 35 ms per instance with the default settings (a
  reference run): 10,000 instances take about 6 minutes and 20 MB.
- `pandas` must be in `requirements.txt` and installed before the table ticket
  (agents cannot install packages).

## Suggested tickets
1. Generator: `generate_batch`. Files: `src/aim/generator.py`,
   `tests/test_generator.py`. Spec: `specs/dataset.md#instance-generator`.
   Depends only on the model.
2. Records: `make_record`. Files: `src/aim/dataset.py`, `tests/test_dataset.py`.
   Spec: `specs/dataset.md#records`. Depends on FCFS, the fitness `evaluate`, the
   GA skeleton and brute force.
3. Table: `build_dataset`, `save_dataset`, `load_dataset`. Same files. Spec:
   `specs/dataset.md#the-table`. Depends on tickets 1 and 2. Before it: add
   `pandas` to `requirements.txt`, install it, and add `data/` to `.gitignore`.

## Not in this spec
- A command-line script to generate big datasets (with the experiments, later).
- The split and the Seq2Seq model (`seq2seq.md`).
- Datasets built from SUMO snapshots (`sumo.md`).
