# Seq2Seq evaluation and lightweight end-to-end pipeline

Evaluates a trained Seq2Seq checkpoint ([seq2seq.md](seq2seq.md)) both
**offline** on its held-out test split (constrained vs free decoding, exact
match, fitness gap vs FCFS / GA / brute force, inference latency & speedup vs
GA) and **live in SUMO** against FCFS, GA, hybrid and traffic lights on unseen
seeds (via `run_one`, [run.md](run.md), using the KPI names and definitions of
[kpis.md](kpis.md)). Also provides a lightweight MLOps CLI chaining snapshot
collection -> training -> offline evaluation -> optional SUMO evaluation ->
summary report.

Covers Stage 2 (two-way roads) and Stage 1 (one-way roads). Builds on
[model.md](model.md), [encoding.md](encoding.md), [fitness.md](fitness.md),
[ga.md](ga.md), [brute_force.md](brute_force.md), [kpis.md](kpis.md),
[calibration.md](calibration.md), [run.md](run.md),
[snapshot_dataset.md](snapshot_dataset.md) and [seq2seq.md](seq2seq.md).

Code is split by concern:
- `src/aim/seq2seq_eval.py`: leak-free test-split loader, offline evaluator,
  per-run SUMO KPI extractor (`summarize_sumo_run`), live SUMO benchmark
  orchestrator (`evaluate_sumo`), and report writers (`save_eval_report`);
  never imports `traci` and imports `torch` lazily only when loading a
  checkpoint by path (all functions accept a predictor object so unit tests run
  without PyTorch or SUMO);
- `scripts/eval_seq2seq.py`: CLI to evaluate an existing checkpoint offline
  and/or in SUMO;
- `scripts/run_seq2seq_pipeline.py`: lightweight end-to-end MLOps pipeline CLI
  (collect -> train -> offline eval -> optional SUMO eval -> report).

## 1. Leak-free test-split reconstruction
In `src/aim/seq2seq_eval.py`:

`load_test_split(model_dir: str | Path, dataset_path: str | Path | None = None) -> tuple[pd.DataFrame, set[int], dict[str, Any]]`

Reconstructs the exact held-out test split used during training with zero data
leakage:
1. Resolves `model_dir` (accepting either the checkpoint directory or its
   `weights.pt` file, as in `load_seq2seq_predictor`) and reads `config.json`
   and `metrics.json` (raises `FileNotFoundError` if either is missing).
2. Resolves `effective_dataset = Path(dataset_path)` if given, else
   `Path(config["metadata"]["dataset_path"])` (raises `ValueError` naming
   `dataset_path` if neither is available; raises `FileNotFoundError` if the
   file does not exist).
3. Loads `df = load_dataset(effective_dataset)` and re-runs
   `train_df, val_df, test_df = split_dataset(df, val_ratio=tc["val_ratio"], test_ratio=tc["test_ratio"], group_col=tc["group_col"], seed=tc["seed"])`
   using `tc = metrics["train_config"]`.
4. **Integrity check:** verifies that `len(train_df)`, `len(val_df)` and
   `len(test_df)` match `metrics["split_sizes"]`; otherwise raises `ValueError`
   naming `dataset_path` (prevents silent evaluation against an edited or wrong
   dataset file).
5. Collects
   `all_dataset_seeds = {int(s) for s in df["seed"].dropna().unique()}` when
   `"seed"` is in `df.columns` (else empty set) and returns it as the second
   tuple element (blocked by default during live SUMO evaluation so SUMO runs
   use strictly unseen scenarios unless `--allow-seen-seeds` is passed).
6. Returns `(test_df, all_dataset_seeds, meta)` where `meta` carries
   `dataset_path`, `target_col`, `group_col`, `split_seed`, `two_way`,
   `objective`, `switch_time`, and `seen_train_val_seeds`.

If a caller wants to evaluate generalization on a **separate** external test
JSONL (not the training dataset), they pass that DataFrame directly to
`evaluate_offline`.

## 2. Offline evaluation on the test split
In `src/aim/seq2seq_eval.py`:

### `OfflineEvalResult`
Frozen dataclass:
- `model_id: str`
- `n_snapshots: int`
- `n_optimal_available: int` (rows where `optimal_fitness` is present / not NaN)
- `n_ga_benchmarked: int` (rows where `run_ga` was timed live for speed & gap comparison)
- `summary: dict[str, Any]` (flat JSON-serializable metrics dict below)
- `per_snapshot: pd.DataFrame` (one row per evaluated snapshot)

### `evaluate_offline`
`evaluate_offline(predictor: Any, test_df: pd.DataFrame, *, target_col: str = "best_code", ga_benchmark_samples: int = 50, ga_config: GAConfig | None = None, seed: int = 0) -> OfflineEvalResult`

`predictor` is any object exposing `model_id: str` and
`predict_with_mode(vehicles: list[Vehicle], switch_time: float, *, constrained: bool) -> str`
(satisfied by `Seq2SeqPredictor` and by lightweight test fakes).

Validation:
- `test_df` must be non-empty and contain `"vehicles"`, `"switch_time"`,
  `"objective"`, and `target_col`, else `ValueError` naming `test_df` or
  `target_col`;
- `ga_benchmark_samples` is an `int >= 0` (not `bool`), else `ValueError`
  naming `ga_benchmark_samples`;
- `seed` is an `int` (not `bool`), else `ValueError` naming `seed`.

Steps:
1. Select the deterministic subset of row indices to benchmark with `run_ga`:
   if `ga_benchmark_samples == 0`, empty set; if
   `ga_benchmark_samples >= len(test_df)`, all indices; otherwise
   `set(random.Random(seed).sample(range(len(test_df)), ga_benchmark_samples))`.
2. For each row `i` in `test_df`:
   - reconstruct `vehicles = [Vehicle(**v) for v in row["vehicles"]]`,
     `switch_time = float(row["switch_time"])`,
     `objective = str(row["objective"])`,
     `target_code = str(row[target_col])`;
   - compute `fcfs_code = fcfs(vehicles)`,
     `fcfs_fitness = evaluate(fcfs_code, vehicles, objective, switch_time)`,
     `target_fitness = evaluate(target_code, vehicles, objective, switch_time)`;
   - read `optimal_fitness = None` if `"optimal_fitness"` not in `row` or
     `pd.isna(row["optimal_fitness"])` else `float(row["optimal_fitness"])`;
   - **Constrained inference (`constrained=True`):**
     - measure `t0 = time.perf_counter()`, call
       `pred_code = predictor.predict_with_mode(vehicles, switch_time, constrained=True)`,
       `inference_time_s = time.perf_counter() - t0`;
     - check validity via `decode(pred_code, vehicles)` (`constrained_is_valid`);
     - if valid: compute `pred_fitness = evaluate(pred_code, vehicles, objective, switch_time)`,
       `gain_vs_fcfs_pct = 0.0 if fcfs_fitness == 0 else 100.0 * (fcfs_fitness - pred_fitness) / fcfs_fitness`,
       `gap_vs_target_pct = 0.0 if target_fitness == 0 else 100.0 * (pred_fitness - target_fitness) / target_fitness`,
       `gap_vs_optimal_pct = None` if `optimal_fitness is None` else (`0.0` if `optimal_fitness == 0` else `100.0 * (pred_fitness - optimal_fitness) / optimal_fitness`),
       `matches_target_fitness = abs(pred_fitness - target_fitness) <= 1e-9`,
       `beats_or_ties_fcfs = pred_fitness <= fcfs_fitness + 1e-9`;
     - `constrained_exact_match = (pred_code == target_code)`.
   - **Free / unconstrained inference (`constrained=False`):**
     - call `free_code = predictor.predict_with_mode(vehicles, switch_time, constrained=False)`;
     - test validity via `decode(free_code, vehicles)` -> `free_is_valid`;
     - `free_exact_match = (free_code == target_code)`;
     - if `free_is_valid`: compute `free_fitness` and `free_gap_vs_target_pct`;
       else `None`.
   - **Optional apples-to-apples GA benchmark** (when `i in ga_indices`):
     - build `eff_ga = dataclasses.replace(ga_config or GAConfig(), objective=objective, switch_time=switch_time, seed=seed + i)`;
     - run `ga_res = run_ga(vehicles, eff_ga)`;
     - record `ga_fitness = ga_res.best_fitness`, `ga_runtime_s = ga_res.runtime_s`,
       and `gap_vs_ga_pct = None` if `pred_fitness is None` else (`0.0` if `ga_fitness == 0` else `100.0 * (pred_fitness - ga_fitness) / ga_fitness`).
3. Aggregate into `summary` (all rates in `[0, 1]`, percentages in `%`, times
   in `ms` for readability):

| Key in `summary` | Unit | Definition |
|---|---|---|
| `model_id` | str | `predictor.model_id` |
| `n_snapshots` | count | `len(test_df)` |
| `n_optimal_available` | count | rows with non-null `optimal_fitness` |
| `n_ga_benchmarked` | count | rows benchmarked with live `run_ga` |
| `constrained_valid_rate` | ratio | share of valid constrained predictions (expected `1.0`) |
| `constrained_invalid_rate` | ratio | `1.0 - constrained_valid_rate` (expected `0.0`) |
| `constrained_exact_match_rate` | ratio | share with `pred_code == target_code` |
| `constrained_fitness_match_rate` | ratio | share with `abs(pred_fitness - target_fitness) <= 1e-9` (accounts for tied optimal codes) |
| `constrained_beats_or_ties_fcfs_rate` | ratio | share with `pred_fitness <= fcfs_fitness + 1e-9` |
| `mean_gain_vs_fcfs_pct`, `median_gain_vs_fcfs_pct` | % | mean / median `gain_vs_fcfs_pct` (positive = beats FCFS) |
| `mean_gap_vs_target_pct`, `median_gap_vs_target_pct`, `max_gap_vs_target_pct` | % | distance to `target_code` fitness (`0.0` = matches target) |
| `mean_gap_vs_optimal_pct` | % \| None | mean `gap_vs_optimal_pct` over rows with `optimal_fitness` |
| `mean_gap_vs_ga_pct` | % \| None | mean `gap_vs_ga_pct` over GA-benchmarked rows |
| `free_valid_rate`, `free_invalid_rate` | ratio | validity / invalidity rate with `constrained=False` |
| `free_exact_match_rate` | ratio | exact match rate with `constrained=False` |
| `free_mean_gap_vs_target_pct` | % \| None | mean `gap_vs_target_pct` over **valid** free predictions (`None` if none valid) |
| `inference_time_ms` | dict | `{"mean", "median", "p95", "max"}` of constrained `inference_time_s * 1000` |
| `ga_runtime_ms` | dict \| None | `{"mean", "median", "p95", "max"}` of `ga_runtime_s * 1000` over GA-benchmarked rows (`None` when `n_ga_benchmarked == 0`) |
| `speedup_vs_ga` | float \| None | `ga_mean_ms / seq2seq_mean_ms` on the GA-benchmarked subset (same snapshots, same CPU); `None` when `n_ga_benchmarked == 0` or `seq2seq_mean_ms == 0.0` (avoids division by zero with instant test fakes) |

## 3. Live SUMO evaluation (`summarize_sumo_run`, `evaluate_sumo`)
In `src/aim/seq2seq_eval.py`:

### `summarize_sumo_run`
`summarize_sumo_run(result: RunResult) -> dict[str, Any]`

Pure function (no SUMO, no files) computing every per-run KPI of
[kpis.md](kpis.md#per-run-kpis) from one `RunResult`:
- `waiting_times = [r.entry_time - r.arrival_time for r in result.vehicle_log if r.entry_time is not None]`
- `passing_times = [r.exit_time - r.entry_time for r in result.vehicle_log if r.entry_time is not None and r.exit_time is not None]`
- `exit_times = [r.exit_time for r in result.vehicle_log if r.exit_time is not None]`
- `clearing_time = max(exit_times)` (`0.0` if empty)
- `throughput = len(exit_times) / clearing_time * 3600.0` (`0.0` if `clearing_time == 0.0`)
- `average_waiting_time`, `std_waiting_time` (`ddof=1`, `0.0` if `< 2` values), `min_waiting_time`, `max_waiting_time`
- `average_passing_time`, `std_passing_time` (`ddof=1`, `0.0` if `< 2` values), `min_passing_time`, `max_passing_time`
- `average_queue_length`, `max_queue_length`: mean and max of `q` across `(t, lane, q)` in `result.queue_log` (`0.0` / `0` if empty)
- `collisions = result.collisions`, `teleports = result.teleports`
- `n_decisions = len(result.decision_log)`
- `average_decision_time_ms`, `max_decision_time_ms`: mean and max of `d.decision_time_s * 1000` (`None` if `decision_log` is empty, e.g. `traffic_lights`)
- `fallback_count`: for `method == "seq2seq"`, count of decisions in `decision_log` where `d.solver != "seq2seq"` (`0` for other methods)
- Metadata copied: `run_id`, `method`, `seed`, `arrival_rate`, `two_way`, `n_vehicles`, `seq2seq_model_id`.

### `SumoEvalResult`
Frozen dataclass:
- `model_id: str`
- `runs_df: pd.DataFrame` (one row per SUMO run from `summarize_sumo_run`)
- `summary: dict[str, Any]` (grouped aggregates by `(method, arrival_rate)` + paired Seq2Seq comparisons)

### `evaluate_sumo`
`evaluate_sumo(model_path: str | Path, *, methods: Sequence[str] = ("seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"), arrival_rates: Sequence[float] = (0.1, 0.2), seeds: Sequence[int] = (100, 101, 102, 103, 104), n_cars: int = 60, crossing_time: float, switch_time: float, two_way: bool = True, forbidden_seeds: Collection[int] | None = None) -> SumoEvalResult`

Follows [specs/README.md](README.md): launches **every** simulation through
`aim.runner.run_one`.

Steps:
1. Validate inputs before running any simulation:
   - `methods` non-empty, every item in `RUN_METHODS` (else `ValueError` naming
     `methods`);
   - `arrival_rates` non-empty, each finite and `> 0` (else `ValueError` naming
     `arrival_rates`);
   - `seeds` non-empty, each an `int` (not `bool`) (else `ValueError` naming
     `seeds`);
   - if `forbidden_seeds is not None`: if `set(seeds) & set(forbidden_seeds)`
     is non-empty, raise `ValueError` naming `seeds` and listing the
     overlapping seeds (blocks all dataset seeds by default so live SUMO runs
     use strictly unseen scenarios);
   - `n_cars >= 1`, `crossing_time > 0`, `switch_time >= 0`, `two_way` is `bool`.
2. For each `rate` in `arrival_rates`, `seed` in `seeds`, `method` in `methods`:
   - call `result = run_one(method, seed=seed, arrival_rate=rate, crossing_time=crossing_time, switch_time=switch_time, n_cars=n_cars, two_way=two_way, model_path=model_path if method == "seq2seq" else None)`;
   - append `summarize_sumo_run(result)` to `rows`.
3. Build `runs_df = pd.DataFrame(rows)` and compute `summary`:
   - `by_method_rate`: for each `(method, arrival_rate)`, mean and sample std
     (`ddof=1`, `0.0` if 1 seed) of `clearing_time`, `average_waiting_time`,
     `max_waiting_time`, `throughput`, `average_queue_length`,
     `max_queue_length`, `average_decision_time_ms`, plus totals of
     `collisions`, `teleports`, `fallback_count`.
   - `paired_vs_baselines`: whenever `"seq2seq"` is present alongside another
     method `ref` (`"traffic_lights"`, `"fcfs"`, `"ga"`, `"hybrid"`), compute
     paired comparisons across matching `(arrival_rate, seed)` pairs for
     `clearing_time` and `average_waiting_time`:
     - `gain_pct = 100 * (ref - seq2seq) / ref` (`0.0` if `ref == 0`, positive
       means Seq2Seq is better than `ref`, matching [kpis.md](kpis.md#comparison-kpis));
     - `gap_pct = 100 * (seq2seq - ref) / ref` (`0.0` if `ref == 0`, distance
       above `ref`, matching [kpis.md](kpis.md#comparison-kpis));
     - `decision_speedup = ref_decision_ms / seq2seq_decision_ms`, or `None`
       when `ref` has no decisions (e.g. `traffic_lights`), when
       `seq2seq_decision_ms is None`, or when `seq2seq_decision_ms == 0.0`
       (avoids division by zero with instant test fakes).
4. Return `SumoEvalResult(model_id=..., runs_df=runs_df, summary=summary)`.

## 4. Saving evaluation reports
In `src/aim/seq2seq_eval.py`:

`save_eval_report(out_dir: str | Path, *, offline: OfflineEvalResult | None = None, sumo: SumoEvalResult | None = None, pipeline_meta: dict[str, Any] | None = None) -> dict[str, Path]`

Writes clean, human- and machine-readable artifacts under `out_dir` (default
`results/seq2seq/<exp_name>/`), creating directories if needed and overwriting
existing files:
- When `offline is not None`:
  - `offline_summary.json` (`offline.summary`)
  - `offline_per_snapshot.csv` (`offline.per_snapshot.to_csv(..., index=False)`)
- When `sumo is not None`:
  - `sumo_summary.json` (`sumo.summary`)
  - `sumo_runs.csv` (`sumo.runs_df.to_csv(..., index=False)`)
- Always:
  - `report.json`: combined JSON (`pipeline_meta`, `offline.summary` if any,
    `sumo.summary` if any, `created_at` UTC ISO-8601)
  - `summary.md`: concise Markdown report with formatted tables (offline
    constrained vs free metrics, latency & speedup vs GA, and SUMO KPI table
    per method & rate + paired gains/gaps + zero-collision check).

Raises `ValueError` if both `offline` and `sumo` are `None`.

## 5. Standalone evaluation CLI (`scripts/eval_seq2seq.py`)
`main(argv: Sequence[str] | None = None) -> int`:
- `--model-path` (required `Path`): checkpoint directory (or `weights.pt`);
- `--dataset` (`Path | None`, default `None`): overrides `config.json`'s
  `dataset_path` for offline evaluation;
- `--external-test-dataset` (`Path | None`, default `None`): evaluate offline
  on all rows of a separate JSONL file instead of reconstructing the split;
- `--skip-offline` (`action="store_true"`), `--skip-sumo` (`action="store_true"`);
- `--ga-benchmark-samples` (`int`, default `50`), `--seed` (`int`, default `0`);
- `--sumo-methods` (`nargs="+"`, default `["seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"]`),
  `--arrival-rates` (`nargs="+"`, `type=float`, default `[0.1, 0.2]`),
  `--eval-seeds` (`nargs="+"`, `type=int`, default `[100, 101, 102, 103, 104]`),
  `--n-cars` (`int`, default `60`),
  `--two-way` / `--no-two-way` (`action=argparse.BooleanOptionalAction`,
  `default=None`: when `None`, infers `two_way` from
  `config.json["metadata"]["two_way"]` with fallback `False`; `--two-way`
  forces Stage 2 and `--no-two-way` forces Stage 1),
  `--placeholder-values` (`action="store_true"`),
  `--allow-seen-seeds` (`action="store_true"`, disables `forbidden_seeds` check);
- `--out` (`Path | None`, default `results/seq2seq/<model_id>/`).

Resolves `(crossing_time, switch_time)` via `load_calibration`
(`CALIBRATION_TWO_WAY_PATH` if `two_way` else `CALIBRATION_PATH`, or
placeholders with `--placeholder-values`), runs offline and/or SUMO evaluation
(passing `forbidden_seeds=all_dataset_seeds` to `evaluate_sumo` unless
`--allow-seen-seeds`), calls `save_eval_report`, prints a concise summary
table, and returns `0`.

## 6. Lightweight end-to-end MLOps pipeline CLI (`scripts/run_seq2seq_pipeline.py`)
`main(argv: Sequence[str] | None = None) -> int`:

One-command reproducible pipeline chaining Step 5 stages with clean skip flags
for fast iteration:

```
[1. Collect SUMO snapshots] -> [2. Train Seq2Seq] -> [3. Offline test eval] -> [4. Live SUMO eval (optional)] -> [5. Report in results/seq2seq/<exp_name>/]
```

CLI arguments:
- `--exp-name` (required `str`, non-empty, no `/` or `\`, e.g. `two_way_v1`):
  names the checkpoint `models/<exp_name>/`, default dataset
  `data/snapshots_<exp_name>.jsonl`, and report `results/seq2seq/<exp_name>/`;
- `--two-way` (`action="store_true"`), `--placeholder-values` (`action="store_true"`);
- **Stage 1 (collect):**
  - `--dataset` (`Path | None`, default `None`): if provided, **skips Stage 1**
    and uses this existing JSONL directly;
  - `--collect-methods` (`nargs="+"`, default `["hybrid"]`),
    `--collect-rates` (`nargs="+"`, `type=float`, default `[0.1, 0.15, 0.2, 0.25]`),
    `--collect-seeds` (`nargs="+"`, `type=int`, default `[0, 1, 2, 3, 4]`),
    `--collect-n-cars` (`int`, default `60`),
    `--min-cars` (`int`, default `2`), `--min-codes` (`int`, default `2`),
    `--no-deduplicate` (`action="store_true"`),
    `--brute-force-max-codes` (`int`, default `10_000`),
    `--strict` (`action="store_true"`);
- **Stage 2 (train):**
  - `--model-path` (`Path | None`, default `None`): if provided, **skips
    Stage 2** (and Stage 1 if `--dataset` is also given or inferred from
    `config.json`) and evaluates this existing checkpoint;
  - `--hidden-size` (`64`), `--embed-dim` (`16`), `--num-layers` (`1`),
    `--dropout` (`0.1`), `--epochs` (`40`), `--batch-size` (`64`),
    `--lr` (`1e-3`), `--patience` (`8`), `--val-ratio` (`0.15`),
    `--test-ratio` (`0.15`), `--group-col` (`"seed"`), `--seed` (`0`),
    `--device` (`"cpu"`);
- **Stage 3 (offline eval):**
  - `--ga-benchmark-samples` (`int`, default `50`);
- **Stage 4 (SUMO eval):**
  - `--skip-sumo` (`action="store_true"`): skip live SUMO evaluation (fast
    offline-only iteration);
  - `--eval-methods` (`nargs="+"`, default `["seq2seq", "fcfs", "ga", "hybrid", "traffic_lights"]`),
    `--eval-rates` (`nargs="+"`, `type=float`, default `[0.1, 0.2]`),
    `--eval-seeds` (`nargs="+"`, `type=int`, default `[100, 101, 102, 103, 104]`),
    `--eval-n-cars` (`int`, default `60`),
    `--allow-seen-seeds` (`action="store_true"`).

Steps:
1. Validate `--exp-name` and check before starting that `--eval-seeds` do not
   overlap `--collect-seeds` (when Stage 1 and Stage 4 both run and
   `--allow-seen-seeds` is false).
2. Resolve `(crossing_time, switch_time)` via `load_calibration`
   (`CALIBRATION_TWO_WAY_PATH` if `--two-way` else `CALIBRATION_PATH`, or
   placeholders with `--placeholder-values`).
3. Run Stage 1 (unless `--dataset` or `--model-path` skips it) using `run_one`
   + `build_snapshot_dataset` + `save_dataset`.
4. Run Stage 2 (unless `--model-path` is given) using `load_dataset` +
   `train_seq2seq` + `save_seq2seq_model` into `models/<exp_name>/`.
5. Run Stage 3 (`load_test_split` + `load_seq2seq_predictor` +
   `evaluate_offline`).
6. If not `--skip-sumo`, run Stage 4 (`evaluate_sumo` with
   `forbidden_seeds=all_dataset_seeds` unless `--allow-seen-seeds`).
7. Save `results/seq2seq/<exp_name>/` via `save_eval_report`, print the
   summary, and return `0`.

## 7. Worked examples

### Offline evaluation (2 snapshots, `switch_time = 1.0`, `objective = "clearing_time"`)
- **Snapshot 1 (Stage 2, 4 cars):** `R1 (0.2)`, `L2 (1.0)`, `U1 (2.0)`, `R2 (2.5)`.
  `fcfs = "RLUR"` (`9.0`), `target = optimal = "LRRU"` (`7.5`).
  - Constrained prediction `"RLRU"` -> valid, `exact_match = False`,
    `pred_fitness = 7.5` (`matches_target_fitness = True`, `gap_vs_target = 0.0%`,
    `gain_vs_fcfs = 16.6667%`).
  - Free prediction `"LLRU"` -> **invalid** (two `L`s, only one `L` car).
- **Snapshot 2 (Stage 1, 3 cars):** `L1 (0.0)`, `U1 (0.5)`, `L2 (1.0)`.
  `fcfs = "LUL"` (`8.0`), `target = optimal = "LLU"` (`7.0`).
  - Constrained prediction `"ULL"` -> valid, `exact_match = False`,
    `pred_fitness = 7.5` (`gap_vs_target = 7.1429%`, `gain_vs_fcfs = 6.25%`).
  - Free prediction `"LLU"` -> valid, `free_exact_match = True`,
    `free_fitness = 7.0` (`free_gap_vs_target = 0.0%`).

Aggregated offline metrics:
- `constrained_valid_rate = 1.0`, `constrained_invalid_rate = 0.0`
- `constrained_exact_match_rate = 0.0`, `constrained_fitness_match_rate = 0.5`
- `constrained_beats_or_ties_fcfs_rate = 1.0`
- `mean_gain_vs_fcfs_pct = 11.4583%`, `mean_gap_vs_target_pct = 3.5714%`
- `free_valid_rate = 0.5`, `free_invalid_rate = 0.5`, `free_exact_match_rate = 0.5`,
  `free_mean_gap_vs_target_pct = 0.0%` (computed over valid free predictions only).

### Per-run SUMO KPI extraction (`summarize_sumo_run`)
Three vehicles in `vehicle_log`:
- `L1`: `arrival = 10.0`, `entry = 10.0`, `exit = 11.4` (`wait = 0.0`, `pass = 1.4`)
- `L2`: `arrival = 11.0`, `entry = 12.0`, `exit = 13.5` (`wait = 1.0`, `pass = 1.5`)
- `U1`: `arrival = 10.5`, `entry = 14.0`, `exit = 15.6` (`wait = 3.5`, `pass = 1.6`)

Result:
- `clearing_time = 15.6` s
- `average_waiting_time = 1.5` s, `std_waiting_time = 1.802776` s (`ddof = 1`),
  `min_waiting_time = 0.0` s, `max_waiting_time = 3.5` s
- `average_passing_time = 1.5` s, `std_passing_time = 0.1` s (`ddof = 1`)
- `throughput = 3 / 15.6 * 3600 = 692.3077` veh/h.

## 8. Properties (useful for tests)
Without PyTorch or SUMO (fake predictors and mocked `run_one`):
- `load_test_split` reconstructs the exact same `test_df` as `split_dataset`
  and raises `ValueError` if a row is added/removed from the dataset file
  (`split_sizes` mismatch).
- `evaluate_offline` matches the 2-snapshot worked example exactly, never
  mutates `test_df`, handles `ga_benchmark_samples = 0` cleanly (leaving
  `ga_runtime_ms` and `speedup_vs_ga` as `None`), returns `speedup_vs_ga = None`
  without `ZeroDivisionError` if Seq2Seq mean inference time is `0.0`, and
  guarantees `constrained_valid_rate + constrained_invalid_rate == 1.0` and
  `free_valid_rate + free_invalid_rate == 1.0`.
- `summarize_sumo_run` matches the 3-vehicle worked example exactly, handles
  empty `decision_log` (`traffic_lights`) cleanly, and counts `fallback_count`
  precisely when a `"seq2seq"` run has a `"fcfs"` decision row.
- `evaluate_sumo` rejects overlapping `seeds & forbidden_seeds` with
  `ValueError` naming `seeds` **before** calling `run_one`, computes exact
  paired `gain_pct` / `gap_pct` against every baseline, and returns
  `decision_speedup = None` without `ZeroDivisionError` when Seq2Seq mean
  decision time is `0.0`.
- `save_eval_report` writes all expected JSON/CSV/Markdown files cleanly and
  raises `ValueError` if both `offline` and `sumo` are `None`.
- `scripts/eval_seq2seq.py` tested with mocked stages: verifies `--two-way`,
  `--no-two-way`, and omitted (`None` -> inferred from `config.json`),
  `--external-test-dataset`, `--skip-offline`, `--skip-sumo`, and
  `--allow-seen-seeds`.
- `scripts/run_seq2seq_pipeline.py` tested with mocked stages: verifies
  `--dataset` skips collection, `--model-path` skips training, `--skip-sumo`
  skips SUMO, and overlapping seeds fail fast unless `--allow-seen-seeds`.

With PyTorch and SUMO (`@pytest.mark.sumo`):
- Tiny end-to-end smoke test of `scripts/run_seq2seq_pipeline.py` (1 collect
  rate, 3 collect seeds, 20 cars, 2 epochs, 1 eval seed `100`, 20 cars) runs
  cleanly with `collisions == 0`, `teleports == 0`, and writes `report.json`
  and `summary.md`.

## 9. Storage and dependencies
- Evaluation outputs go to `results/seq2seq/<exp_name>/` (not ignored by
  `.gitignore`, so official run summaries can be committed cleanly).
- Raw SUMO logs of eval runs go to `sumo_output/<run_id>/` (ignored by git).
- No new dependency beyond what [seq2seq.md](seq2seq.md) already introduces
  (`pandas`, `torch`, stdlib).

## 10. Suggested tickets
1. **Offline evaluation & leak-free test-split loader:** `load_test_split`,
   `OfflineEvalResult`, `evaluate_offline`, and `save_eval_report` (offline
   part).
   Files: `src/aim/seq2seq_eval.py`, `tests/test_seq2seq_eval.py`.
   Spec: `specs/seq2seq_eval.md#1-leak-free-test-split-reconstruction`,
   `#2-offline-evaluation-on-the-test-split`, `#4-saving-evaluation-reports`.
   Depends on: `src/aim/seq2seq_data.py` (ticket 1 of [seq2seq.md](seq2seq.md)).
   Runs without PyTorch or SUMO.
2. **Live SUMO evaluation & KPI summary:** `summarize_sumo_run`,
   `SumoEvalResult`, `evaluate_sumo`, and SUMO tables in `save_eval_report`.
   Files: `src/aim/seq2seq_eval.py`, `tests/test_seq2seq_eval_sumo.py`.
   Spec: `specs/seq2seq_eval.md#3-live-sumo-evaluation-summarize_sumo_run-evaluate_sumo`,
   `#4-saving-evaluation-reports`.
   Depends on: ticket 1 and ticket 4b of [seq2seq.md](seq2seq.md). Unit tests
   run without SUMO/PyTorch.
3. **Standalone evaluation CLI:** `scripts/eval_seq2seq.py` and unit tests.
   Files: `scripts/eval_seq2seq.py`, `tests/test_eval_seq2seq_script.py`.
   Spec: `specs/seq2seq_eval.md#5-standalone-evaluation-cli-scriptseval_seq2seqpy`.
   Depends on: tickets 1 and 2.
4. **End-to-end lightweight MLOps pipeline CLI:**
   `scripts/run_seq2seq_pipeline.py` and unit + `@pytest.mark.sumo` tests.
   Files: `scripts/run_seq2seq_pipeline.py`, `tests/test_seq2seq_pipeline.py`.
   Spec: `specs/seq2seq_eval.md#6-lightweight-end-to-end-mlops-pipeline-cli-scriptsrun_seq2seq_pipelinepy`.
   Depends on: tickets 1 and 2, [snapshot_dataset.md](snapshot_dataset.md)
   tickets, and [seq2seq.md](seq2seq.md) tickets.

## 11. Not in this spec
- Formal statistical hypothesis tests (t-test, ANOVA), large-scale 30-seed
  benchmarks, maximum-throughput sweeps, and publication plots for the final
  report: `experiments.md`.
- Shared standalone `src/aim/kpis.py` library across all experiments:
  `experiments.md` (can directly adopt `summarize_sumo_run`).
- Hyperparameter sweeps / grid search over architectures: optional later
  extension.
