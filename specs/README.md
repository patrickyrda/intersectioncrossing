# Specs

The source of truth for the agents: what the code must do. If the code and a
spec disagree, the spec wins. Each ticket links the exact section it implements,
e.g. `specs/encoding.md#decode`.

| File | Covers | Status |
|---|---|---|
| [model.md](model.md) | The intersection (stage 2 two-way roads; stage 1 subset), lanes (`L`, `R`, `U`, `D`), movements (`straight`, `left`, `right`), `Vehicle` data, lane order | ready |
| [encoding.md](encoding.md) | Lane-label encoding: `decode`, `encode`, FCFS | ready |
| [fitness.md](fitness.md) | `crossing_time` vs `switch_time`, conflict-aware parallel `schedule` (stage 2; stage 1 compatible), `clearing_time` (`max`), `average_waiting_time`, `evaluate` | ready |
| [ga.md](ga.md) | GA (stage 2; stage 1 compatible): representation, `order_crossover`, 4 mutations (`swap`, `insertion`, `directed`, `mini_group`), `MutationWeights`, `make_mutation`, skeleton (`GAConfig`, `run_ga`, `GAResult`) | ready |
| [brute_force.md](brute_force.md) | Exact solver (stage 1 and 2): `count_codes`, `brute_force` (tests the GA, labels small instances) | ready |
| [dataset.md](dataset.md) | Random instances (`generate_batch`; `two_way=True` for 4 lanes and turns), one row per solved instance, the table and its JSONL file (pandas) | ready |
| [kpis.md](kpis.md) | KPI names, definitions and units (model and SUMO), the raw data SUMO must log | reference (no ticket) |
| [sumo_network.md](sumo_network.md) | Stage-1 one-way (`two_way=False`) and stage-2 two-way (`two_way=True`, 8 edges, 12 routes, `spreadType="right"`) SUMO network, route and config files, built by a script | ready |
| [two_intersection_network.md](two_intersection_network.md) | Stage-3 SUMO scenario: two copies of the two-way intersection joined by a connecting road (`build_two_intersection_network`), cars that cross one or both (`Trip`, `generate_trips`), their route file (`write_trips`) | ready |
| [sumo_env.md](sumo_env.md) | TraCI wrapper: start/stop SUMO, read approaching cars as `Vehicle`s (with their movement when `two_way=True`), hold/release/speed control, raw KPI observations; one half of the two-intersection network (stage 3) | ready |
| [controller.md](controller.md) | V2I control loop: runs FCFS, GA, hybrid (brute force on small snapshots, GA otherwise) or Seq2Seq (injected predictor, no `torch` import) on snapshots, releases the cars that conflict with nobody ahead of them, writes raw KPI logs (and optional per-replan `snapshots.jsonl`) to `sumo_output/`; one controller per intersection (stage 3) | ready |
| [calibration.md](calibration.md) | Measures `crossing_time` and `switch_time` in SUMO; the two files the scripts read, `results/calibration.json` (one-way) and `results/calibration_two_way.json` (two-way) | ready |
| [baseline_lights.md](baseline_lights.md) | Traffic-light reference: the same scenario (one-way or two-way) with SUMO's fixed-time light, same logs (`method = "traffic_lights"`); one light per intersection (stage 3) | ready |
| [run.md](run.md) | **The one way to launch a SUMO run** for any method (`fcfs`, `ga`, `hybrid`, `seq2seq`, `traffic_lights`), one-way or two-way (`run_one`, `scripts/run_sumo.py`), and for two intersections (`run_two_intersections`): scenario, run, logs (and optional snapshots) in `sumo_output/<run_id>/` | ready |
| [compatibility.md](compatibility.md) | Stage-2 manoeuvre compatibility: which `(lane, movement)` pairs can share the intersection simultaneously (`COMPATIBLE_PAIRS`, `vehicles_compatible`, `vehicles_conflict`) | ready |
| [snapshot_dataset.md](snapshot_dataset.md) | Live SUMO snapshot recording (`snapshots.jsonl`), relative-time normalization, filtering/deduplication, offline brute-force/GA labelling, and lightweight collection script (`data/<name>.jsonl`) for Seq2Seq | ready |
| [seq2seq.md](seq2seq.md) | Lightweight CPU Seq2Seq model (BiGRU + Luong attention, PyTorch): 12-dim feature encoding, pure-Python grouped split, constrained/free greedy decoding, `models/<name>/` checkpoints, training CLI, and live `"seq2seq"` controller/runner integration | ready |
| [seq2seq_eval.md](seq2seq_eval.md) | Offline test-split evaluation (constrained vs free validity, exact match, fitness gap, speedup vs GA), live SUMO evaluation vs baselines on unseen seeds, and lightweight end-to-end MLOps pipeline (`scripts/run_seq2seq_pipeline.py`) | ready |

## Roadmap
The big steps, in order, and their specs. A ticket is created only once its
spec is written.

| Step | What it adds | Specs |
|---|---|---|
| Stage 1: one intersection, one-way roads | Model, FCFS, GA, brute force, dataset | `model`, `encoding`, `fitness`, `ga`, `brute_force`, `dataset`, `kpis` (written) |
| SUMO | The stage 1 crossing simulated in SUMO, driven by the controller | `sumo_network`, `sumo_env`, `controller`, `calibration`, `baseline_lights`, `run` (written) |
| Test and analyse stage 1 in SUMO | Run FCFS, GA, hybrid and the traffic lights, check the program behaves and look at the data before scaling up (time-boxed): model vs SUMO, option 2, keep hybrid or not, snapshot recording, which stage next | none (analysis notebooks); decisions go into the specs they change |
| Stage 2: two-way roads | More lanes and movements; compatible cars pass together | `model` (updated), `compatibility` (written), `fitness` (updated), `ga` (updated), `brute_force` (updated), `sumo_network` (updated), `dataset` (updated), `sumo_env` (updated), `controller` (updated), `run` (updated), `baseline_lights` (updated), `calibration` (updated) |
| Stage 3: two adjacent intersections | Cars leaving one intersection arrive at the next; one controller per intersection, which can hold cars when the connecting road is full | `two_intersection_network` (written), `kpis` (updated), `sumo_env` (updated), `controller` (updated), `run` (updated), `baseline_lights` (updated) |
| Seq2Seq | A model that learns the GA's passing order from labelled live SUMO snapshots, then runs as a controller method. Needs the SUMO controller. | `snapshot_dataset` (written), `seq2seq` (written), `seq2seq_eval` (written), `controller` (updated), `run` (updated), `kpis` (updated), `dataset` (updated) |
| Experiments | The final runs, statistics and comparisons for the report | `experiments` |

## Writing a new spec
Whoever writes a spec (a person or an agent) follows these rules:
- **One subject per spec**, and one module per concern in the code.
- **KPIs:** if the spec produces or uses results (SUMO interface, controller,
  calibration, baselines, experiments, Seq2Seq evaluation), read
  [kpis.md](kpis.md) first. Use the KPI names and units defined there, and make
  sure the raw data each KPI needs is logged. A new or changed KPI goes into
  `kpis.md` first, then is used.
- **SUMO runs go through [run.md](run.md).** A new spec that needs simulation
  runs (analysis, snapshot recording, experiments) calls `run_one` (or
  `run_two_intersections`, or `scripts/run_sumo.py`); it never builds scenarios or calls `run_controller` /
  `run_baseline` itself. ([calibration.md](calibration.md) predates this rule
  and keeps its own small run loop.) If `run_one` lacks something, the spec asks
  for a change to `run.md`.
- **Write every decision down.** Agents only know what is in the repo: a choice
  made in a meeting or a chat goes into the spec.
- **Parameters, not constants:** values that may change (times, rates, limits)
  are parameters with a default, e.g. `switch_time: float = SWITCH_TIME`.
- **Check every number.** Each value in an example is computed by running code
  or by hand, never guessed. SUMO and TraCI names and options are checked in the
  SUMO documentation or on a real run.
- **Suggest fixes and improvements.** If a fix, a simplification or an
  improvement seems coherent (in this spec, an existing spec or the roadmap),
  present it to the team with its reason. Apply it only once the team agrees.

### Template
Sections in this order (skip one only if it does not apply):
1. **Title and intro:** what the spec covers, the stage, and the specs it builds
   on (with links).
2. **One section per function or class:** its file (`src/aim/<module>.py`), the
   exact signature with types and defaults, what it returns, and the steps it
   follows.
3. **Rules:** invalid inputs and the error raised (`ValueError` naming the
   parameter), edge cases such as an empty input, and what it must not do (e.g.
   modify its inputs).
4. **Worked example:** a concrete input and the exact expected output, in a
   table when it helps.
5. **Properties (useful for tests):** statements true for any valid input.
6. **Suggested tickets:** one module or a few related functions each (3 files or
   fewer), with their files, the spec section and their dependencies.
7. **Not in this spec:** what is left out, and which spec covers it.

[fitness.md](fitness.md) is a good example to copy.