# KPIs: what we measure and how we name it

Reference spec: the name, definition and unit of every indicator used to compare
the methods (FCFS, GA, brute force, traffic lights, later Seq2Seq), and the raw
data each one needs. No code ticket yet: the functions that compute the
statistics come with `experiments.md`.

Every spec that produces or uses results (SUMO interface, controller,
calibration, baselines, experiments, Seq2Seq evaluation) uses these names and
units, and makes sure the raw data listed here is logged.

The list of KPIs, their definitions and their names may be updated.

## Rule: log raw data, compute statistics later
- Log one value per vehicle (and one value per sample for queues), never only
  averages.
- Statistics (average, standard deviation, min, max) are computed afterwards
  from the raw data, so a statistic can be added later without running anything
  again.
- Robustness (the same experiment repeated over several seeds) needs extra runs,
  not extra columns: it is planned in `experiments.md`.

## Levels and names
1. **Per vehicle:** one value per car, e.g. its `waiting_time`.
2. **Per run:** a statistic over the cars of one instance (model) or one
   simulation (SUMO), e.g. `average_waiting_time`.
3. **Per experiment:** a statistic over many runs, e.g. the average over 30 seeds
   of `average_waiting_time`. Defined in `experiments.md`.

Per-run names follow `<statistic>_<measure>`, with the statistics `average`,
`std`, `min` and `max` (e.g. `max_waiting_time`). `std` is the sample standard
deviation (`ddof = 1`, the pandas default).

Units: seconds for times, vehicles per hour for flows, vehicles for queues,
percent for comparisons.

## Per-vehicle measures
| Name | Unit | Definition | Model | SUMO |
|---|---|---|---|---|
| `waiting_time` | s | `entry_time - arrival_time` | `Passage.waiting_time` ([fitness.md](fitness.md#schedule)) | from the vehicle log |
| `passing_time` | s | `exit_time - entry_time`: time spent inside the junction | not available: the model has no exit time (`release_time` is when the next car may enter) | from the vehicle log |

`arrival_time` means the same thing everywhere: the free-flow time at which the
car could enter the junction if nobody were in its way
([model.md](model.md#vehicle)). In SUMO, it is the estimate sent to the manager.
So model and SUMO waiting times can be compared. Do not use SUMO's own
`waitingTime`: it only counts time spent almost stopped, so it misses slowing
down.

## Per-run KPIs
| Name | Unit | Definition | Model | SUMO |
|---|---|---|---|---|
| `clearing_time` | s | when the last car is through, from t = 0 | `release_time` of the last passage, implemented ([fitness.md](fitness.md#objectives)) | `exit_time` of the last car |
| `average_waiting_time` | s | mean `waiting_time` | implemented ([fitness.md](fitness.md#objectives)) | from the vehicle log |
| `std_waiting_time`, `min_waiting_time`, `max_waiting_time` | s | the other statistics of `waiting_time` | from `schedule` | from the vehicle log |
| `average_passing_time`, `std_passing_time`, `min_passing_time`, `max_passing_time` | s | statistics of `passing_time` | not available | from the vehicle log |
| `throughput` | veh/h | cars that left the junction during the measured window, divided by its length, times 3600; per lane and in total. The window is the whole run unless `experiments.md` removes a warm-up. | not needed: `n_cars / clearing_time * 3600` adds nothing | from the vehicle log |
| `average_queue_length`, `max_queue_length` | vehicles | cars halted (speed below 0.1 m/s, SUMO's halting threshold) on a lane before the junction, sampled every simulation step; per lane | not needed: the average equals the sum of waiting times divided by `clearing_time` (Little's law) | from the queue log |
| `collisions` | count | must be 0 | not measured: the model assumes `switch_time` is long enough for the zone to empty ([fitness.md](fitness.md#the-two-times)); SUMO checks it | from SUMO |
| `teleports` | count | cars SUMO removed because they were stuck too long (a sign of a deadlock); must be 0 | not applicable | from SUMO |

**Maximum throughput** (promised in Deliverable 1) is not a per-run value: it is
the highest `throughput` reached when the demand (`arrival_rate`) is increased
step by step. Measured in `experiments.md`.

### Two intersections (stage 3)
> **Stage 3 only.** Do not code this section unless your ticket is about two intersections
> (T53 to T58).

With two intersections, A and B, each one has its own raw logs. A car that
crosses both has one row in each vehicle log, with the same `id`. The KPIs keep
their names and are given at two levels:

- **per intersection:** the definitions above, on the logs of A or of B alone;
- **for the network:** the definitions below, on both sets of logs.

| KPI | For the network |
|---|---|
| `clearing_time` | the later of the two `clearing_time`: when the last car has left the last intersection it crosses. Never their sum. |
| `waiting_time`, `passing_time` | per car: the sum of its values at the intersections it crosses |
| `average_`, `std_`, `min_`, `max_` of these two | statistics of the per-car sums: one value per car, not one per row |
| `throughput` | in total: a car counts once, when it leaves the last intersection it crosses |
| `average_queue_length`, `max_queue_length` | per lane of each intersection only: no network value |
| `collisions`, `teleports` | SUMO counts them for the whole simulation: the logs of A and B hold the same number, do not add them |

`arrival_time` at the second intersection is a new free-flow estimate, made when
the car leaves the first one. So a wait at the first intersection is not counted
twice, and a queue anywhere on the connecting road is counted.

**Example:** `A_L1` waits 3 s at A, then 2 s at B. `B_U1` only crosses B and
waits 4 s. The network's `average_waiting_time` is `(5 + 4) / 2 = 4.5` s, not the
mean of the three rows (3 s). If A is empty at 157.4 s and B at 136.5 s, the
network's `clearing_time` is 157.4 s.

## Comparison KPIs
| Name | Unit | Definition | Where it is |
|---|---|---|---|
| `gain_pct` | % | `100 * (baseline - value) / baseline` for a KPI where lower is better; `0.0` if `baseline` is 0. Baseline: FCFS in the model, traffic lights in SUMO. | dataset column for the fitness ([dataset.md](dataset.md#records)) |
| `gap_pct` | % | `100 * (value - optimal) / optimal`, `0.0` if `optimal` is 0: the distance to the brute-force optimum | computed from the `best_fitness` and `optimal_fitness` columns; no new column |
| `runtime_s` | s | wall-clock time of one optimizer run | dataset column for the GA |
| `decision_time_s` | s | wall-clock time of one optimizer call made by the controller during a simulation (it must answer in real time) | decision log |

The GA convergence curve is the `history` column of the dataset
([ga.md](ga.md), [dataset.md](dataset.md#records)).

## Raw data SUMO must log
For `sumo_env.md` and `controller.md`, which decide the file format and names.
Raw logs go to `sumo_output/`, summaries to `results/` (see `CLAUDE.md`).

**Vehicle log**, one row per vehicle per run:

| Column | Meaning |
|---|---|
| `run_id` | links the row to the run log |
| `id`, `lane`, `movement` | as in `Vehicle` |
| `arrival_time` | free-flow estimate sent to the manager (s) |
| `crossing_time` | value given to the optimizer (s) |
| `planned_entry_time` | entry time predicted by the last plan before the car was released (s); compares the model with SUMO, used by `calibration.md` |
| `entry_time` | when the car entered the junction (s) |
| `exit_time` | when it left the junction (s) |

**Queue log**, one row per lane per simulation step: `run_id`, `time`, `lane`,
`queue_length`.

**Decision log**, one row per optimizer call: `run_id`, `time`, `n_cars` (cars in
the snapshot), `solver` (the algorithm that made the decision: `"fcfs"`, `"ga"`,
`"brute_force"` or `"seq2seq"`; it differs from the run's `method` in `"hybrid"`
runs, or in `"seq2seq"` runs if an invalid code falls back to `"fcfs"`),
`code` (the passing order chosen), `decision_time_s`.

**Snapshot log** *(optional, written only when `record_snapshots=True`)*:
`snapshots.jsonl`, one JSON object per replan (`run_id`, `decision_index`,
`time`, `switch_time`, `objective`, `uncommitted`, `ready`, `solver`, `code`,
`decision_time_s`), defined in
[snapshot_dataset.md](snapshot_dataset.md#1-raw-snapshots-recorded-during-sumo-runs).

**Run log**, one row per run: `run_id`, `method` (`"fcfs"`, `"ga"`,
`"hybrid"`, `"seq2seq"`, `"traffic_lights"`), `seed`,
`arrival_rate`, `two_way`, `n_vehicles`, `duration_s`, `collisions`,
`teleports`, and the parameters used (`switch_time`, `crossing_time`,
`ga_config`, `seq2seq_model_id`, `connecting_length`, `hold_when_full`; the last two are
for two intersections).

SUMO only checks collisions inside junctions when asked to
(`--collision.check-junctions`). Without it, `collisions` stays 0 even when cars
collide in the intersection.

## Where they are computed (later)
- Model KPIs: replay a dataset row with `schedule(decode(code, vehicles), switch_time)`.
  The row stores the vehicles, the codes and `switch_time`.
- Code: pure functions in `src/aim/kpis.py`, on lists of `Passage` and on the
  SUMO logs (pandas). Its ticket is written with `experiments.md`.

## Not in this spec
- Which runs, seeds, rates and statistical tests (t-test, ANOVA), and the search
  for the maximum throughput: `experiments.md`.
- How SUMO measures and writes the logs: `sumo_env.md`, `controller.md`.
- The two-intersection scenario: `two_intersection_network.md`.
- Seq2Seq metrics (invalid codes, inference time):
  [seq2seq_eval.md](seq2seq_eval.md).