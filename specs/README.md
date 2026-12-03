# Specs

The source of truth for the agents: what the code must do. If the code and a
spec disagree, the spec wins. Each ticket links the exact section it implements,
e.g. `specs/encoding.md#decode`.

| File | Covers | Status |
|---|---|---|
| [model.md](model.md) | The stage-1 intersection, lanes, the `Vehicle` data, lane order | ready |
| [encoding.md](encoding.md) | Lane-label encoding: `decode`, `encode`, FCFS | ready |
| [fitness.md](fitness.md) | `crossing_time` vs `switch_time`, `schedule`, clearing time, average waiting time, `evaluate` | ready |
| [ga.md](ga.md) | GA: representation, operator interface, basic crossover and mutation, skeleton (`GAConfig`, `run_ga`, `GAResult`) | ready |
| [brute_force.md](brute_force.md) | Exact solver: `count_codes`, `brute_force` (tests the GA, labels small instances) | ready |
| [dataset.md](dataset.md) | Random instances (`generate_batch`), one row per solved instance, the table and its JSONL file (pandas) | ready |

Planned, not written yet: `kpis.md`, `sumo.md`, then `seq2seq.md`.
If a ticket needs one of these, report BLOCKED (spec missing).
