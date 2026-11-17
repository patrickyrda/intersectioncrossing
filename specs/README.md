# Specs

The source of truth for the agents: what the code must do. If the code and a
spec disagree, the spec wins. Each ticket links the exact section it implements,
e.g. `specs/encoding.md#decode`.

| File | Covers | Status |
|---|---|---|
| [model.md](model.md) | The stage-1 intersection, lanes, the `Vehicle` data, lane order | ready |
| [encoding.md](encoding.md) | Lane-label encoding: `decode`, `encode`, FCFS | ready |

Planned, not written yet: `sumo.md`, `fitness.md`, `ga.md`, `kpis.md`.
If a ticket needs one of these, report BLOCKED (spec missing).
