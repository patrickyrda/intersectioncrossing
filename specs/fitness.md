# Fitness: schedule, clearing time, waiting time

Turns a passing order into the times at which each car enters the conflict zone
and releases it, then scores it. Covers Stage 2 (two-way roads where compatible
movements cross simultaneously) and stays 100% backward-compatible with Stage 1.
Builds on [model.md](model.md), [encoding.md](encoding.md) and
[compatibility.md](compatibility.md).

The GA minimizes the **clearing time** by default: the time at which the last
car releases the conflict zone (`max` release time across all cars), measured
from t = 0. The average waiting time is the alternative objective (see
[Objectives](#objectives)).

## The two times
Two durations drive everything. Keep their roles apart:

| | `crossing_time` | `switch_time` |
|---|---|---|
| What it is | For car k: the minimum time between car k entering the zone and the next car of the **same lane** (the one right behind it) entering. The next car follows car k: it does not wait for car k to leave the zone. It covers car k accelerating from its waiting position until it is a safe distance ahead of that next car, so it depends on car k (its acceleration, its length, or its turn). Safety with cars from **other lanes** is not part of it: that is `switch_time`. | Extra time added whenever a vehicle must wait for an earlier **conflicting** vehicle from a **different lane** to clear the intersection. It covers waiting until the zone is completely empty (the previous car may still be inside when its `crossing_time` ends) plus a safety margin. |
| Belongs to | Each car: a field of `Vehicle` ([model.md](model.md#vehicle)). Cars can differ (a truck or turning car may be slower). | The intersection: one value for all conflicting switches. |
| Where it is set | By whatever creates the vehicles: the batch generator (default `2.0` s, a parameter), or `sumo_env` / calibration. | A parameter of the functions below, default `SWITCH_TIME = 1.0` s in `src/aim/fitness.py`. |
| The fitness | Reads it from each vehicle. Never changes it and takes no parameter for it. | Takes it as a parameter (`switch_time`). |

Other words used below:
- **Conflict vs compatibility:** defined per pair of `(lane, movement)` in
  [compatibility.md](compatibility.md) (`vehicles_conflict`,
  `vehicles_compatible`).
  - **Same incoming lane (`p.vehicle.lane == v.lane`):** car `v` physically
    follows `p` in the same queue. It must wait until `p.release_time` (gap =
    `0.0`, no `switch_time`).
  - **Different lane, conflicting (`vehicles_conflict(p.vehicle, v)` is
    `True`):** `p` and `v` cannot share the intersection. Car `v` must wait
    until `p.release_time + switch_time`.
  - **Different lane, compatible (`vehicles_compatible(p.vehicle, v)` is
    `True`):** `p` and `v` have disjoint paths and can occupy the intersection
    simultaneously. Car `p` imposes **no** delay constraint on `v`.
- **Entry time:** when a car enters the conflict zone.
- **Release time:** `entry_time + crossing_time`, when the next car of the same
  lane may enter (or after `switch_time` for a conflicting car of another lane).
- **Waiting time:** `entry_time - arrival_time`, always `>= 0`.
- **Clearing time:** `max(p.release_time for p in passages)`, measured from
  t = 0. Because compatible cars cross in parallel, the last car in `order` is
  not necessarily the last car to finish; `clearing_time` is therefore the
  maximum release time across all passages.

## Schedule
In `src/aim/fitness.py`:

`SWITCH_TIME: float = 1.0`, the default switch time in seconds.

`Passage` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `vehicle` | `Vehicle` | the car |
| `entry_time` | `float` | when it enters the conflict zone |
| `release_time` | `float` | `entry_time + vehicle.crossing_time`: when the next same-lane car may enter |

with a property `waiting_time = entry_time - vehicle.arrival_time`.

`schedule(order: list[Vehicle], switch_time: float = SWITCH_TIME) -> list[Passage]`
returns one `Passage` per vehicle, in the same order as `order`. Each vehicle
`v` in `order` enters as early as allowed by its own `arrival_time` and **all**
previously scheduled passages `p` in `passages`:

- start with `entry = v.arrival_time`;
- for every earlier passage `p` already in `passages`:
  - if `p.vehicle.lane == v.lane`:
    `entry = max(entry, p.release_time)` (same lane, gap = `0.0`);
  - else if `vehicles_conflict(p.vehicle, v)`:
    `entry = max(entry, p.release_time + switch_time)` (conflicting switch);
  - else (`vehicles_compatible(p.vehicle, v)`):
    no constraint from `p`;
- `release = entry + v.crossing_time`;
- append `Passage(v, entry, release)`.

Checking **all** earlier passages (not just `passages[-1]`) is required in
Stage 2: car `k` may be compatible with car `k - 1` yet conflict with car
`k - 2` (see Worked example 3 below).

*Performance note:* an implementation may optionally track the latest
`release_time` seen per lane (at most 4 entries) and per `(lane, movement)`
manoeuvre (at most 12 entries), which produces the exact same `entry` in `O(n)`
time instead of `O(n^2)`.

**Stage 1 backward compatibility:** when all vehicles are Stage-1 vehicles
(lanes in `("L", "U")`, movement `"straight"`), every pair from different lanes
conflicts ([compatibility.md](compatibility.md)). Release times then strictly
increase along `order`, so checking all earlier passages gives the exact same
`Passage` list as checking only `passages[-1]`.

### Rules
- An empty `order` returns `[]`.
- `switch_time` must be finite and `>= 0`, otherwise raise `ValueError` naming
  `switch_time`.
- `schedule` does not check the no-overtaking rule: valid orders come from
  [decode](encoding.md#decode).
- `schedule` does not modify its inputs.

## Objectives
In `src/aim/fitness.py`. Lower is better for both.

- `clearing_time(passages: list[Passage]) -> float`:
  `max(p.release_time for p in passages)`, or `0.0` for an empty list.
  *(At Stage 1, release times strictly increase along `order`, so this equals
  `passages[-1].release_time`. At Stage 2, parallel compatible passages can
  finish in any order, so `max` is required.)*
- `average_waiting_time(passages: list[Passage]) -> float`:
  the mean `waiting_time` across `passages`, or `0.0` for an empty list.
- `OBJECTIVES = ("clearing_time", "average_waiting_time")`.

`evaluate(code: str, vehicles: list[Vehicle], objective: str = "clearing_time", switch_time: float = SWITCH_TIME) -> float`
is the one function the GA calls: `decode(code, vehicles)`, then `schedule`,
then the chosen objective.
- `objective` not in `OBJECTIVES` raises `ValueError` naming `objective`;
- an invalid code raises the `ValueError` from `decode`;
- an invalid `switch_time` raises the `ValueError` from `schedule`.

## Worked examples

### Example 1 — Stage-1 regression (all switches conflict)
Vehicles (all `movement="straight"`, `crossing_time=2.0`), `switch_time = 1.0`:
- `L1`: lane `L`, `arrival_time=0.0`
- `L2`: lane `L`, `arrival_time=1.0`
- `U1`: lane `U`, `arrival_time=0.5`

| Code | Order | `(entry, release)` per car | `clearing_time` | `average_waiting_time` |
|---|---|---|---|---|
| `"LUL"` (FCFS) | `[L1, U1, L2]` | `L1:(0.0, 2.0)`, `U1:(3.0, 5.0)`, `L2:(6.0, 8.0)` | `8.0` | `2.5` (`7.5 / 3`) |
| `"LLU"` | `[L1, L2, U1]` | `L1:(0.0, 2.0)`, `L2:(2.0, 4.0)`, `U1:(5.0, 7.0)` | `7.0` | `1.8333...` (`5.5 / 3`) |
| `"ULL"` | `[U1, L1, L2]` | `U1:(0.5, 2.5)`, `L1:(3.5, 5.5)`, `L2:(5.5, 7.5)` | `7.5` | `2.6666...` (`8.0 / 3`) |

Results are identical to Stage 1.

### Example 2 — Stage-2 parallel crossing (compatible group vs split)
Vehicles (all `movement="straight"`, `crossing_time=2.0`), `switch_time = 1.0`:
- `L1`: lane `L`, `arrival_time=0.0`
- `U1`: lane `U`, `arrival_time=0.2`
- `R1`: lane `R`, `arrival_time=0.5`

`L1` and `R1` are compatible; `U1` conflicts with both `L1` and `R1`.

| Code | Order | `(entry, release)` per car | `clearing_time` | `average_waiting_time` |
|---|---|---|---|---|
| `"LUR"` (FCFS) | `[L1, U1, R1]` | `L1:(0.0, 2.0)`, `U1:(3.0, 5.0)`, `R1:(6.0, 8.0)` | `8.0` | `2.7666...` (`8.3 / 3`) |
| `"LRU"` | `[L1, R1, U1]` | `L1:(0.0, 2.0)`, `R1:(0.5, 2.5)`, `U1:(3.5, 5.5)` | `5.5` | `1.1` (`3.3 / 3`) |
| `"ULR"` | `[U1, L1, R1]` | `U1:(0.2, 2.2)`, `L1:(3.2, 5.2)`, `R1:(3.2, 5.2)` | `5.2` | `1.9666...` (`5.9 / 3`) |

In `"LRU"`, `R1` enters at `0.5` while `L1` is still crossing, and `U1` waits
for both (`max(2.0 + 1.0, 2.5 + 1.0) = 3.5`). In `"ULR"`, `L1` and `R1` enter
simultaneously at `3.2`. Notice that `"ULR"` wins `clearing_time` (`5.2`) while
`"LRU"` wins `average_waiting_time` (`1.1`).

### Example 3 — Non-adjacent conflict and `max` release time
Vehicles (all `arrival_time=0.0`), `switch_time = 1.0`:
- `L1`: lane `L`, `movement="straight"`, `crossing_time=4.0` (exits east)
- `R1`: lane `R`, `movement="straight"`, `crossing_time=2.0` (exits west)
- `D1`: lane `D`, `movement="right"`, `crossing_time=2.0` (exits east)

`L1` and `R1` are compatible; `R1` and `D1` are compatible; **`L1` and `D1`
conflict** (same east exit).

- Order `[L1, R1]` (code `"LR"`):
  `L1:(0.0, 4.0)`, `R1:(0.0, 2.0)` -> `clearing_time = max(4.0, 2.0) = 4.0`
  (not `passages[-1].release_time = 2.0`), `average_waiting_time = 0.0`.
- Order `[L1, R1, D1]` (code `"LRD"`):
  `L1:(0.0, 4.0)`, `R1:(0.0, 2.0)`, `D1:(5.0, 7.0)` (constrained by earlier
  conflicting `L1`, even though `D1` is compatible with its immediate
  predecessor `R1`) -> `clearing_time = 7.0`, `average_waiting_time = 1.6666...`
  (`5.0 / 3`).

Compare floats with `pytest.approx`.

## Properties (useful for tests)
For any valid order and `switch_time >= 0`:
- **Precedence and safety:** for every pair of indices `i < j` in `passages`:
  - if `passages[i].vehicle.lane == passages[j].vehicle.lane`:
    `passages[j].entry_time >= passages[i].release_time`;
  - if `passages[i].vehicle.lane != passages[j].vehicle.lane` and
    `vehicles_conflict(passages[i].vehicle, passages[j].vehicle)`:
    `passages[j].entry_time >= passages[i].release_time + switch_time`.
- **No conflicting overlap:** no two same-lane or conflicting passages overlap
  in `[entry_time, release_time)`.
- **Non-negative wait:** every `waiting_time >= 0.0`.
- **Lower bounds on `clearing_time`:**
  - `clearing_time >= max(v.arrival_time + v.crossing_time for v in order)` (for
    non-empty `order`);
  - for every lane present in `order`,
    `clearing_time >= sum(v.crossing_time for v in lane_cars)`.
- **No switch cost without conflicts:** if all vehicles belong to one lane, or
  are pairwise compatible (e.g. one `L straight` and one `R straight`),
  `schedule` and both objectives do not depend on `switch_time`.
- **Monotonicity in `switch_time`:** a larger `switch_time` never decreases any
  `entry_time`, `release_time`, `clearing_time`, or `average_waiting_time`.
- **Parallel speedup:** on a batch of pairwise compatible vehicles arriving at
  `0.0`, every vehicle has `waiting_time == 0.0` and
  `clearing_time == max(v.crossing_time for v in order)` (strictly less than
  `sum(v.crossing_time)` when there are 2 or more cars).
- **Stage-1 equivalence:** on any Stage-1 input (lanes in `STAGE1_LANES`,
  movement `"straight"`), `schedule`, `clearing_time`, `average_waiting_time`
  and `evaluate` match the Stage-1 sequential values exactly (and with
  `switch_time = 0.0` and all arrivals at `0.0`, every Stage-1 order ties at
  `sum(v.crossing_time)`).

## Suggested tickets
1. Stage-2 parallel `schedule` and `clearing_time` (using `aim.compatibility`).
   Files: `src/aim/fitness.py`, `tests/test_fitness.py`.
   Depends on: Stage-2 model ticket (`specs/model.md`) and compatibility ticket
   (`specs/compatibility.md`).

## Not in this spec
- Max and standard deviation of waiting time, throughput: [kpis.md](kpis.md).
- Which `(lane, movement)` pairs conflict or are compatible:
  [compatibility.md](compatibility.md).
- Live controller enforcing parallel releases in SUMO:
  [controller.md](controller.md).
- Two adjacent intersections (Stage 3): `network.md` (later).
- A second time per car (full zone occupancy separate from following headway)
  used only for conflicting switches: to add only if SUMO calibration shows a
  single `crossing_time` per car is too rough.
