# Fitness: schedule, clearing time, waiting time

Turns a passing order into the times at which each car enters the conflict zone
and releases it to the next car, then scores it. Stage 1 only (see
[model.md](model.md)).

The GA minimizes the **clearing time** by default: the release time of the last
car of the sequence (about when it leaves the conflict zone), measured from
t = 0. The average waiting time is the alternative objective (see
[Objectives](#objectives)).

## The two times
Two durations drive everything. Keep their roles apart:

| | `crossing_time` | `switch_time` |
|---|---|---|
| What it is | For car k: the minimum time between car k entering the zone and the next car of the **same lane** (the one right behind it) entering. The next car follows car k: it does not wait for car k to leave the zone. It covers car k accelerating from its waiting position until it is a safe distance ahead of that next car, so it depends on car k (its acceleration, its length). Safety with cars from **other lanes** (crossing, or later turning) is not part of it: that is `switch_time`. | Extra time added each time the right of way passes to a car from a **different lane** (a switch). It covers waiting until the zone is completely empty (the previous car may still be inside when its `crossing_time` ends) plus a safety margin. |
| Belongs to | Each car: a field of `Vehicle` ([model.md](model.md#vehicle)). Cars can differ (a truck is slower). | The intersection: one value for all switches. |
| Where it is set | By whatever creates the vehicles: the batch generator (default `2.0` s, a parameter), later `sumo_env`, which computes it from speed and length. | A parameter of the functions below, default `SWITCH_TIME = 1.0` s in `src/aim/fitness.py`. |
| The fitness | Reads it from each vehicle. Never changes it and takes no parameter for it. | Takes it as a parameter (`switch_time`). |

Both defaults are placeholders: they will be calibrated in SUMO by measuring a
queue discharging (gap between two cars of the same lane, and the extra gap when
the other road gets the right of way). Cars that start from a stop will probably
need about 3 s.

Other words used below:
- **Switch:** two consecutive cars in the passing order come from different
  lanes. It is not a turn and not a car changing lane.
- **Conflict:** two lanes whose paths cross. At stage 1, `L` and `U` cross, so
  **every switch is a conflict** and pays `switch_time`. Stage 2 will add lanes
  that do not cross (e.g. `L` and `R`, opposite directions): switching between
  them will cost nothing, and this spec will get a compatibility table.
- **Entry time:** when a car enters the conflict zone.
- **Release time:** `entry_time + crossing_time`, when the next car may enter:
  right away if it comes from the same lane, after `switch_time` if it comes
  from another lane. The car may still be inside the zone at that moment.
- **Waiting time:** `entry_time - arrival_time`, always `>= 0`.
- **Clearing time:** the release time of the last car, measured from t = 0. It
  stands for the moment the last car leaves the zone.

## Schedule
In `src/aim/fitness.py`:

`SWITCH_TIME: float = 1.0`, the default switch time in seconds.

`Passage` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `vehicle` | `Vehicle` | the car |
| `entry_time` | `float` | when it enters the conflict zone |
| `release_time` | `float` | `entry_time + vehicle.crossing_time`: when the next car may enter |

with a property `waiting_time = entry_time - vehicle.arrival_time`.

`schedule(order: list[Vehicle], switch_time: float = SWITCH_TIME) -> list[Passage]`
returns one `Passage` per vehicle, in the same order. The cars enter the conflict
zone one after another:
- the first car enters at its `arrival_time` (no switch time before it);
- each next car enters at `max(arrival_time, previous release_time + gap)`, where
  `gap` is `switch_time` if its lane differs from the previous car's lane, else `0`;
- `release_time = entry_time + crossing_time`.

Rules:
- an empty order gives `[]`;
- `switch_time` must be finite and `>= 0`, otherwise `ValueError` naming `switch_time`;
- it does not check the no-overtaking rule: valid orders come from
  [decode](encoding.md#decode);
- it does not modify its inputs.

Example input:

| Car | Lane | `arrival_time` | `crossing_time` |
|---|---|---|---|
| L1 | L | 0.0 | 2.0 |
| L2 | L | 1.0 | 2.0 |
| U1 | U | 0.5 | 2.0 |

`crossing_time` is stored on each car (here all three use 2.0); `switch_time = 1.0`
is passed to `schedule`.

Order `[L1, U1, L2]` (code `"LUL"`, which is also FCFS):

| Car | Arrival | Gap before it | Entry | Release | Waiting |
|---|---|---|---|---|---|
| L1 | 0.0 | none (first car) | 0.0 | 2.0 | 0.0 |
| U1 | 0.5 | switch: 1.0 | max(0.5, 2.0 + 1.0) = 3.0 | 5.0 | 2.5 |
| L2 | 1.0 | switch: 1.0 | max(1.0, 5.0 + 1.0) = 6.0 | 8.0 | 5.0 |

Order `[L1, L2, U1]` (code `"LLU"`):

| Car | Arrival | Gap before it | Entry | Release | Waiting |
|---|---|---|---|---|---|
| L1 | 0.0 | none (first car) | 0.0 | 2.0 | 0.0 |
| L2 | 1.0 | same lane: 0 | max(1.0, 2.0) = 2.0 | 4.0 | 1.0 |
| U1 | 0.5 | switch: 1.0 | max(0.5, 4.0 + 1.0) = 5.0 | 7.0 | 4.5 |

The zone can stay empty: with `L1` (`arrival_time` 0.0, `crossing_time` 2.0) and
`U1` (`arrival_time` 10.0, `crossing_time` 2.0), order `[L1, U1]` gives entries 0.0
and 10.0 (U1 does not wait).

## Objectives
In `src/aim/fitness.py`. Lower is better for both.

- `clearing_time(passages: list[Passage]) -> float`: the `release_time` of the last
  passage; `0.0` for an empty list.
- `average_waiting_time(passages: list[Passage]) -> float`: the mean
  `waiting_time`; `0.0` for an empty list.
- `OBJECTIVES = ("clearing_time", "average_waiting_time")`.

`evaluate(code: str, vehicles: list[Vehicle], objective: str = "clearing_time", switch_time: float = SWITCH_TIME) -> float`
is the one function the GA calls: `decode(code, vehicles)`, then `schedule`,
then the chosen objective.
- `objective` not in `OBJECTIVES` raises `ValueError` naming `objective`;
- an invalid code raises the `ValueError` from `decode`.

Examples, with the three cars above and `switch_time = 1.0`:

| Code | `clearing_time` | `average_waiting_time` |
|---|---|---|
| `"LUL"` (FCFS) | 8.0 | 2.5 |
| `"LLU"` | 7.0 | 1.8333... (5.5 / 3) |
| `"ULL"` | 7.5 | 2.6666... (8 / 3) |

`"LLU"` beats FCFS on both objectives: grouping cars of the same lane avoids
switches. Compare floats with `pytest.approx`.

## Properties (useful for tests)
For any valid order:
- each `entry_time >= previous release_time`, plus `switch_time` after a switch;
- release times strictly increase along the order, so the last one is the largest;
- every `waiting_time >= 0`;
- `clearing_time >= sum of all crossing_time`;
- with cars from one lane only, no switch is paid: the result does not depend on
  `switch_time`;
- a larger `switch_time` never gives a smaller `clearing_time`;
- with `switch_time = 0` and all cars arriving at 0, every order gives the same
  `clearing_time`: the sum of the crossing times.

## Suggested tickets
1. `SWITCH_TIME`, `Passage`, `schedule`. Files: `src/aim/fitness.py`,
   `tests/test_fitness.py`.
2. `clearing_time`, `average_waiting_time`, `OBJECTIVES`, `evaluate`. Same files.
   Depends on ticket 1 and on `decode`.

## Not in this spec
- Max and standard deviation of waiting time, throughput: `kpis.md`.
- Where `crossing_time` values come from: the batch generator (`dataset.md`) and
  SUMO (`sumo.md`).
- Lanes that do not cross (stage 2) and two intersections (stage 3).
- A second time per car (how long it fully occupies the zone, separate from the
  following gap), used only for switches. To add only if SUMO shows that a single
  `crossing_time` per car is too rough.
