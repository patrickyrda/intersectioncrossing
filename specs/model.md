# Model: intersection, lanes and vehicles

Defines the intersection geometry, the lane labels, the allowed vehicle
movements, the `Vehicle` data structure, and the per-lane queue ordering.
Covers Stage 2 (one intersection with two-way roads); Stage 1 (one-way roads,
straight only) is the subset using only lanes `L`, `U` and movement
`"straight"`.

Which pairs of `(lane, movement)` conflict or may cross simultaneously is
defined in [compatibility.md](compatibility.md); how a passing order is timed
and scored is defined in [fitness.md](fitness.md).

## Intersection
- Two two-way roads cross at one intersection, with no traffic lights, no
  pedestrians, and right-hand traffic.
- Each road has one incoming lane and one outgoing lane per direction: four
  incoming approaches in total (`L`, `R`, `U`, `D`).
- Every vehicle is autonomous and performs one of three movements: `"straight"`,
  `"left"`, or `"right"`. U-turns are not allowed.
- Each incoming lane is a single FIFO queue: there is no overtaking inside a
  lane, even when consecutive vehicles in the same lane have different
  movements.
- Stage 1 is the special case restricted to incoming lanes `L` and `U` with
  movement `"straight"`.

## Lanes and movements
In `src/aim/model.py`:

- `LANES: tuple[str, ...] = ("L", "R", "U", "D")`
- `STAGE1_LANES: tuple[str, ...] = ("L", "U")`
- `MOVEMENTS: tuple[str, ...] = ("straight", "left", "right")`

`STAGE1_LANES` preserves Stage-1 compatibility: modules that still target
Stage 1 only (such as the Stage-1 batch generator and Stage-1 SUMO network and
environment) import `STAGE1_LANES` until their own Stage-2 specs and tickets are
implemented, and Stage-1 benchmarks remain reproducible.

Each lane label identifies the incoming approach (where the vehicle comes
from), and each movement identifies where it exits (right-hand traffic):

| Lane | Comes from | `straight` heads to | `left` heads to | `right` heads to |
|---|---|---|---|---|
| `L` | west (left) | east (right) | north (up) | south (down) |
| `R` | east (right) | west (left) | south (down) | north (up) |
| `U` | north (up) | south (down) | east (right) | west (left) |
| `D` | south (down) | north (up) | west (left) | east (right) |

Every lane label is a single uppercase ASCII character so that passing-order
codes remain compact strings such as `"LRUDLL"` ([encoding.md](encoding.md)).

## Vehicle
`Vehicle` is a frozen dataclass in `src/aim/model.py`:

| Field | Type | Meaning | Rule |
|---|---|---|---|
| `id` | `str` | unique name, e.g. `"L1"` | not empty |
| `lane` | `str` | incoming lane label | one of `LANES` |
| `movement` | `str` | manoeuvre at the intersection (required; no default) | one of `MOVEMENTS` |
| `arrival_time` | `float` | seconds: earliest time it could enter the conflict zone in free flow | finite and `>= 0` (`nan` and `inf` are invalid) |
| `crossing_time` | `float` | seconds: minimum time between this car entering the conflict zone and the next car of its lane entering (see [fitness.md](fitness.md#the-two-times)) | finite and `> 0` (`nan` and `inf` are invalid) |

- An invalid value raises `ValueError` when the vehicle is created
  (in `__post_init__`), with a message that names the field.
- Times are in seconds.
- `crossing_time` belongs to each vehicle, so turning vehicles may carry a
  different `crossing_time` than straight-going vehicles if calibration shows
  they need one.
- `arrival_time` does not include waiting in a queue. The actual entry time
  and waiting time come from the passing order and are computed by the fitness
  ([fitness.md](fitness.md)), never stored in `Vehicle`.
- Vehicles are immutable: optimizers never modify them.

Example:
```python
Vehicle(id="L1", lane="L", movement="left", arrival_time=0.0, crossing_time=2.0)
```

## Lane order
`lane_queues(vehicles: list[Vehicle]) -> dict[str, list[Vehicle]]` in
`src/aim/model.py`:
- one key per lane label that has at least one vehicle, ordered according to
  `LANES`;
- each list sorted by `arrival_time`, ties broken by `id` (string order);
- duplicate `id`s in the input raise `ValueError`;
- the input list is not modified;
- an empty input returns `{}`.

This is the order in which the cars of one lane must cross (no overtaking),
regardless of their `movement`.

Within a lane, arrival times must follow the physical order of the cars: a car
never has an earlier `arrival_time` than the car ahead of it. Whatever creates
vehicles (the batch generator, the SUMO interface) must guarantee it, for
example by raising a car's `arrival_time` to at least that of the car ahead.

## Worked example
Input vehicles:
- `U1` (`lane="U"`, `movement="right"`, `arrival_time=1.0`, `crossing_time=2.0`)
- `L2` (`lane="L"`, `movement="left"`, `arrival_time=3.0`, `crossing_time=2.0`)
- `L1` (`lane="L"`, `movement="straight"`, `arrival_time=0.5`, `crossing_time=2.0`)
- `R1` (`lane="R"`, `movement="straight"`, `arrival_time=0.5`, `crossing_time=2.0`)
- `D1` (`lane="D"`, `movement="left"`, `arrival_time=2.0`, `crossing_time=2.0`)

`lane_queues(vehicles)` returns (in `LANES` key order `"L"`, `"R"`, `"U"`, `"D"`):
```python
{
    "L": [L1, L2],
    "R": [R1],
    "U": [U1],
    "D": [D1],
}
```
Notice that `L1` (`"straight"`) stays ahead of `L2` (`"left"`) in lane `L`, and
that if a lane has no vehicles (e.g. a Stage-1 batch with only `L` and `U`),
that key is omitted (`{"L": ..., "U": ...}`).

## Properties (useful for tests)
- `STAGE1_LANES` is a subset of `LANES`, and every label in `LANES` is a
  unique single-character string.
- Any valid Stage-1 `Vehicle` (lane in `STAGE1_LANES`, movement `"straight"`)
  remains valid at Stage 2.
- For any valid list of vehicles, `lane_queues(vehicles)` partitions all
  vehicles without loss or duplication:
  `sum(len(q) for q in queues.values()) == len(vehicles)`.
- Keys of `lane_queues(vehicles)` appear in `LANES` order and every queue is
  non-empty and sorted by `(arrival_time, id)`.
- `lane_queues` preserves `movement` and never mutates the input list.

## Suggested tickets
1. Stage-1 lane constant isolation: add `STAGE1_LANES = ("L", "U")` in
   `src/aim/model.py` and switch Stage-1-only modules that iterate over all
   lanes (`src/aim/generator.py`, `src/aim/sumo_network.py`, `src/aim/sumo_env.py`,
   and their Stage-1 tests) to import `STAGE1_LANES` instead of `LANES` (may be
   split across two small tickets to stay within 3 files per ticket).
2. Stage-2 model expansion: update `LANES = ("L", "R", "U", "D")` and
   `MOVEMENTS = ("straight", "left", "right")` in `src/aim/model.py` and update
   `tests/test_model.py`. Depends on ticket 1 so every Stage-1 test stays green.

## Not in this spec
- Which `(lane, movement)` pairs conflict or can cross together:
  [compatibility.md](compatibility.md).
- Parallel scheduling and conflict-aware fitness: [fitness.md](fitness.md).
- Random generation of lanes and movements: [dataset.md](dataset.md).
- Two-way SUMO network geometry and routes: [sumo_network.md](sumo_network.md).
- Multi-lane approaches (dedicated left/right turn lanes), U-turns, and two
  adjacent intersections (Stage 3).
