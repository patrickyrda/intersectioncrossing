# Compatibility: which movements can share the intersection

Defines which pairs of `(lane, movement)` manoeuvres can occupy the Stage-2
intersection simultaneously without colliding, and which pairs conflict.
Replaces the Stage-1 rule ("every switch between different lanes is a conflict")
while staying 100% backward-compatible with Stage 1. Stage 2. Builds on
[model.md](model.md). Used by [fitness.md](fitness.md) and
[controller.md](controller.md).

All code lives in `src/aim/compatibility.py` (pure Python, standard library
only; never imports SUMO or TraCI).

## Manoeuvres and conflict rules
A **manoeuvre** is a `(lane, movement)` pair (`Manoeuvre = tuple[str, str]`),
with `lane` in `LANES` (`("L", "R", "U", "D")`) and `movement` in `MOVEMENTS`
(`("straight", "left", "right")`), giving 12 manoeuvres in total.

Under the Stage-2 geometry of [model.md](model.md) (right-hand traffic, 4 arms,
1 incoming lane and 1 outgoing lane per arm, no U-turns), two manoeuvres `a`
and `b` **cannot** share the intersection simultaneously (they **conflict**) if
any of the following holds:
1. **Same incoming lane (`a[0] == b[0]`):** vehicles share the same single-lane
   approach queue and can never enter simultaneously (no overtaking). Note: in
   [fitness.md](fitness.md), same-lane vehicles are separated by `crossing_time`
   only (no `switch_time`); `switch_time` applies only to conflicting vehicles
   from **different** lanes.
2. **Same outgoing arm (merging conflict):** because each outgoing road has a
   single lane, two movements exiting to the same direction (e.g.
   `("L", "straight")` and `("D", "right")`, both exiting east) merge into one
   lane and conflict.
3. **Crossing trajectories:** their paths intersect inside the junction
   (e.g. `("L", "straight")` and `("U", "straight")`).
4. **Opposite left turns (`("L", "left")` / `("R", "left")` and `("U", "left")`
   / `("D", "left")`):** treated as **conflicting** (conservative safety rule).
   On a compact single-lane-per-direction junction (radius ~5 m, lane width
   3.2 m), opposing left-turn arcs pass ~0.94 m center-to-center — less than a
   standard 1.8 m car width — so treating them as conflicting prevents
   collisions in SUMO regardless of junction radius.

All remaining pairs of manoeuvres from different lanes have disjoint paths
separated by at least one full lane width (>= 3.2 m) and are **compatible**
(they may cross simultaneously with zero switch delay).

## Compatibility table
With 12 manoeuvres, there are 66 unordered distinct pairs: **24 compatible**
and **42 conflicting** (12 same-lane, 12 merging, 16 crossing, 2 opposite
left turns). The table is symmetric under 90-degree clockwise rotation
(`L -> U -> R -> D -> L`):

| Lane | Movement | Exits to | # | Compatible manoeuvres |
|---|---|---|---|---|
| `L` | `straight` | east | 3 | `("R", "straight")`, `("R", "right")`, `("U", "right")` |
| `L` | `left` | north | 2 | `("U", "right")`, `("D", "right")` |
| `L` | `right` | south | 7 | `("R", "straight")`, `("R", "right")`, `("U", "left")`, `("U", "right")`, `("D", "straight")`, `("D", "left")`, `("D", "right")` |
| `R` | `straight` | west | 3 | `("L", "straight")`, `("L", "right")`, `("D", "right")` |
| `R` | `left` | south | 2 | `("U", "right")`, `("D", "right")` |
| `R` | `right` | north | 7 | `("L", "straight")`, `("L", "right")`, `("U", "straight")`, `("U", "left")`, `("U", "right")`, `("D", "left")`, `("D", "right")` |
| `U` | `straight` | south | 3 | `("R", "right")`, `("D", "straight")`, `("D", "right")` |
| `U` | `left` | east | 2 | `("L", "right")`, `("R", "right")` |
| `U` | `right` | west | 7 | `("L", "straight")`, `("L", "left")`, `("L", "right")`, `("R", "left")`, `("R", "right")`, `("D", "straight")`, `("D", "right")` |
| `D` | `straight` | north | 3 | `("L", "right")`, `("U", "straight")`, `("U", "right")` |
| `D` | `left` | west | 2 | `("L", "right")`, `("R", "right")` |
| `D` | `right` | east | 7 | `("L", "left")`, `("L", "right")`, `("R", "straight")`, `("R", "left")`, `("R", "right")`, `("U", "straight")`, `("U", "right")` |

**Stage 1 backward compatibility:** restricted to Stage 1's two manoeuvres
`("L", "straight")` and `("U", "straight")`, the pair is conflicting. Every
switch between `L` and `U` therefore remains a conflict, preserving Stage 1
behaviour identically.

## Constants and functions
In `src/aim/compatibility.py`:

- `Manoeuvre = tuple[str, str]` — type alias for a `(lane, movement)` pair.
- `COMPATIBLE_PAIRS: frozenset[frozenset[Manoeuvre]]` — immutable set of the 24
  unordered compatible manoeuvre pairs from the table above (each element is a
  2-element `frozenset({a, b})`).

### `are_compatible`
`are_compatible(a: Manoeuvre, b: Manoeuvre) -> bool`
- Returns `True` if manoeuvres `a` and `b` may share the intersection
  simultaneously (`frozenset((a, b)) in COMPATIBLE_PAIRS`), else `False`.
- Returns `False` whenever `a[0] == b[0]` (including `a == b`).

### `conflicts`
`conflicts(a: Manoeuvre, b: Manoeuvre) -> bool`
- Exact logical complement of `are_compatible`: returns
  `not are_compatible(a, b)` (after validating both arguments).

### `vehicles_compatible` and `vehicles_conflict`
- `vehicles_compatible(v1: Vehicle, v2: Vehicle) -> bool`:
  returns `are_compatible((v1.lane, v1.movement), (v2.lane, v2.movement))`.
- `vehicles_conflict(v1: Vehicle, v2: Vehicle) -> bool`:
  returns `not vehicles_compatible(v1, v2)`.

## Rules
- In `are_compatible(a, b)` and `conflicts(a, b)`:
  - `a` and `b` must each be a 2-tuple `(lane, movement)` with `lane in LANES`
    and `movement in MOVEMENTS`; otherwise raise `ValueError` naming `a` or
    `b`.
- `COMPATIBLE_PAIRS` is immutable (`frozenset` of `frozenset`s); no global
  mutable state.
- None of the functions mutate their inputs.

## Worked example
Given six vehicles:
- `L1 = Vehicle("L1", "L", "straight", 0.0, 2.0)` (west -> east)
- `R1 = Vehicle("R1", "R", "straight", 0.0, 2.0)` (east -> west)
- `D1 = Vehicle("D1", "D", "right", 0.0, 2.0)` (south -> east)
- `U1 = Vehicle("U1", "U", "right", 0.0, 2.0)` (north -> west)
- `L2 = Vehicle("L2", "L", "left", 1.0, 2.0)` (west -> north)
- `R2 = Vehicle("R2", "R", "left", 1.0, 2.0)` (east -> south)

| Call | Result | Reason |
|---|---|---|
| `vehicles_compatible(L1, R1)` | `True` | Opposite straight paths (parallel, disjoint) |
| `vehicles_compatible(L1, U1)` | `True` | `L straight` (bottom half) and `U right` (NW corner) do not cross or merge |
| `vehicles_compatible(L1, D1)` | `False` | Both exit to east (merging conflict on single outgoing lane) |
| `vehicles_compatible(L1, L2)` | `False` | Same incoming lane `L` (cannot enter simultaneously) |
| `vehicles_compatible(L2, R2)` | `False` | Opposite left turns (conservative safety rule) |
| `vehicles_conflict(L1, R1)` | `False` | Complement of `vehicles_compatible` |

## Properties (useful for tests)
- `len(COMPATIBLE_PAIRS) == 24`, and every element has size 2 with both
  endpoints valid `(lane, movement)` pairs from distinct lanes.
- **Irreflexive compatibility / reflexive conflict:** for every valid manoeuvre
  `m`, `are_compatible(m, m) is False` and `conflicts(m, m) is True`.
- **Symmetry:** for all valid `a, b`, `are_compatible(a, b) == are_compatible(b, a)`
  and `conflicts(a, b) == conflicts(b, a)`.
- **Complement:** `conflicts(a, b) is (not are_compatible(a, b))` for all valid
  `a, b`.
- **Same incoming lane never compatible:** if `a[0] == b[0]`, then
  `are_compatible(a, b) is False`.
- **Same outgoing arm never compatible:** two manoeuvres exiting to the same
  direction always have `conflicts(a, b) is True`.
- **90-degree rotational symmetry:** rotating both lanes by `L -> U -> R -> D -> L`
  preserves `are_compatible` and `conflicts` for all 144 ordered pairs.
- **Stage 1 compatibility:** `conflicts(("L", "straight"), ("U", "straight")) is True`.
- **Vehicle wrappers agree:** `vehicles_compatible(v1, v2) == are_compatible((v1.lane, v1.movement), (v2.lane, v2.movement))`.

## Suggested tickets
1. Compatibility table and helpers (`Manoeuvre`, `COMPATIBLE_PAIRS`,
   `are_compatible`, `conflicts`, `vehicles_compatible`, `vehicles_conflict`).
   Files: `src/aim/compatibility.py`, `tests/test_compatibility.py`.
   Depends on: Stage-2 model ticket (`specs/model.md`).

## Not in this spec
- How compatible vehicles are scheduled in parallel and how `switch_time` vs
  same-lane `crossing_time` are applied: [fitness.md](fitness.md).
- Enforcing simultaneous releases of compatible vehicles in SUMO:
  [controller.md](controller.md) and [sumo_network.md](sumo_network.md)
  (including verifying that SUMO's generated junction `foes` match this table
  with zero collisions).
- Different `switch_time` values per conflict type (e.g. separate merge vs
  crossing times): not planned unless SUMO calibration shows it is needed.
- Multi-lane approaches (where merging or opposite left turns could behave
  differently).
