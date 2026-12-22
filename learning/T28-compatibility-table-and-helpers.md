# T28 - Compatibility table and helpers (#59)

## 1. Description

`src/aim/compatibility.py` says which pairs of Stage-2 manoeuvres (a `(lane, movement)` tuple such as `("L", "straight")`) may use the intersection at the same time. The table `COMPATIBLE_PAIRS` holds the 24 compatible unordered pairs from the spec, and every other pair conflicts. `are_compatible` and `conflicts` take two raw manoeuvres and check that both are valid before the lookup, while `vehicles_compatible` and `vehicles_conflict` do the same for two `Vehicle` objects. The project needs this because the Stage-2 fitness and the GA must know which vehicles can cross together, and it must keep the Stage-1 rule (`L straight` and `U straight` still conflict). The module is pure Python and never imports SUMO or TraCI.

## 2. Call flow

Main function: `vehicles_conflict(v1, v2)`. It returns `True` when two vehicles cannot share the intersection. Input: two `Vehicle` objects. Output: a `bool`.

The real call chain is `vehicles_conflict` -> `vehicles_compatible` -> `are_compatible` -> `_check_manoeuvre` (for `a`, then for `b`) -> the lookup in `COMPATIBLE_PAIRS`.

```mermaid
sequenceDiagram
    participant C as caller
    participant VC as vehicles_conflict
    participant VK as vehicles_compatible
    participant AC as are_compatible
    participant CM as _check_manoeuvre
    participant T as COMPATIBLE_PAIRS

    C->>VC: v1, v2 (Vehicle)
    VC->>VK: v1, v2
    VK->>AC: a = (v1.lane, v1.movement), b = (v2.lane, v2.movement)
    AC->>CM: name "a", manoeuvre a
    alt a is not a 2-tuple, or lane not in LANES, or movement not in MOVEMENTS
        CM-->>AC: raises ValueError naming a
        AC-->>C: ValueError propagates up through VK and VC
    else a is valid
        CM-->>AC: returns (no value)
        AC->>CM: name "b", manoeuvre b
        alt b is invalid
            CM-->>AC: raises ValueError naming b
            AC-->>C: ValueError propagates up through VK and VC
        else b is valid
            CM-->>AC: returns (no value)
            AC->>T: is frozenset((a, b)) a member?
            T-->>AC: True or False
            AC-->>VK: bool (are compatible)
            VK-->>VC: bool (are compatible)
            VC-->>C: not compatible, i.e. True when they conflict
        end
    end
```

Points to know for the oral:
- **The error branch is only reachable through raw manoeuvres.** `vehicles_conflict` can raise nothing itself, because `Vehicle.__post_init__` already rejects a bad lane or movement when the car is built. The `ValueError` branch is hit by `are_compatible` and `conflicts`, which take tuples directly.
- **`a` is checked before `b`.** If both are wrong, the message names `a`.
- **The lookup is a set membership test.** `frozenset((a, b))` ignores order, so `(L, straight)/(R, straight)` and the reverse give the same answer.
- **Same lane is never in the table**, so `L straight` and `L left` return `False` without a special case.
- **`conflicts` is the complement.** It is `not are_compatible(a, b)` after the same checks, so the two can never disagree.

## 3. Simulation

Input: five cars adapted from the spec's worked example. `L1`, `R1`, `D1` and `L2` are the spec's cars (same lanes, movements and arrival times). `U1` goes straight here instead of turning right, so that it shows a crossing conflict with `L1`. Each car is built with `Vehicle(id, lane, movement, arrival_time, crossing_time)`.

| Car | Lane | Movement | Arrival (s) | Crossing (s) | Manoeuvre `(lane, movement)` |
|---|---|---|---|---|---|
| L1 | L | straight | 0.0 | 2.0 | `("L", "straight")` |
| R1 | R | straight | 0.0 | 2.0 | `("R", "straight")` |
| U1 | U | straight | 0.0 | 2.0 | `("U", "straight")` |
| D1 | D | right | 0.0 | 2.0 | `("D", "right")` |
| L2 | L | left | 1.0 | 2.0 | `("L", "left")` |

Intermediate values for each pair: the manoeuvres built from the two cars, whether the unordered pair is in `COMPATIBLE_PAIRS`, and the results of `vehicles_compatible` and `vehicles_conflict`. The table is the real output of the script. The arrival times do not enter the compatibility check; they are printed only because the car is built with them.

Four pairs and one invalid case to look at:
- **Compatible: `L1` and `R1`.** Both are straight, opposite directions, parallel and disjoint. `("L","straight")` and `("R","straight")` are in the table, so `vehicles_compatible` is `True` and `vehicles_conflict` is `False`.
- **Crossing: `L1` and `U1`.** The two straight paths cross inside the junction (the Stage-1 rule is kept). The pair is not in the table, so `conflicts` is `True`.
- **Merging: `L1` and `D1`.** `L straight` and `D right` both exit east onto the single outgoing lane. The pair is not in the table, so `vehicles_conflict` is `True`.
- **Same lane: `L1` and `L2`.** Same incoming lane, so they never share the intersection. `vehicles_compatible` is `False`.
- **Invalid manoeuvre.** Raw tuples such as `("X", "straight")`, `("L", "uturn")`, `("L",)` and `["L", "straight"]` raise `ValueError`. The message names `a` or `b`.

Final output of `vehicles_conflict` for each pair is in the "vehicles_conflict" column of the pair table below.

### Script

File: `learning/scratch/issue-59.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-59.py
```

```python
"""Walkthrough script for #59: run vehicles_conflict on five cars adapted from the spec's worked example.

L1, R1, D1 and L2 are the spec's cars; U1 goes straight here instead of turning right,
to show a crossing conflict.
"""

from aim.compatibility import (
    COMPATIBLE_PAIRS,
    are_compatible,
    conflicts,
    vehicles_compatible,
    vehicles_conflict,
)
from aim.model import Vehicle

cars = [
    Vehicle("L1", "L", "straight", 0.0, 2.0),
    Vehicle("R1", "R", "straight", 0.0, 2.0),
    Vehicle("U1", "U", "straight", 0.0, 2.0),
    Vehicle("D1", "D", "right", 0.0, 2.0),
    Vehicle("L2", "L", "left", 1.0, 2.0),
]

print("=== 1. Input: five cars ===")
for v in cars:
    print(f"{v.id}: lane={v.lane} movement={v.movement} arrival={v.arrival_time} crossing={v.crossing_time}")

print()
print("=== 2. Manoeuvres built from each car (v.lane, v.movement) ===")
for v in cars:
    print(f"{v.id}: {(v.lane, v.movement)}")

print()
print("=== 3. Table size ===")
print(f"len(COMPATIBLE_PAIRS) = {len(COMPATIBLE_PAIRS)}")

print()
print("=== 4. Every pair of the five cars ===")
print(f"{'pair':<8}{'manoeuvres':<44}{'in table':<10}{'vehicles_compatible':<22}{'vehicles_conflict'}")
for i in range(len(cars)):
    for j in range(i + 1, len(cars)):
        a, b = cars[i], cars[j]
        ma = (a.lane, a.movement)
        mb = (b.lane, b.movement)
        in_table = frozenset((ma, mb)) in COMPATIBLE_PAIRS
        comp = vehicles_compatible(a, b)
        conf = vehicles_conflict(a, b)
        print(f"{a.id + '-' + b.id:<8}{str((ma, mb)):<44}{str(in_table):<10}{str(comp):<22}{conf}")

print()
print("=== 5. Compatible pair, crossing pair, merging pair, same-lane pair ===")
print("L1 vs R1 (compatible):")
print(f"  are_compatible(L1, R1) = {are_compatible(('L', 'straight'), ('R', 'straight'))}")
print(f"  vehicles_conflict(L1, R1) = {vehicles_conflict(cars[0], cars[1])}")
print("L1 vs U1 (crossing, Stage 1 pair):")
print(f"  conflicts(L1, U1) = {conflicts(('L', 'straight'), ('U', 'straight'))}")
print(f"  vehicles_conflict(L1, U1) = {vehicles_conflict(cars[0], cars[2])}")
print("L1 vs D1 (merging, both exit east):")
print(f"  are_compatible(L1, D1) = {are_compatible(('L', 'straight'), ('D', 'right'))}")
print(f"  vehicles_conflict(L1, D1) = {vehicles_conflict(cars[0], cars[3])}")
print("L1 vs L2 (same incoming lane):")
print(f"  vehicles_compatible(L1, L2) = {vehicles_compatible(cars[0], cars[4])}")

print()
print("=== 6. Invalid manoeuvres (error branch) ===")
bad_cases = [
    ("unknown lane", ("X", "straight"), ("R", "straight")),
    ("unknown movement", ("L", "uturn"), ("R", "straight")),
    ("one-element tuple", ("L",), ("R", "straight")),
    ("list, not tuple", ["L", "straight"], ("R", "straight")),
]
for label, bad_a, ok_b in bad_cases:
    for func in (are_compatible, conflicts):
        try:
            func(bad_a, ok_b)
            print(f"{label} in {func.__name__}: no error")
        except ValueError as exc:
            print(f"{label} in {func.__name__}: ValueError: {exc}")
try:
    conflicts(("L", "straight"), ("R", "uturn"))
except ValueError as exc:
    print(f"bad b in conflicts: ValueError: {exc}")
```

### Output

```
=== 1. Input: five cars ===
L1: lane=L movement=straight arrival=0.0 crossing=2.0
R1: lane=R movement=straight arrival=0.0 crossing=2.0
U1: lane=U movement=straight arrival=0.0 crossing=2.0
D1: lane=D movement=right arrival=0.0 crossing=2.0
L2: lane=L movement=left arrival=1.0 crossing=2.0

=== 2. Manoeuvres built from each car (v.lane, v.movement) ===
L1: ('L', 'straight')
R1: ('R', 'straight')
U1: ('U', 'straight')
D1: ('D', 'right')
L2: ('L', 'left')

=== 3. Table size ===
len(COMPATIBLE_PAIRS) = 24

=== 4. Every pair of the five cars ===
pair    manoeuvres                                  in table  vehicles_compatible   vehicles_conflict
L1-R1   (('L', 'straight'), ('R', 'straight'))      True      True                  False
L1-U1   (('L', 'straight'), ('U', 'straight'))      False     False                 True
L1-D1   (('L', 'straight'), ('D', 'right'))         False     False                 True
L1-L2   (('L', 'straight'), ('L', 'left'))          False     False                 True
R1-U1   (('R', 'straight'), ('U', 'straight'))      False     False                 True
R1-D1   (('R', 'straight'), ('D', 'right'))         True      True                  False
R1-L2   (('R', 'straight'), ('L', 'left'))          False     False                 True
U1-D1   (('U', 'straight'), ('D', 'right'))         True      True                  False
U1-L2   (('U', 'straight'), ('L', 'left'))          False     False                 True
D1-L2   (('D', 'right'), ('L', 'left'))             True      True                  False

=== 5. Compatible pair, crossing pair, merging pair, same-lane pair ===
L1 vs R1 (compatible):
  are_compatible(L1, R1) = True
  vehicles_conflict(L1, R1) = False
L1 vs U1 (crossing, Stage 1 pair):
  conflicts(L1, U1) = True
  vehicles_conflict(L1, U1) = True
L1 vs D1 (merging, both exit east):
  are_compatible(L1, D1) = False
  vehicles_conflict(L1, D1) = True
L1 vs L2 (same incoming lane):
  vehicles_compatible(L1, L2) = False

=== 6. Invalid manoeuvres (error branch) ===
unknown lane in are_compatible: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('X', 'straight')
unknown lane in conflicts: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('X', 'straight')
unknown movement in are_compatible: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('L', 'uturn')
unknown movement in conflicts: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('L', 'uturn')
one-element tuple in are_compatible: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('L',)
one-element tuple in conflicts: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('L',)
list, not tuple in are_compatible: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ['L', 'straight']
list, not tuple in conflicts: ValueError: a must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ['L', 'straight']
bad b in conflicts: ValueError: b must be one (lane, movement) tuple with lane in ('L', 'R', 'U', 'D') and movement in ('straight', 'left', 'right'), got ('R', 'uturn')
```

### Reading the output

- **Section 4 is the full table.** Of the 10 pairs, 4 are compatible (`L1-R1`, `R1-D1`, `U1-D1`, `D1-L2`), and the other 6 conflict. The `in table` column and the `vehicles_compatible` column always agree, because `vehicles_compatible` ends in the same lookup.
- **Section 5 shows the three behaviours.** The compatible pair gives `True`, the crossing pair and merging pair give `True` for the conflict, and the same-lane pair is `False` with no special branch.
- **Section 6 shows the error branch.** Each of the four bad forms raises `ValueError` from both `are_compatible` and `conflicts`, and the message names `a` (or `b` for the last line, where only `b` is bad).
