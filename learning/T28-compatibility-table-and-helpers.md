# T28 - Compatibility table and helpers (#59)

## 1. Description

`src/aim/compatibility.py` says which pairs of Stage-2 manoeuvres (a `(lane, movement)` tuple such as `("L", "straight")`) may use the intersection at the same time. The table `COMPATIBLE_PAIRS` holds the 24 compatible unordered pairs from the spec, and every other pair conflicts. `vehicles_compatible` looks up the pair of two vehicles in that table, and `vehicles_conflict` returns the opposite. The Stage-2 fitness and the GA need this to know which vehicles can cross together. The module is pure Python and never imports SUMO or TraCI.

## 2. Call flow

Main function: `vehicles_conflict(v1, v2)`. It returns `True` when two vehicles cannot share the intersection. Input: two `Vehicle` objects. Output: a `bool`.

The real call chain is `vehicles_conflict` -> `vehicles_compatible` -> lookup of the unordered pair in `COMPATIBLE_PAIRS` -> `bool`, then `not` in `vehicles_conflict`. The diagram has no loop and no error branch, because these functions raise nothing. The module does no validation: `Vehicle` rejects an invalid lane or movement when it is created (`src/aim/model.py`).

```mermaid
sequenceDiagram
    participant C as caller
    participant VC as vehicles_conflict
    participant VK as vehicles_compatible
    participant T as COMPATIBLE_PAIRS

    C->>VC: v1, v2 (Vehicle)
    VC->>VK: v1, v2 (Vehicle)
    VK->>T: is the unordered pair of both manoeuvres a member?
    T-->>VK: True or False
    VK-->>VC: bool (compatible)
    VC-->>C: bool (True when they conflict)
```

## 3. Simulation

Input: five cars adapted from the spec's worked example. `L1`, `R1`, `D1` and `L2` are the spec's cars (same lanes and movements). `U1` goes straight here instead of turning right, so that it shows a crossing conflict with `L1`. Each car is built with `Vehicle(id, lane, movement, arrival_time, crossing_time)`.

| Car | Lane | Movement | Arrival (s) | Crossing (s) | Manoeuvre `(lane, movement)` |
|---|---|---|---|---|---|
| L1 | L | straight | 0.0 | 2.0 | `("L", "straight")` |
| R1 | R | straight | 0.0 | 2.0 | `("R", "straight")` |
| U1 | U | straight | 0.0 | 2.0 | `("U", "straight")` |
| D1 | D | right | 0.0 | 2.0 | `("D", "right")` |
| L2 | L | left | 1.0 | 2.0 | `("L", "left")` |

The compatibility check only looks at the manoeuvres; the arrival and crossing times are not used by it.

For each of the 10 pairs, the script prints whether the unordered pair is in `COMPATIBLE_PAIRS`, the result of `vehicles_compatible`, and the result of `vehicles_conflict` (step 4 of the output). Read the last column for the final output. Four pairs are compatible (`L1-R1`, `R1-D1`, `U1-D1`, `D1-L2`) and the other six conflict. Two cases are worth checking:
- `L1-R1` is compatible: `("L", "straight")` and `("R", "straight")` are in the table.
- `L1-U1` conflicts, so the Stage-1 rule still holds: a straight car from `L` and a straight car from `U` conflict. The pair is not in the table.

`L1-L2` (same incoming lane) is not in the table, because no pair in the table has the same lane, so it conflicts without a special case.

An invalid movement never reaches the helpers: `Vehicle("U2", "U", "uturn", 0.0, 2.0)` raises the `ValueError` shown in step 5 of the output.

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

from aim.compatibility import COMPATIBLE_PAIRS, vehicles_compatible, vehicles_conflict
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
    print(
        f"{v.id}: lane={v.lane} movement={v.movement} arrival={v.arrival_time} crossing={v.crossing_time}"
    )

print()
print("=== 2. Manoeuvres built from each car (v.lane, v.movement) ===")
for v in cars:
    print(f"{v.id}: {(v.lane, v.movement)}")

print()
print("=== 3. Table size ===")
print(f"len(COMPATIBLE_PAIRS) = {len(COMPATIBLE_PAIRS)}")

print()
print("=== 4. Every pair of the five cars ===")
print(
    f"{'pair':<8}{'manoeuvres':<44}{'in table':<10}{'vehicles_compatible':<22}{'vehicles_conflict'}"
)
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
print("=== 5. Invalid movement is rejected when the Vehicle is built ===")
try:
    Vehicle("U2", "U", "uturn", 0.0, 2.0)
except ValueError as exc:
    print(f"ValueError: {exc}")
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

=== 5. Invalid movement is rejected when the Vehicle is built ===
ValueError: movement must be one of ('straight', 'left', 'right'), got 'uturn'
```
