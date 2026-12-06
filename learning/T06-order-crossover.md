# T06 - Order crossover

## 1. Description
`src/aim/crossover.py` mixes two passing-order codes (strings of lane labels) into a child. The child keeps a slice of `parent1` at the same positions and fills the other positions with the remaining labels in the order they appear in `parent2`. The child always has the same label counts as the parents, so it is still a valid passing order and cars of one lane keep their relative order. `order_crossover_slice` is the deterministic core, and `order_crossover` picks the slice at random from the `rng` it receives, so a run can be reproduced from its seed. The GA needs this operator to create new orders from good ones.

## 2. Call flow
```mermaid
flowchart TD
    GA["caller (GA, later ticket)"] -->|"parent1, parent2, rng"| OC["order_crossover"]
    OC -->|"len(parent1) < 2: return parent1"| GA
    OC -->|"rng.sample(range(len+1), 2), sorted -> start, end"| OCS["order_crossover_slice"]
    OCS -->|"counts differ or bad bounds: ValueError"| OC
    OCS -->|"child string"| OC
    OC -->|"child"| GA
```

## 3. Simulation
Input: `parent1 = "LLLUU"`, `parent2 = "UULLL"`, slice `start=1, end=3`.

| Step | Value |
|---|---|
| Kept from parent1 (positions 1 and 2) | `LL` |
| Still to place | 1 `L`, 2 `U` |
| parent2[0] = U | taken (goes to position 0) |
| parent2[1] = U | taken (goes to position 3) |
| parent2[2] = L | taken (goes to position 4) |
| parent2[3] = L | skipped (no L left) |
| parent2[4] = L | skipped (no L left) |
| Child | `ULLUL` (same label counts as the parents) |

Then `order_crossover` with seed 0: the rng draws the slice `[3, 5]`, so it keeps `UU` and fills the first three positions with `LLL`. The result is `LLLUU`, which happens to equal `parent1`. The same seed gives the same child again. A code shorter than 2 is returned unchanged, and parents with different label counts raise `ValueError`.

Script (`learning/scratch/issue-8.py`):

```python
import random
from collections import Counter

from aim.crossover import order_crossover, order_crossover_slice

p1, p2, start, end = "LLLUU", "UULLL", 1, 3
print("parent1:", p1, "parent2:", p2, "slice:", start, end)

kept = p1[start:end]
print("kept from parent1:", kept)
remaining = Counter(p1)
remaining.subtract(Counter(kept))
print("still to place:", {k: v for k, v in sorted(remaining.items()) if v > 0})

# replay the filler step by step
rem = Counter(remaining)
for i, label in enumerate(p2):
    if rem[label] > 0:
        rem[label] -= 1
        print(f"parent2[{i}]={label} -> taken")
    else:
        print(f"parent2[{i}]={label} -> skipped")

child = order_crossover_slice(p1, p2, start, end)
print("slice child:", child, Counter(child) == Counter(p1))

# order_crossover with a seed: replay the draw with an identical rng
seed = 0
drawn = sorted(random.Random(seed).sample(range(len(p1) + 1), 2))
print("seed", seed, "drawn start,end:", drawn)
print("order_crossover:", order_crossover(p1, p2, random.Random(seed)))
print("same seed again:", order_crossover(p1, p2, random.Random(seed)))
print("short code:", repr(order_crossover("L", "L", random.Random(0))))
try:
    order_crossover_slice("LLU", "LUU", 0, 1)
except ValueError as e:
    print("ValueError:", e)
```

Command:

```
python learning/scratch/issue-8.py
```

Output:

```
parent1: LLLUU parent2: UULLL slice: 1 3
kept from parent1: LL
still to place: {'L': 1, 'U': 2}
parent2[0]=U -> taken
parent2[1]=U -> taken
parent2[2]=L -> taken
parent2[3]=L -> skipped
parent2[4]=L -> skipped
slice child: ULLUL True
seed 0 drawn start,end: [3, 5]
order_crossover: LLLUU
same seed again: LLLUU
short code: 'L'
ValueError: parents must have the same label counts
```
