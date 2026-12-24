# T33 - Two-way cars in the instance generator (#68)

## 1. Description

`generate_batch` in `src/aim/generator.py` builds a random batch of cars with Poisson arrivals. With `two_way=False` (the default) it uses the two one-way lanes and every car goes straight, exactly as before. With `two_way=True` it uses the four lanes in `LANES`, and each car gets a random movement drawn with the weights `straight`, `left` and `right`. The one-way path does not call `rng` for the movement, so old seeds still give the same cars. The Stage-2 dataset needs these random but reproducible two-way batches.

## 2. Call flow

Main function: `generate_batch(n_cars, seed, arrival_rate, crossing_time, two_way, straight, left, right)`. Input: the batch size, the seed and the generator parameters. Output: a list of `Vehicle`, sorted by arrival time.

```mermaid
sequenceDiagram
    participant C as caller
    participant G as generate_batch
    participant R as rng
    participant V as Vehicle

    C->>G: n_cars, seed, arrival_rate, crossing_time, two_way, weights
    alt an argument is invalid
        G-->>C: ValueError naming the parameter
    else all arguments are valid
        G->>R: Random(seed)
        loop each car
            G->>R: expovariate(arrival_rate * number of lanes)
            R-->>G: gap, added to t
            G->>R: choice(lanes)
            R-->>G: lane
            alt two_way is True
                G->>R: choices(MOVEMENTS, weights)
                R-->>G: movement
            else one-way
                Note over G: movement is "straight", rng not called
            end
            Note over G: arrival = t rounded to 0.01, bumped by 0.01 if not later than the last car of the lane
            G->>V: id, lane, movement, arrival, crossing_time
            V-->>G: vehicle
        end
        Note over G: sort the cars by arrival_time
        G-->>C: list of Vehicle
    end
```

### Why it works (for the oral)

- **One-way does not call `rng` for the movement:** an extra draw would shift every later draw, so each one-way seed would give other cars and old results could not be compared.
- **The weights need not sum to 1:** `rng.choices` normalizes them, so `straight=60, left=20, right=20` means 60 % straight, 20 % left and 20 % right.
- **Arrival times are bumped by 0.01 s within a lane:** rounding to 0.01 s can give two cars of one lane the same time, and the bump keeps the times strictly increasing within each lane.

## 3. Simulation

Input: 5 cars, `seed=1`, `arrival_rate=0.2` (so `0.2 * 4 = 0.8` cars per second in total with the four lanes), `crossing_time=2.0`.

The examples checked by the script are the two examples of `specs/dataset.md` (section "Instance generator", subsection "Examples"): `generate_batch(5, seed=1)` and `generate_batch(5, seed=1, two_way=True)`. The script asserts that the values match the spec.

The two-way batch above is drawn one car at a time below. `generate_batch` does not return its draws, so the script rebuilds them with its own `random.Random(1)` and asserts that the rebuilt cars equal the real ones.

Final output of the two-way batch: `L1` straight at 0.18, `D1` left at 1.04, `R1` straight at 1.63, `D2` left at 1.67, `L2` right at 3.46.

### Script

File: `learning/scratch/issue-68.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-68.py
```

```python
"""Walkthrough script for #68: two-way cars in generate_batch."""

import random
from collections import Counter

from aim.generator import generate_batch
from aim.model import LANES, MOVEMENTS


def show(cars):
    """Print cars as a table: id, lane, movement, arrival time."""
    print(f"{'id':<5}{'lane':<6}{'movement':<10}arrival")
    for v in cars:
        print(f"{v.id:<5}{v.lane:<6}{v.movement:<10}{v.arrival_time}")


print("=== 1a. One-way: generate_batch(5, seed=1) ===")
one_way = generate_batch(5, seed=1)
show(one_way)
expected_one_way = [
    ("L1", "L", "straight", 0.36),
    ("U1", "U", "straight", 1.10),
    ("U2", "U", "straight", 4.67),
    ("L2", "L", "straight", 7.31),
    ("L3", "L", "straight", 7.56),
]
assert [(v.id, v.lane, v.movement, v.arrival_time) for v in one_way] == expected_one_way

print()
print("=== 1b. Two-way: generate_batch(5, seed=1, two_way=True) ===")
two_way = generate_batch(5, seed=1, two_way=True)
show(two_way)
expected_two_way = [
    ("L1", "L", "straight", 0.18),
    ("D1", "D", "left", 1.04),
    ("R1", "R", "straight", 1.63),
    ("D2", "D", "left", 1.67),
    ("L2", "L", "right", 3.46),
]
assert [(v.id, v.lane, v.movement, v.arrival_time) for v in two_way] == expected_two_way

print()
print("=== 1c. Draw by draw (rebuilt with its own random.Random(1)) ===")
rng = random.Random(1)
rate = 0.2 * len(LANES)
t = 0.0
last_arrival = {}
rank = {}
trace = []
print(f"{'car':<5}{'gap':<9}{'t':<9}{'lane':<6}{'movement':<10}arrival")
for _ in range(5):
    gap = rng.expovariate(rate)
    t += gap
    lane = rng.choice(LANES)
    movement = rng.choices(MOVEMENTS, weights=(1.0, 1.0, 1.0))[0]
    arrival = round(t, 2)
    if lane in last_arrival and arrival <= last_arrival[lane]:
        arrival = round(last_arrival[lane] + 0.01, 2)
    last_arrival[lane] = arrival
    rank[lane] = rank.get(lane, 0) + 1
    car_id = f"{lane}{rank[lane]}"
    trace.append((car_id, lane, movement, arrival))
    print(f"{car_id:<5}{gap:<9.4f}{t:<9.4f}{lane:<6}{movement:<10}{arrival}")

rebuilt = sorted(trace, key=lambda row: row[3])
actual = sorted(((v.id, v.lane, v.movement, v.arrival_time) for v in two_way), key=lambda r: r[3])
assert rebuilt == actual

print()
print("=== 1d. Movement shares, 2000 cars, straight=60, left=20, right=20 ===")
many = generate_batch(2000, seed=7, two_way=True, straight=60, left=20, right=20)
counts = Counter(v.movement for v in many)
print(f"{'movement':<10}{'cars':>6}{'share':>9}")
for movement in MOVEMENTS:
    share = 100 * counts[movement] / len(many)
    print(f"{movement:<10}{counts[movement]:>6}{share:>8.1f}%")

print()
print("=== 1e. Error: all three weights 0 ===")
try:
    generate_batch(5, seed=1, straight=0, left=0, right=0)
except ValueError as error:
    print(f"ValueError: {error}")
    assert "straight" in str(error) and "left" in str(error) and "right" in str(error)
else:
    raise AssertionError("expected ValueError")

print()
print("=== 1f. straight=0, right=0: every car turns left ===")
left_only = generate_batch(5, seed=1, two_way=True, straight=0, right=0)
assert all(v.movement == "left" for v in left_only)
print("all 5 cars: left")
```

Output (`python learning/scratch/issue-68.py`):

```
=== 1a. One-way: generate_batch(5, seed=1) ===
id   lane  movement  arrival
L1   L     straight  0.36
U1   U     straight  1.1
U2   U     straight  4.67
L2   L     straight  7.31
L3   L     straight  7.56

=== 1b. Two-way: generate_batch(5, seed=1, two_way=True) ===
id   lane  movement  arrival
L1   L     straight  0.18
D1   D     left      1.04
R1   R     straight  1.63
D2   D     left      1.67
L2   L     right     3.46

=== 1c. Draw by draw (rebuilt with its own random.Random(1)) ===
car  gap      t        lane  movement  arrival
L1   0.1804   0.1804   L     straight  0.18
D1   0.8551   1.0354   D     left      1.04
R1   0.5968   1.6322   R     straight  1.63
D2   0.0359   1.6682   D     left      1.67
L2   1.7958   3.4640   L     right     3.46

=== 1d. Movement shares, 2000 cars, straight=60, left=20, right=20 ===
movement    cars    share
straight    1196    59.8%
left         411    20.6%
right        393    19.6%

=== 1e. Error: all three weights 0 ===
ValueError: straight, left and right must not all be 0

=== 1f. straight=0, right=0: every car turns left ===
all 5 cars: left
```

Notes on the output:
- Python prints `1.10` as `1.1`: it is the same number.
- The one-way and two-way tables are the examples of `specs/dataset.md`; the script asserts their values.
- The movement shares are for 2000 cars with `seed=7`, so they are close to 60 / 20 / 20 % but not exact.
- The draw table has `t` before rounding; `arrival` is the value after rounding and the 0.01 s bump.
