# T09 - Brute force solver

## 1. Description
`src/aim/brute_force.py` tries every valid passing order (a string of lane labels such as `"LLUU"`) exactly once, scores each one with `evaluate`, and returns a `BruteForceResult` with the best code, its fitness and the number of codes tried. Codes are built label by label in alphabetical order, so when two codes have the same fitness (rounded to 9 decimals) the first one found, the alphabetically smallest, is kept. `count_codes` computes how many codes exist (`n! / (n_1! * n_2! * ...)`), and `brute_force` raises `ValueError` before evaluating anything if that number is above `max_codes` (default 1,000,000). The project needs it as the exact answer on small batches, to test the GA and to tell how far its answers are from the optimum.

## 2. Call flow
```mermaid
flowchart TD
    C["caller"] -->|"vehicles, objective, switch_time, max_codes"| BF["brute_force"]
    BF -->|"vehicles"| CC["count_codes"]
    CC -->|"vehicles"| LQ["lane_queues"]
    LQ -->|"{lane: cars in lane order}"| CC
    CC -->|"total (if total > max_codes: ValueError)"| BF
    BF -->|"vehicles"| LQ
    LQ -->|"queues, turned into {lane: number of cars}"| BF
    BF -->|"{lane: number of cars}"| GEN["_codes (recursive generator)"]
    GEN -->|"remaining counts minus one label"| GEN
    GEN -->|"codes, one at a time, alphabetical"| BF
    BF -->|"code, vehicles, objective, switch_time"| EV["evaluate"]
    EV -->|"code, vehicles"| DEC["decode"]
    DEC -->|"cars in passing order"| EV
    EV -->|"order, switch_time"| SCH["schedule"]
    SCH -->|"passages (entry and release times)"| EV
    EV -->|"passages"| OBJ["clearing_time or average_waiting_time"]
    OBJ -->|"value"| EV
    EV -->|"fitness"| BF
    BF -->|"BruteForceResult(best_code, best_fitness, codes_evaluated)"| C
```

## 3. Simulation
**Input:** 4 cars, all going straight with `crossing_time = 2.0`, `switch_time = 1.0`, objective `clearing_time`.

| Car | Lane | Arrival (s) |
|---|---|---|
| L1 | L | 0.0 |
| L2 | L | 1.0 |
| U1 | U | 0.0 |
| U2 | U | 1.0 |

**Preparation:**

| Step | Value |
|---|---|
| `lane_queues` | L: L1, L2 and U: U1, U2 |
| Label counts | `{'L': 2, 'U': 2}` |
| `count_codes` | 4! / (2! * 2!) = 6, below `max_codes` |
| `_codes` | `LLUU`, `LULU`, `LUUL`, `ULLU`, `ULUL`, `UULL` |

**The loop.** Each car cell is `entry-release` in seconds, with cars listed in passing order. The best starts as `""` with fitness infinity.

| Code | Car 1 | Car 2 | Car 3 | Car 4 | Fitness | Replaces best? | Best so far |
|---|---|---|---|---|---|---|---|
| `LLUU` | L1 0-2 | L2 2-4 | U1 5-7 | U2 7-9 | 9.0 | yes | `LLUU` |
| `LULU` | L1 0-2 | U1 3-5 | L2 6-8 | U2 9-11 | 11.0 | no | `LLUU` |
| `LUUL` | L1 0-2 | U1 3-5 | U2 5-7 | L2 8-10 | 10.0 | no | `LLUU` |
| `ULLU` | U1 0-2 | L1 3-5 | L2 5-7 | U2 8-10 | 10.0 | no | `LLUU` |
| `ULUL` | U1 0-2 | L1 3-5 | U2 6-8 | L2 9-11 | 11.0 | no | `LLUU` |
| `UULL` | U1 0-2 | U2 2-4 | L1 5-7 | L2 7-9 | 9.0 | no (tie) | `LLUU` |

**Final output:** `BruteForceResult(best_code='LLUU', best_fitness=9.0, codes_evaluated=6)`.

`UULL` is just as good, but only a strictly lower value replaces the best, so the alphabetically smaller `LLUU` stays. The script also shows the `average_waiting_time` objective (`LLUU` and `UULL` tie again at 3.0), the no-car case and the `max_codes` error.

The script replays the loop of `brute_force` to print the intermediate values (it imports the private `_codes` for this), and also calls the real `brute_force`.

Script (`learning/scratch/issue-11.py`):

```python
from aim.brute_force import _codes, brute_force, count_codes
from aim.encoding import decode
from aim.fitness import evaluate, schedule
from aim.model import Vehicle, lane_queues

# id, lane, movement, arrival_time, crossing_time
cars = [
    Vehicle("L1", "L", "straight", 0.0, 2.0),
    Vehicle("L2", "L", "straight", 1.0, 2.0),
    Vehicle("U1", "U", "straight", 0.0, 2.0),
    Vehicle("U2", "U", "straight", 1.0, 2.0),
]

queues = lane_queues(cars)
print("lane_queues:", {lane: [v.id for v in q] for lane, q in queues.items()})
labels = {lane: len(q) for lane, q in queues.items()}
print("labels:", labels)
print("count_codes:", count_codes(cars))
print("_codes:", list(_codes(labels)))

# Replay the loop of brute_force to show every intermediate value.
best_code, best_fitness = "", float("inf")
for code in _codes(labels):
    order = decode(code, cars)
    passages = schedule(order, 1.0)
    fitness = evaluate(code, cars, "clearing_time", 1.0)
    better = round(fitness, 9) < round(best_fitness, 9)
    if better:
        best_code, best_fitness = code, fitness
    times = " ".join(f"{p.vehicle.id}:{p.entry_time}-{p.release_time}" for p in passages)
    print(f"{code} | {times} | fitness={fitness} | replaced={better} | best={best_code}")

print(brute_force(cars, switch_time=1.0))

print("--- other objective")
for code in _codes(labels):
    print(code, evaluate(code, cars, "average_waiting_time", 1.0))
print(brute_force(cars, "average_waiting_time", 1.0))

print("--- edge cases")
print(brute_force([]))
try:
    brute_force(cars, max_codes=5)
except ValueError as error:
    print("ValueError:", error)
```

Command:

```
python learning/scratch/issue-11.py
```

Output:

```
lane_queues: {'L': ['L1', 'L2'], 'U': ['U1', 'U2']}
labels: {'L': 2, 'U': 2}
count_codes: 6
_codes: ['LLUU', 'LULU', 'LUUL', 'ULLU', 'ULUL', 'UULL']
LLUU | L1:0.0-2.0 L2:2.0-4.0 U1:5.0-7.0 U2:7.0-9.0 | fitness=9.0 | replaced=True | best=LLUU
LULU | L1:0.0-2.0 U1:3.0-5.0 L2:6.0-8.0 U2:9.0-11.0 | fitness=11.0 | replaced=False | best=LLUU
LUUL | L1:0.0-2.0 U1:3.0-5.0 U2:5.0-7.0 L2:8.0-10.0 | fitness=10.0 | replaced=False | best=LLUU
ULLU | U1:0.0-2.0 L1:3.0-5.0 L2:5.0-7.0 U2:8.0-10.0 | fitness=10.0 | replaced=False | best=LLUU
ULUL | U1:0.0-2.0 L1:3.0-5.0 U2:6.0-8.0 L2:9.0-11.0 | fitness=11.0 | replaced=False | best=LLUU
UULL | U1:0.0-2.0 U2:2.0-4.0 L1:5.0-7.0 L2:7.0-9.0 | fitness=9.0 | replaced=False | best=LLUU
BruteForceResult(best_code='LLUU', best_fitness=9.0, codes_evaluated=6)
--- other objective
LLUU 3.0
LULU 4.0
LUUL 3.5
ULLU 3.5
ULUL 4.0
UULL 3.0
BruteForceResult(best_code='LLUU', best_fitness=3.0, codes_evaluated=6)
--- edge cases
BruteForceResult(best_code='', best_fitness=0.0, codes_evaluated=1)
ValueError: 6 codes to try, more than max_codes=5
```
