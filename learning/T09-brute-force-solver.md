# T09: Brute force solver (#11)

## 1. Description

`brute_force` in `src/aim/brute_force.py` tries every valid passing order (lane-label code) exactly once with `evaluate` and returns the best code, its fitness and the number of codes tried. Because only cars of different lanes can be reordered, there are `n! / (n_1! * n_2! * ...)` codes, which `count_codes` computes so that the search refuses to start above `max_codes`. The codes are built label by label with an explicit stack (no recursion) in alphabetical order, so keeping the first of the equally good codes gives the "alphabetically smallest wins" tie rule (fitness compared after rounding to 9 decimals). The project needs this exact answer as the ground truth for small batches, for example to measure how good the GA's answers are.

## 2. Call flow

```mermaid
flowchart TD
    caller(["caller"]) -->|"vehicles, objective, switch_time, max_codes"| bf["brute_force"]
    bf -->|"BruteForceResult(best_code, best_fitness, codes_evaluated)"| caller
    bf -->|"1. vehicles / total number of codes"| cc["count_codes"]
    cc -->|"vehicles / one queue per lane"| lq["lane_queues (model.py)"]
    bf -->|"2. if total > max_codes"| err["raise ValueError"]
    bf -->|"3. vehicles / queues, used for lane_sizes"| lq
    bf -->|"4. lane_sizes / one code at a time"| gen["_codes (generator, explicit stack)"]
    bf -->|"5. code, vehicles, objective, switch_time / fitness"| ev["evaluate (fitness.py)"]
    ev -->|"code, vehicles / cars in passing order"| dec["decode (encoding.py)"]
    dec -->|"vehicles / queues"| lq
    ev -->|"order, switch_time / passages"| sch["schedule"]
    ev -->|"passages / value, depending on objective"| obj["clearing_time or average_waiting_time"]
```

## 3. Simulation

**Input:** 4 cars, all going straight with `crossing_time = 2.0` s, `switch_time = 1.0` s.

| Car | Lane | Arrival (s) |
|---|---|---|
| L1 | L | 0.0 |
| L2 | L | 1.0 |
| U1 | U | 0.0 |
| U2 | U | 1.0 |

**Step 1: count the codes.** `lane_queues` gives `L: [L1, L2]` and `U: [U1, U2]`, so `lane_sizes = {'L': 2, 'U': 2}` and `count_codes` returns **6**. This is not above `max_codes` (1,000,000), so the search starts.

**Step 2: `_codes` builds the codes.** Each stack entry is a prefix plus the labels still left. The last element of the list is the top of the stack. `U` is pushed before `L`, so `L` is popped first.

| Pop | Prefix popped | Labels left (L, U) | Action | Stack afterwards |
|---|---|---|---|---|
| 1 | `""` | 2, 2 | extend | `U, L` |
| 2 | `L` | 1, 2 | extend | `U, LU, LL` |
| 3 | `LL` | 0, 2 | extend | `U, LU, LLU` |
| 4 | `LLU` | 0, 1 | extend | `U, LU, LLUU` |
| 5 | `LLUU` | 0, 0 | **yield** | `U, LU` |
| 6 | `LU` | 1, 1 | extend | `U, LUU, LUL` |
| 7 | `LUL` | 0, 1 | extend | `U, LUU, LULU` |
| 8 | `LULU` | 0, 0 | **yield** | `U, LUU` |
| 9 | `LUU` | 1, 0 | extend | `U, LUUL` |
| 10 | `LUUL` | 0, 0 | **yield** | `U` |
| 11 | `U` | 2, 1 | extend | `UU, UL` |
| 12 | `UL` | 1, 1 | extend | `UU, ULU, ULL` |
| 13 | `ULL` | 0, 1 | extend | `UU, ULU, ULLU` |
| 14 | `ULLU` | 0, 0 | **yield** | `UU, ULU` |
| 15 | `ULU` | 1, 0 | extend | `UU, ULUL` |
| 16 | `ULUL` | 0, 0 | **yield** | `UU` |
| 17 | `UU` | 2, 0 | extend | `UUL` |
| 18 | `UUL` | 1, 0 | extend | `UULL` |
| 19 | `UULL` | 0, 0 | **yield** | empty |

`_codes` is a generator: `brute_force` evaluates each code as soon as it is yielded, so the full list of codes is never stored.

**Step 3: evaluate each code** (objective `clearing_time`). Each cell is `car entry-release` in seconds.

| Code | 1st | 2nd | 3rd | 4th | Fitness | Replaces best? | Best so far |
|---|---|---|---|---|---|---|---|
| `LLUU` | L1 0-2 | L2 2-4 | U1 5-7 | U2 7-9 | 9.0 | yes | `LLUU` |
| `LULU` | L1 0-2 | U1 3-5 | L2 6-8 | U2 9-11 | 11.0 | no | `LLUU` |
| `LUUL` | L1 0-2 | U1 3-5 | U2 5-7 | L2 8-10 | 10.0 | no | `LLUU` |
| `ULLU` | U1 0-2 | L1 3-5 | L2 5-7 | U2 8-10 | 10.0 | no | `LLUU` |
| `ULUL` | U1 0-2 | L1 3-5 | U2 6-8 | L2 9-11 | 11.0 | no | `LLUU` |
| `UULL` | U1 0-2 | U2 2-4 | L1 5-7 | L2 7-9 | 9.0 | **no (tie)** | `LLUU` |

`UULL` also gives 9.0, but only a **strictly** lower value replaces the best, so `LLUU` (alphabetically smaller) stays.

**Final output:**

```
BruteForceResult(best_code='LLUU', best_fitness=9.0, codes_evaluated=6)
```

With `average_waiting_time`, the six fitness values are 3.0, 4.0, 3.5, 3.5, 4.0, 3.0 (same order as the table), and the result is `LLUU` with 3.0.

**Run it yourself.** The script is `learning/scratch/issue-11.py` (ignored by git). The "stack trace" part is a copy of the loop in `_codes`, used only for printing; the `assert` checks that it produces the same codes as the real function.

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

# Copy of the stack loop in _codes, only to print what it does at each pop.
print("--- stack trace")
stack, produced = [("", labels)], []
step = 0
while stack:
    prefix, left = stack.pop()
    step += 1
    if len(prefix) == len(cars):
        produced.append(prefix)
        action = "yield"
    else:
        for label in sorted(left, reverse=True):
            if left[label] > 0:
                stack.append((prefix + label, {**left, label: left[label] - 1}))
        action = "extend"
    print(f"{step} pop={prefix!r} left={left} {action} stack={[p for p, _ in stack]}")
assert produced == list(_codes(labels))
print("--- search")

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
--- stack trace
1 pop='' left={'L': 2, 'U': 2} extend stack=['U', 'L']
2 pop='L' left={'L': 1, 'U': 2} extend stack=['U', 'LU', 'LL']
3 pop='LL' left={'L': 0, 'U': 2} extend stack=['U', 'LU', 'LLU']
4 pop='LLU' left={'L': 0, 'U': 1} extend stack=['U', 'LU', 'LLUU']
5 pop='LLUU' left={'L': 0, 'U': 0} yield stack=['U', 'LU']
6 pop='LU' left={'L': 1, 'U': 1} extend stack=['U', 'LUU', 'LUL']
7 pop='LUL' left={'L': 0, 'U': 1} extend stack=['U', 'LUU', 'LULU']
8 pop='LULU' left={'L': 0, 'U': 0} yield stack=['U', 'LUU']
9 pop='LUU' left={'L': 1, 'U': 0} extend stack=['U', 'LUUL']
10 pop='LUUL' left={'L': 0, 'U': 0} yield stack=['U']
11 pop='U' left={'L': 2, 'U': 1} extend stack=['UU', 'UL']
12 pop='UL' left={'L': 1, 'U': 1} extend stack=['UU', 'ULU', 'ULL']
13 pop='ULL' left={'L': 0, 'U': 1} extend stack=['UU', 'ULU', 'ULLU']
14 pop='ULLU' left={'L': 0, 'U': 0} yield stack=['UU', 'ULU']
15 pop='ULU' left={'L': 1, 'U': 0} extend stack=['UU', 'ULUL']
16 pop='ULUL' left={'L': 0, 'U': 0} yield stack=['UU']
17 pop='UU' left={'L': 2, 'U': 0} extend stack=['UUL']
18 pop='UUL' left={'L': 1, 'U': 0} extend stack=['UULL']
19 pop='UULL' left={'L': 0, 'U': 0} yield stack=[]
--- search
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
ValueError: 6 codes to evaluate, more than max_codes=5
```
