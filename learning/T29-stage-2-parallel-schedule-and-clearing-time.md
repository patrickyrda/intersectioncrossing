# T29 - Stage-2 parallel schedule and clearing time (#60)

## 1. Description

`schedule` in `src/aim/fitness.py` turns a passing order into one `Passage` (entry time and release time) per car. At Stage 2, compatible cars may cross at the same time, so a car can be delayed by any earlier car, not only the previous one, and some earlier cars do not delay it at all. A car waits for the release of an earlier car of its own lane, and for the release plus `switch_time` of an earlier conflicting car of another lane. `clearing_time` now returns the latest release time of all passages (it used to return the last passage's), because the last car in the order may not be the last to finish. The project needs both to score passing orders correctly on two-way roads.

## 2. Call flow

Main function: `schedule(order, switch_time)`. Input: the cars in passing order and `switch_time`. Output: one `Passage` per car, in the same order.

```mermaid
sequenceDiagram
    participant C as caller
    participant S as schedule
    participant VC as vehicles_conflict
    participant P as Passage

    C->>S: order (list of Vehicle), switch_time
    alt switch_time is not finite or is negative
        S-->>C: ValueError
    else switch_time is valid
        loop each vehicle in order
            Note over S: entry = vehicle.arrival_time
            loop each earlier passage in latest.values(), at most 12
                alt same lane
                    Note over S: entry = max(entry, earlier release)
                else other lane
                    S->>VC: earlier.vehicle, vehicle
                    VC-->>S: bool (True when they conflict)
                    opt they conflict
                        Note over S: entry = max(entry, earlier release + switch_time)
                    end
                end
            end
            S->>P: vehicle, entry, entry + crossing_time
            P-->>S: passage
            Note over S: append passage, set latest[lane, movement] = passage
        end
        S-->>C: list of Passage
    end
```

`clearing_time(passages)` is a separate call made on this result. It returns `max(p.release_time for p in passages)`, or `0.0` for an empty list.

### Why it works (for the oral)

- **Every earlier car matters:** the previous car may be compatible while an older one conflicts. Below, `D1` is compatible with `R1`, just before it, but must wait for `L1`.
- **The latest passage per manoeuvre is enough:** release times never decrease within a lane, so among earlier cars with the same `(lane, movement)`, which all get the same rule, the latest one imposes the latest time.
- **Same lane is checked before conflict:** `vehicles_conflict` also returns `True` for a same-lane pair such as `L1` and `L2`, so checking it first would add a `switch_time` between two cars of one queue.

## 3. Simulation

Input: `L1`, `R1` and `D1` are the cars of Example 3 in `specs/fitness.md`, with `switch_time = 1.0`. **`L2` is added and is not in the spec** (lane `L`, movement `left`, arrival 0.0, crossing 2.0). It is put at the end, giving the order `"LRDL"`, so that all three rules appear: same lane, conflict and compatible.

### Script

File: `learning/scratch/issue-60.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-60.py
```

```python
"""Walkthrough script for #60: schedule on Example 3 of specs/fitness.md plus one added car L2."""

from aim.compatibility import vehicles_conflict
from aim.encoding import decode
from aim.fitness import average_waiting_time, clearing_time, schedule
from aim.model import Vehicle

SWITCH = 1.0
cars = [
    Vehicle("L1", "L", "straight", 0.0, 4.0),
    Vehicle("R1", "R", "straight", 0.0, 2.0),
    Vehicle("D1", "D", "right", 0.0, 2.0),
    Vehicle("L2", "L", "left", 0.0, 2.0),  # added, not in the spec
]

order = decode("LRDL", cars)
passages = schedule(order, SWITCH)

print("=== 1. Input ===")
for v in order:
    print(
        f"{v.id}: lane={v.lane} movement={v.movement} "
        f"arrival={v.arrival_time} crossing={v.crossing_time}"
    )
print(f"order = {[v.id for v in order]}, switch_time = {SWITCH}")

print()
print("=== 2. Checks made for each car ===")
print(f"{'car':<5}{'earlier':<9}{'its release':<13}{'rule':<12}imposes")
latest = {}  # rebuilt here: schedule does not return its own
for passage in passages:
    v = passage.vehicle
    entry = v.arrival_time
    if not latest:
        print(f"{v.id:<5}{'none':<9}{'-':<13}{'-':<12}-")
    for earlier in latest.values():
        if earlier.vehicle.lane == v.lane:
            rule, imposed = "same lane", earlier.release_time
        elif vehicles_conflict(earlier.vehicle, v):
            rule, imposed = "conflict", earlier.release_time + SWITCH
        else:
            rule, imposed = "compatible", None
        if imposed is not None:
            entry = max(entry, imposed)
        shown = "nothing" if imposed is None else str(imposed)
        print(f"{v.id:<5}{earlier.vehicle.id:<9}{earlier.release_time:<13}{rule:<12}{shown}")
    assert entry == passage.entry_time
    latest[v.lane, v.movement] = passage

print()
print("=== 3. Result of schedule ===")
print(f"{'car':<5}{'entry':<7}{'release':<9}waiting")
for p in passages:
    print(f"{p.vehicle.id:<5}{p.entry_time:<7}{p.release_time:<9}{p.waiting_time}")

print()
print("=== 4. Objectives ===")
print(f"clearing_time = {clearing_time(passages)}")
print(f"release of the last car in the order = {passages[-1].release_time}")
print(f"average_waiting_time = {average_waiting_time(passages)}")

print()
print("=== 5. Rule order and error branch ===")
print(f"vehicles_conflict(L1, L2) = {vehicles_conflict(order[0], order[3])}")
try:
    schedule(order, -1.0)
except ValueError as exc:
    print(f"ValueError: {exc}")
```

### Output

```
=== 1. Input ===
L1: lane=L movement=straight arrival=0.0 crossing=4.0
R1: lane=R movement=straight arrival=0.0 crossing=2.0
D1: lane=D movement=right arrival=0.0 crossing=2.0
L2: lane=L movement=left arrival=0.0 crossing=2.0
order = ['L1', 'R1', 'D1', 'L2'], switch_time = 1.0

=== 2. Checks made for each car ===
car  earlier  its release  rule        imposes
L1   none     -            -           -
R1   L1       4.0          compatible  nothing
D1   L1       4.0          conflict    5.0
D1   R1       2.0          compatible  nothing
L2   L1       4.0          same lane   4.0
L2   R1       2.0          conflict    3.0
L2   D1       7.0          compatible  nothing

=== 3. Result of schedule ===
car  entry  release  waiting
L1   0.0    4.0      0.0
R1   0.0    2.0      0.0
D1   5.0    7.0      5.0
L2   4.0    6.0      4.0

=== 4. Objectives ===
clearing_time = 7.0
release of the last car in the order = 6.0
average_waiting_time = 2.25

=== 5. Rule order and error branch ===
vehicles_conflict(L1, L2) = True
ValueError: switch_time must be finite and >= 0, got -1.0
```

### Reading the output

Step 2 lists every earlier passage checked for each car. The script rebuilds the content of `latest` itself (`schedule` does not return it), uses the real `vehicles_conflict` and the real releases, and asserts that the entry it explains equals the one returned by `schedule`. The four cars have four different manoeuvres, so no passage is replaced in `latest` here.

| Car | Arrival | Times imposed by earlier cars | Entry (the largest) | Release |
|---|---|---|---|---|
| L1 | 0.0 | none | 0.0 | 4.0 |
| R1 | 0.0 | none (`L1` is compatible) | 0.0 | 2.0 |
| D1 | 0.0 | 5.0 (conflict with `L1`) | 5.0 | 7.0 |
| L2 | 0.0 | 4.0 (same lane as `L1`), 3.0 (conflict with `R1`) | 4.0 | 6.0 |

The final output is `clearing_time = 7.0` and `average_waiting_time = 2.25`. The last car in the order, `L2`, is **not** the last to finish: it releases at 6.0, while `D1`, before it, releases at 7.0. Returning the last passage's release, as before this ticket, would give 6.0.
