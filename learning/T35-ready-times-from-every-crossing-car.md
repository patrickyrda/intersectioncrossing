# T35 - Ready times from every crossing car (#70)

## 1. Description

`ready_vehicles` in `src/aim/controller.py` gives each waiting car a **ready time**: the earliest time it can really enter the junction, given the clock and the cars that are crossing or have just crossed. It now takes a list of `Passage` (`passages`) instead of one lane and one time (`last_lane`, `free_at`). Each passage is compared with each waiting car using the rules of `schedule`: same lane, conflict, or compatible (no delay). The passing order is then planned on copies of the cars that carry these ready times. Two-way roads need this, because one "last car" no longer describes the junction.

## 2. Call flow

Main function: `ready_vehicles(vehicles, now, passages, switch_time)`. Output: copies of `vehicles`, in the same order, with `arrival_time` replaced by the ready time. The originals are not modified.

```mermaid
sequenceDiagram
    participant RC as run_controller
    participant RV as ready_vehicles
    participant LQ as lane_queues
    participant VC as vehicles_conflict
    participant SS as solve_snapshot

    Note over RC: step 3: a committed car that left J goes into crossed
    opt step 6: a newly detected car is uncommitted
        Note over RC: passages = crossed cars + committed cars
        RC->>RV: uncommitted, now=t, passages, switch_time
        alt invalid now, release_time or switch_time
            RV-->>RC: ValueError
        else inputs are valid
            RV->>LQ: vehicles
            LQ-->>RV: one queue per lane (ValueError on a duplicate id)
            loop each lane queue
                loop each waiting car of the queue
                    Note over RV: ready = max(arrival_time, now)
                    loop each passage
                        alt same lane
                            Note over RV: ready = max(ready, release_time)
                        else other lane
                            RV->>VC: passage.vehicle, vehicle
                            VC-->>RV: bool
                            alt they conflict
                                Note over RV: ready = max(ready, release_time + switch_time)
                            else compatible
                                Note over RV: no delay
                            end
                        end
                    end
                    opt ready <= ready of the previous car of this lane
                        Note over RV: ready = previous + TIE_STEP
                    end
                end
            end
            RV-->>RC: ready copies
            RC->>SS: uncommitted, cfg, decision_index, ready
            SS-->>RC: code, solver, plan_order, decision_time_s
        end
    end
```

Where `passages` comes from, in `run_controller`:

- **Step 3** fills `crossed`, a list of `(Passage, time it was seen to have left J)`: cars that have left J but can still delay someone. A pair is dropped once `t >= max(release_time + switch_time, left + switch_clearance_s)`. Step 3 now also adds to `committed_order` any car found in J without having been released (a safety case).
- **Step 6** takes the passages of `crossed` and adds one for each committed car. Its entry is the real one if the car has entered, else the planned one (else its arrival time), and its release is `entry + crossing_time`.

### Why it works (for the oral)

- **The last car alone is not enough:** on two-way roads several cars cross at the same time, and the one that releases last may be compatible with a waiting car while an earlier one conflicts with it.
- **A held car gets a ready time, not its arrival time:** its arrival can be in the past, and the junction may still be occupied.
- **The tie rule adds 0.01 s:** it keeps the lane order (`lane_queues` breaks equal times by `id` as text, so `"L10"` comes before `"L9"`), and it never changes an entry time, since a car behind another enters at least `crossing_time` later.

The release rule (step 7) did not change in this ticket: until #71, only one lane is released at a time.

## 3. Simulation

No SUMO is needed. Three cases, all with `now = 20.0` and `switch_time = 1.0`:

- **a.** the mid-run example of `specs/controller.md` (Worked example, Stage 2);
- **b.** an example that is **not in the spec**, with two passages;
- **c.** the cars of example a planned with `schedule`.

### Script

File: `learning/scratch/issue-70.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-70.py
```

```python
"""Walkthrough script for #70: ready times from every crossing car."""

from aim.compatibility import vehicles_conflict
from aim.controller import ready_vehicles
from aim.encoding import decode
from aim.fitness import Passage, schedule
from aim.model import Vehicle

NOW = 20.0
SWITCH = 1.0


def show(title, waiting, passages):
    """Print the rule of every (waiting car, passage) pair and check ready_vehicles."""
    ready = ready_vehicles(waiting, now=NOW, passages=passages, switch_time=SWITCH)
    print(title)
    for p in passages:
        print(f"passage: {p.vehicle.id} {p.vehicle.movement} {p.entry_time} -> {p.release_time}")
    print(f"{'car':<5}{'movement':<10}{'arrival':<9}{'against':<9}", end="")
    print(f"{'rule':<12}{'imposes':<9}ready")
    for car, result in zip(waiting, ready):
        expected = max(car.arrival_time, NOW)
        for p in passages:
            if p.vehicle.lane == car.lane:
                rule, imposed = "same lane", p.release_time
            elif vehicles_conflict(p.vehicle, car):
                rule, imposed = "conflict", p.release_time + SWITCH
            else:
                rule, imposed = "compatible", None
            if imposed is not None:
                expected = max(expected, imposed)
            shown = "-" if imposed is None else str(imposed)
            print(f"{car.id:<5}{car.movement:<10}{car.arrival_time:<9}{p.vehicle.id:<9}", end="")
            print(f"{rule:<12}{shown:<9}{result.arrival_time}")
        assert expected == result.arrival_time
    return ready


print(f"now = {NOW}, switch_time = {SWITCH}")
print()

# a. Mid-run ready times of specs/controller.md, Worked example (Stage 2).
l1 = Vehicle("L1", "L", "straight", 19.0, 2.0)
waiting = [
    Vehicle("U1", "U", "straight", 20.5, 2.0),
    Vehicle("R1", "R", "straight", 20.2, 2.0),
    Vehicle("L2", "L", "left", 21.0, 2.0),
]
passage_l1 = Passage(l1, 19.0, 21.0)
ready = show("=== a. Spec example ===", waiting, [passage_l1])
assert [v.arrival_time for v in ready] == [22.0, 20.2, 21.0]

# b. Not in the spec: the car that releases last is compatible with the waiting car.
u9 = Passage(Vehicle("U9", "U", "right", 18.6, 2.0), 18.6, 20.6)
r9 = Vehicle("R9", "R", "straight", 20.2, 2.0)
assert not vehicles_conflict(passage_l1.vehicle, u9.vehicle)  # both can be in J together
assert not vehicles_conflict(passage_l1.vehicle, r9)
assert vehicles_conflict(u9.vehicle, r9)
print()
both = show("=== b. Both passages (not in the spec) ===", [r9], [u9, passage_l1])
print()
last_only = show("=== b. Only the passage that releases last ===", [r9], [passage_l1])
assert last_only[0].arrival_time < both[0].arrival_time

# c. Plan the ready cars of example a, then compare with the real cars.
code = "URL"
planned = schedule(decode(code, ready), switch_time=SWITCH)
real = schedule([l1] + decode(code, waiting), switch_time=SWITCH)
assert (real[0].entry_time, real[0].release_time) == (19.0, 21.0)
real = real[1:]
print()
print(f'=== c. schedule, order "{code}" ===')
print(f"{'car':<5}{'entry on ready copies':<23}entry after L1, real cars")
for a, b in zip(planned, real):
    print(f"{a.vehicle.id:<5}{a.entry_time:<23}{b.entry_time}")
assert [p.vehicle.id for p in planned] == [p.vehicle.id for p in real]
assert [p.entry_time for p in planned] == [p.entry_time for p in real]

# Error branch.
print()
try:
    bad = Passage(l1, 19.0, float("nan"))
    ready_vehicles(waiting, now=NOW, passages=[bad], switch_time=SWITCH)
except ValueError as exc:
    print(f"ValueError: {str(exc).split(', got')[0]}")
```

### Output

```
now = 20.0, switch_time = 1.0

=== a. Spec example ===
passage: L1 straight 19.0 -> 21.0
car  movement  arrival  against  rule        imposes  ready
U1   straight  20.5     L1       conflict    22.0     22.0
R1   straight  20.2     L1       compatible  -        20.2
L2   left      21.0     L1       same lane   21.0     21.0

=== b. Both passages (not in the spec) ===
passage: U9 right 18.6 -> 20.6
passage: L1 straight 19.0 -> 21.0
car  movement  arrival  against  rule        imposes  ready
R9   straight  20.2     U9       conflict    21.6     21.6
R9   straight  20.2     L1       compatible  -        21.6

=== b. Only the passage that releases last ===
passage: L1 straight 19.0 -> 21.0
car  movement  arrival  against  rule        imposes  ready
R9   straight  20.2     L1       compatible  -        20.2

=== c. schedule, order "URL" ===
car  entry on ready copies  entry after L1, real cars
U1   22.0                   22.0
R1   25.0                   25.0
L2   28.0                   28.0

ValueError: passages must have finite release times
```

### Reading the output

The script rebuilds which rule applies to each (car, passage) pair with the real `vehicles_conflict`, and asserts that the ready time it explains equals the one returned by `ready_vehicles`. The `ready` column is the car's final ready time, so it is the same on every row of that car.

**a.** The three ready times are those of the spec:

| Car | Arrival | Against `L1` (releases at 21.0) | Ready time |
|---|---|---|---|
| U1 straight | 20.5 | conflict: 21.0 + 1.0 | 22.0 |
| R1 straight | 20.2 | compatible | 20.2 |
| L2 left | 21.0 | same lane: 21.0 | 21.0 |

Each lane has only one waiting car here, so the tie rule never applies.

**b.** `L1` releases last (21.0) and is compatible with `R9`. `U9` releases earlier (20.6) and conflicts with `R9`. With both passages, `R9` is ready at 21.6. With only `L1`, it gets 20.2, which is **too early**: `U9` would still need the junction. The old code did keep only the car that released last, but it added `switch_time` for any other lane, even a compatible one (from the removed lines, it would have said 22.0 here: too late). So keeping one car would give a wrong plan, counting on `R9` entering at 20.2 before `U9` is out of its way, not an unsafe crossing. Collisions are prevented by the release rule (step 7), whatever the ready times say: today it releases a car of another lane only when no committed car is left and the junction is empty.

**c.** The order `"URL"` (`U1`, `R1`, `L2`) gives the same entry times on the ready copies as after `L1`'s passage with the real cars: 22.0, 25.0 and 28.0. This is the property the ticket tests. All three arrivals are after `now` here; `schedule` knows nothing about `now`, so for a car whose arrival is already past, the ready copy adds that limit.
