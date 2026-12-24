# T38 - Two-way calibration (#74)

## 1. Description

`compute_calibration` in `src/aim/calibration.py` measures `crossing_time` and `switch_time` from the vehicle logs of SUMO runs. A gap between two entries only tells something about these times if the first car is one that really holds the second back. So each car that waited is now paired with its **front car**, the last car that entered before it and conflicts with it, instead of the previous entry. `scripts/calibrate.py` also gets `--two-way`, which runs two-way scenarios and by default writes `results/calibration_two_way.json`.

The loop (exact copy of the file):

```python
    for run in logs:
        entered = sorted(
            ((row.entry_time, row.id, row) for row in run if row.entry_time is not None),
            key=lambda item: (item[0], item[1]),
        )
        for i, (curr_entry, _, curr_row) in enumerate(entered):
            conflicting = [item for item in entered[:i] if vehicles_conflict(item[2], curr_row)]
            if conflicting and curr_entry - curr_row.arrival_time > min_waiting_time:
                prev_entry, _, prev_row = conflicting[-1]  # the front car
                gap = float(curr_entry - prev_entry)
                if prev_row.lane == curr_row.lane:
                    same_lane_gaps.append(gap)
                else:
                    switch_gaps.append(gap)
```

`entered` holds the cars of one run that have an `entry_time`, sorted by `(entry_time, id)`. `conflicting` keeps those that entered before `curr_row` and conflict with it, still in entry order. So `conflicting[-1]` is the front car; cars compatible with `curr_row` are skipped, because they did not hold it back.

## 2. Call flow

`compute_calibration` for one car `b` of a run (`b` is `curr_row`, `a` is `prev_row` in the code):

```mermaid
flowchart TD
    A["next car b of entered"] --> B{"conflicting empty?<br/>no earlier car a with vehicles_conflict(a, b)"}
    B -- yes --> N["no sample"]
    B -- no --> C{"b waited more than<br/>min_waiting_time?"}
    C -- no --> N
    C -- yes --> D["a = conflicting[-1], the front car<br/>gap = b entry_time - a entry_time"]
    D --> E{"a.lane == b.lane?"}
    E -- yes --> S["same_lane_gaps.append(gap)"]
    E -- no --> W["switch_gaps.append(gap)"]
    S --> X["after all cars of all runs"]
    W --> X
    N --> X
    X --> Y{"fewer than min_samples<br/>gaps of either kind?"}
    Y -- yes --> Z["ValueError"]
    Y -- no --> M["crossing_time = median(same_lane_gaps)<br/>switch_time = max(0.0, median(switch_gaps) - crossing_time)"]
```

## 3. Simulation

No SUMO is needed: the script calls the real `compute_calibration` and `vehicles_conflict` on rows built with the real `VehicleLogRow`.

**Input:**

- **a.** the two-way worked example of `specs/calibration.md`, with `min_samples=1`;
- **b.** the same cars with the old rule (previous entry), rewritten in the script as `old_rule`;
- **c.** the notebook's data, `analysis/cars.csv` (only read), one run per (`rate`, `seed`), with the default `min_samples`.

### Script

File: `learning/scratch/issue-74.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-74.py
```

```python
"""Walkthrough script for #74: two-way calibration (no SUMO)."""

import csv
import statistics
from itertools import pairwise
from pathlib import Path

from aim.calibration import MIN_WAITING_TIME, compute_calibration
from aim.compatibility import vehicles_conflict
from aim.controller import VehicleLogRow


def log_row(run_id, car, lane, movement, arrival, entry, exit_time=None):
    """Build a real ``VehicleLogRow`` (the calibration reads no planned time)."""
    return VehicleLogRow(run_id, car, lane, movement, arrival, 2.0, None, entry, exit_time)


def by_entry(run):
    """Sort a run by ``(entry_time, id)``, as ``compute_calibration`` does."""
    return sorted(run, key=lambda r: (r.entry_time, r.id))


def old_rule(runs):
    """The OLD rule: pair each car with the previous entry, not with its front car."""
    same, switch = [], []
    for run in runs:
        for a, b in pairwise(by_entry(run)):
            if b.entry_time - b.arrival_time > MIN_WAITING_TIME:
                (same if a.lane == b.lane else switch).append(b.entry_time - a.entry_time)
    crossing = statistics.median(same)
    return crossing, max(0.0, statistics.median(switch) - crossing), len(same), len(switch)


def show(label, crossing, switch, n_same, n_switch):
    """Print the two values with their sample counts."""
    print(
        f"{label:<22}crossing_time = {crossing:.1f} (n={n_same})   "
        f"switch_time = {switch:.1f} (n={n_switch})"
    )


def show_new(label, values):
    """Print the result of the real ``compute_calibration``."""
    show(
        label,
        values["crossing_time"],
        values["switch_time"],
        values["n_crossing_samples"],
        values["n_switch_samples"],
    )


# The two-way worked example of specs/calibration.md
EXAMPLE = [
    log_row("example", "L1", "L", "straight", 10.0, 10.0),
    log_row("example", "R1", "R", "right", 11.0, 11.0),
    log_row("example", "U1", "U", "straight", 10.5, 14.0),
    log_row("example", "U2", "U", "left", 12.0, 16.2),
]

print("=== a. Worked example, pairing with the front car ===")
print(
    f"{'car':<5}{'movement':<10}{'arrival':<9}{'entry':<7}{'previous':<10}"
    f"{'front':<7}{'kind':<11}{'gap':<5}counted"
)
entered = by_entry(EXAMPLE)
for i, b in enumerate(entered):
    conflicting = [a for a in entered[:i] if vehicles_conflict(a, b)]
    previous = entered[i - 1].id if i else "none"
    front, kind, gap, counted = "none", "-", "-", "no (no front car)"
    if conflicting:
        a = conflicting[-1]
        front = a.id
        kind = "same_lane" if a.lane == b.lane else "switch"
        gap = f"{b.entry_time - a.entry_time:.1f}"
        waited = b.entry_time - b.arrival_time > MIN_WAITING_TIME
        counted = "yes" if waited else "no (free)"
    print(
        f"{b.id:<5}{b.movement:<10}{b.arrival_time:<9.1f}{b.entry_time:<7.1f}{previous:<10}"
        f"{front:<7}{kind:<11}{gap:<5}{counted}"
    )

new = compute_calibration([EXAMPLE], min_samples=1)
print()
show_new("compute_calibration", new)
assert abs(new["crossing_time"] - 2.2) < 1e-9
assert abs(new["switch_time"] - 1.8) < 1e-9

print()
print("=== b. Same cars, OLD rule (previous entry) ===")
old = old_rule([EXAMPLE])
show("old rule", *old)
assert abs(old[1] - 0.8) < 1e-9

print()
print("=== c. Notebook data, analysis/cars.csv ===")
runs = {}
with Path("analysis/cars.csv").open(newline="") as file:
    for r in csv.DictReader(file):
        key = (r["rate"], r["seed"])
        runs.setdefault(key, []).append(
            log_row(
                f"r{key[0]}-s{key[1]}",
                r["id"],
                r["lane"],
                r["movement"],
                float(r["arrival_time"]),
                float(r["entry_time"]),
                float(r["exit_time"]),
            )
        )
logs = list(runs.values())
print(f"runs: {len(logs)}, cars: {sum(len(run) for run in logs)}")
show_new("compute_calibration", compute_calibration(logs))
show("old rule", *old_rule(logs))
```

### Output

```
=== a. Worked example, pairing with the front car ===
car  movement  arrival  entry  previous  front  kind       gap  counted
L1   straight  10.0     10.0   none      none   -          -    no (no front car)
R1   right     11.0     11.0   L1        none   -          -    no (no front car)
U1   straight  10.5     14.0   R1        L1     switch     4.0  yes
U2   left      12.0     16.2   U1        U1     same_lane  2.2  yes

compute_calibration   crossing_time = 2.2 (n=1)   switch_time = 1.8 (n=1)

=== b. Same cars, OLD rule (previous entry) ===
old rule              crossing_time = 2.2 (n=1)   switch_time = 0.8 (n=1)

=== c. Notebook data, analysis/cars.csv ===
runs: 30, cars: 4500
compute_calibration   crossing_time = 2.2 (n=1263)   switch_time = 1.8 (n=2055)
old rule              crossing_time = 2.2 (n=970)   switch_time = 0.7 (n=2348)
```

### Reading the output

- **`R1`** has no front car: the only car before it, `L1`, is compatible with it. It also entered at its `arrival_time`, so it did not wait.
- **`U1`** entered right after `R1`, but its front car is `L1`: the switch gap is 4.0, and `switch_time` is 4.0 - 2.2 = 1.8.
- **Old rule:** `U1` is paired with `R1`, so the gap is 3.0 and `switch_time` falls to 0.8.
- **Notebook data:** `switch_time` is 1.8 with the front car and 0.7 with the previous entry, the two figures the spec quotes. `crossing_time` is 2.2 with both.

### Why it works (for the oral)

- **The previous entry can be the wrong car on two-way roads:** it may be compatible with the follower, so it held nobody back and the gap to it is not a switch time.
- **Only cars that waited count:** the gap of a free car measures when it arrived, not how long it had to be held.
- **Nothing changes on one-way roads:** every car conflicts with every other, so the front car is always the previous entry.

### Still to run

You still have to run `python scripts/calibrate.py` and `python scripts/calibrate.py --two-way`, which write `results/calibration.json` and `results/calibration_two_way.json`. They were not run for this walkthrough, and the values in c come from the notebook's data, not from these two runs.
