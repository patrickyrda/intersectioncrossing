---
name: ga-testing
description: How to test passing-order code in this project (encoding, decoding, fitness, FCFS, GA operators, GA, brute force) - random car batches with fixed seeds, the invariants to check, brute-force comparison for 8 cars or fewer, and hand-computed fitness examples. Use when writing or reviewing tests for code in src/aim/ that does not use SUMO.
---

# Testing passing-order code

The specs define names and formulas. This skill only says how to test. If
something here disagrees with `specs/`, the spec wins.

## 1. Random car batches with fixed seeds
- Always build randomness from `random.Random(seed)`, never the global `random`.
- Run property checks over many seeds with `pytest.mark.parametrize`, e.g.
  `@pytest.mark.parametrize("seed", range(50))`.
- Generate small, realistic batches: 1 to 8 cars, 1 to 4 lanes, arrival times
  increasing within each lane, crossing times of a few seconds, and only the
  movements the spec allows at the current stage.
- If `tests/conftest.py` already provides a generator, use it. Otherwise create
  one there only if the ticket allows that file.

## 2. Invariants to check (on every seed)
- **Decode is complete:** the decoded order contains every car exactly once.
- **No overtaking:** within each lane, cars appear in arrival order.
- **Label counts kept:** `Counter(child) == Counter(parent)` after every crossover
  and mutation.
- **FCFS:** labels in arrival order, with ties broken as the spec says.
- **Determinism:** same input and same seed give the same result.
- **GA never worse than FCFS:** FCFS is in the initial population and the best
  individual is kept.
- **Fitness lower bound:** the clearing time is at least every car's
  arrival time plus its crossing time.

## 3. Brute force for 8 cars or fewer
Use `aim`'s brute-force optimizer if it exists; it enumerates every distinct
label sequence. The core idea:
```python
def label_orders(labels: str):
    """Every distinct ordering of a multiset of labels."""
    if not labels:
        yield ""
        return
    for x in sorted(set(labels)):
        rest = labels.replace(x, "", 1)
        for tail in label_orders(rest):
            yield x + tail
```
- The brute-force optimum must be at most FCFS on every case.
- With 6 cars or fewer and default parameters, the GA must reach the
  brute-force optimum on every fixed seed tested.
- With 7 or 8 cars, require the optimum on most seeds (e.g. 18 of 20) and report
  the gap otherwise. Never write a test that depends on luck without a fixed seed.

## 4. Hand-computed fitness examples
Tiny cases (1 to 4 cars) where the expected value is computed by hand, with the
arithmetic in a comment, using the spec's formula. Example format:
```python
def test_clearing_time_two_conflicting_cars():
    # Both arrive at t=0, crossing 2 s, switching 3 s between conflicting lanes.
    # Order L, R: L crosses 0-2, switch 2-5, R crosses 5-7 -> clearing time 7.
    ...
```
Include at least: one car alone, two cars in the same lane, two conflicting
cars, and two orders of the same cars with different results.

## 5. Style
- One behaviour per test; name it `test_<what>_<condition>`.
- Fast: each test under a second, the whole non-SUMO suite under 30 seconds.
- No SUMO here: SUMO tests are marked `@pytest.mark.sumo`.
