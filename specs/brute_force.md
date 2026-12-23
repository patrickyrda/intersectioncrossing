# Brute force: the exact solver

Tries every valid passing order and returns the best one. It is the ground
truth for small instances: it tests the GA, tells how good the GA's answers are
in the dataset, and can solve small batches exactly. Covers Stage 2 (two-way roads)
and Stage 1 (one-way roads) with the same code.

Code: `src/aim/brute_force.py`. It depends only on the model
([model.md](model.md)) and the fitness ([fitness.md](fitness.md)), not on FCFS or
the GA. Compatible cars are handled by `schedule`, inside `evaluate`.

## How many codes there are
A valid code is one arrangement of the lane labels (see
[encoding.md](encoding.md#solution-encoding)): with `n` cars split into lanes of
`n_1, n_2, ...` cars, there are `n! / (n_1! * n_2! * ...)` codes, not `n!`
(cars of the same lane never swap).

`count_codes(vehicles: list[Vehicle]) -> int` returns that number (`1` for no car
or a single lane), using the lane sizes from
[lane_queues](model.md#lane-order).

| Cars | 2 lanes (stage 1, even split) | 4 lanes (stage 2, even split) |
|---|---|---|
| 8 | 70 | 2,520 |
| 12 | 924 | 369,600 |
| 16 | 12,870 | 63,063,000 |
| 20 | 184,756 | far too many |

At stage 1 brute force is practical up to about 20 cars (20 cars: about 9 s); at
stage 2 it stops being practical around 10 to 12 cars (10 cars: about 1 s; 12 cars:
about 18 s). Measured on one of the team's laptops, for one batch each.

## Brute force
`BruteForceResult` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `best_code` | `str` | the best code |
| `best_fitness` | `float` | its fitness |
| `codes_evaluated` | `int` | how many codes were tried (equals `count_codes`) |

`brute_force(vehicles: list[Vehicle], objective: str = "clearing_time", switch_time: float = SWITCH_TIME, max_codes: int = 1_000_000) -> BruteForceResult`:
- evaluates every valid code exactly once with
  [evaluate](fitness.md#objectives), and returns the best;
- **ties:** among codes with the same fitness (rounded to 9 decimals), the
  alphabetically smallest wins, the same rule as the GA ([ga.md](ga.md#representation));
- **safety limit:** if `count_codes(vehicles) > max_codes`, raise `ValueError`
  naming `max_codes` before evaluating anything (no endless runs);
- no car: `best_code = ""`, `best_fitness = 0.0`, `codes_evaluated = 1`;
- invalid `objective` or `switch_time`: the `ValueError` from `evaluate`;
- does not modify its inputs and uses no randomness.

A simple way to list the codes: build them label by label in alphabetical order
(`"LLU"`, `"LUL"`, `"ULL"` for 2 `L` and 1 `U`), keeping track of how many of
each label are left. Never generate all `n!` orders and remove duplicates: with
14 cars that is 87 billion orders instead of 3,432 codes.

Examples, with `switch_time = 1.0` and every `crossing_time = 2.0`:
- the three cars of [fitness.md](fitness.md#schedule) (`L1` at 0.0, `L2` at 1.0,
  `U1` at 0.5): 3 codes, best `"LLU"` with 7.0;
- `L1` and `U1` both arriving at 0.0: `"LU"` and `"UL"` both give 5.0, so the tie
  rule picks `"LU"`;
- two cars in lane `L` only: 1 code, `"LL"`.

## Properties (useful for tests)
- `best_fitness` is lower than or equal to the fitness of every valid code (check
  against FCFS and random valid codes).
- `codes_evaluated == count_codes(vehicles)`.
- `best_code` is valid for the vehicles, and the result is the same on every run.
- Swapping the order of the input list does not change the result.

## Suggested ticket
None: `src/aim/brute_force.py` already exists and does not change for Stage 2.

## Not in this spec
- Using brute force as the live solver for small snapshots in SUMO: the `"hybrid"`
  method of [controller.md](controller.md#snapshot-solver).
- Smarter exact methods (dynamic programming, branch and bound): only if stage 2
  needs exact answers for bigger batches.
