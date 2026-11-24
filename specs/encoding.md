# Encoding: lane labels, decode, encode, FCFS

## Solution encoding
A solution (a passing order) is a string of lane labels, one per vehicle,
e.g. `"LUL"`.
- The k-th occurrence of label X means the k-th car of lane X, in
  [lane order](model.md#lane-order).
- So every valid code respects the no-overtaking rule automatically.
- A code is valid for a set of vehicles if and only if it only contains labels
  of lanes that have vehicles, and each label X appears exactly as many times as
  lane X has vehicles. The empty code is valid only when there are no vehicles.

## Decode
`decode(code: str, vehicles: list[Vehicle]) -> list[Vehicle]` in
`src/aim/encoding.py`:
- returns the vehicles in passing order;
- raises `ValueError` if the code is not valid for these vehicles (unknown
  label, or too many or too few of a label);
- does not modify its inputs.

Example, with `L1 (t=0)`, `L2 (t=1)`, `U1 (t=0.5)`:
- `decode("LUL", vehicles)` returns `[L1, U1, L2]`  
- `decode("UL", vehicles)` raises `ValueError` (one `L` is missing)
- `decode("LUR", vehicles)` raises `ValueError` (no vehicle in lane `R`)

## Encode
`encode(order: list[Vehicle]) -> str` in `src/aim/encoding.py`, the inverse of
`decode`:
- returns the lane labels of the vehicles, in the given order;
- raises `ValueError` if two cars of the same lane appear in the wrong lane
  order (overtaking);
- for any valid code: `encode(decode(code, vehicles)) == code`.

Example: `encode([L1, U1, L2])` returns `"LUL"`.

## FCFS
`fcfs(vehicles: list[Vehicle]) -> str` in `src/aim/fcfs.py`, the
first-come-first-served code:
- sort all vehicles by `arrival_time`; ties are broken by lane label
  (alphabetical), then by `id`;
- return their lane labels in that order;
- the result is always a valid code; an empty input gives `""`.

Examples:
- `L1 (t=0)`, `L2 (t=1)`, `U1 (t=0.5)` give `"LUL"`
- `L1 (t=0)`, `U1 (t=0)` give `"LU"` (tie: `L` before `U`)

FCFS is the baseline, and it is always part of the GA's initial population.
