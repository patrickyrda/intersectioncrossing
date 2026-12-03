# Model: intersection, lanes and vehicles

## Stage 1 intersection
- Two one-way roads cross at one intersection, with no traffic lights and no
  pedestrians.
- Every vehicle is autonomous and goes straight: no turns at this stage.
- The conflict zone is the square where the two roads overlap. Two vehicles from
  different lanes can never be inside it at the same time.

## Lanes
| Label | Comes from | Heads to |
|---|---|---|
| `L` | the left (west) | the right (east) |
| `U` | above (north) | below (south) |

- Allowed labels at stage 1: `L` and `U`, defined as `LANES = ("L", "U")` in
  `src/aim/model.py`. Stage 2 (two-way roads) will add `R` and `D`.
- Each lane is one queue of cars. There is no overtaking inside a lane.

## Vehicle
`Vehicle` is a frozen dataclass in `src/aim/model.py`:

| Field | Type | Meaning | Rule |
|---|---|---|---|
| `id` | `str` | unique name, e.g. `"L1"` | not empty |
| `lane` | `str` | lane label | one of `LANES` |
| `movement` | `str` | where the vehicle goes | `"straight"` only, at stage 1 |
| `arrival_time` | `float` | seconds: earliest time it could enter the conflict zone if no other vehicle were in its way (free flow) | finite and `>= 0` (`nan` and `inf` are invalid) |
| `crossing_time` | `float` | seconds: minimum time between this car entering the conflict zone and the next car of its lane entering (see [fitness.md](fitness.md#the-two-times)) | finite and `> 0` (`nan` and `inf` are invalid) |

- An invalid value raises `ValueError` when the vehicle is created
  (in `__post_init__`), with a message that names the field.
- Times are in seconds.
- `arrival_time` does not include waiting in a queue. The actual entry time
  (`max(arrival_time, moment it may enter)`) and the waiting time
  (`entry time - arrival_time`) come from the passing order: they are computed
  by the fitness ([fitness.md](fitness.md)), never stored in the vehicle.
- Vehicles are immutable: optimizers never modify them.

Example:
```python
Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0)
```

## Lane order
`lane_queues(vehicles: list[Vehicle]) -> dict[str, list[Vehicle]]` in
`src/aim/model.py`:
- one key per lane label that has at least one vehicle;
- each list sorted by `arrival_time`, ties broken by `id` (string order);
- duplicate `id`s in the input raise `ValueError`;
- the input list is not modified.

Example: `U1 (t=1.0)`, `L2 (t=3.0)`, `L1 (t=0.5)` give
`{"L": [L1, L2], "U": [U1]}`.

This is the order in which the cars of one lane must cross (no overtaking).

Within a lane, arrival times must follow the physical order of the cars: a car
never has an earlier `arrival_time` than the car ahead of it. Whatever creates
vehicles (the batch generator, the SUMO interface) must guarantee it, for
example by raising a car's `arrival_time` to at least that of the car ahead.

Illustration: 10 cars queue in lane `L`, each with `crossing_time = 2` s. The
10th car may have `arrival_time = 9.0`, but the 9 cars ahead enter at least 2 s
apart, so it enters at t = 18 s or later. Its waiting
time comes from the passing order, not from its `arrival_time`.
