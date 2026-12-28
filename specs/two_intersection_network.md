# Two-intersection network (stage 3)

Builds the SUMO scenario with two adjacent intersections, A (west) and B (east):
the network, the cars and the route file. Two-way roads only.

The idea: **glue two copies of the stage-2 intersection together.** Each half has
the same roads, lanes and movements as today, with a prefix in front of every
name (`A_L_in`, `B_L_in`...). So the model, the fitness, the GA and the
compatibility table do not change.

Builds on [sumo_network.md](sumo_network.md) (stage 2) and
[model.md](model.md). Code: `src/aim/two_intersection_network.py` (standard
library only, no `traci`).

## The map
```
             A_N                  B_N
              |                    |
   A_W ----- A_J ------ M ------ B_J ----- B_E
              |                    |
             A_S                  B_S
```

- `A_J` and `B_J` are the two intersections. Each one keeps its 8 stage-2 edges,
  with its prefix.
- `M` is the middle of the **connecting road**. It is not an intersection: cars
  only drive through it. It replaces `A_E` and `B_W`.
- The connecting road is made of existing edges, joined at `M`:

| Direction | Edges | Movements that lead to it |
|---|---|---|
| A to B (east) | `A_L_out`, then `B_L_in` | at A: `L` straight, `U` left, `D` right |
| B to A (west) | `B_R_out`, then `A_R_in` | at B: `R` straight, `U` right, `D` left |

So a car coming from A arrives at B on lane `L`, and a car coming from B arrives
at A on lane `R`. There are no U-turns, so a car crosses 1 or 2 intersections,
never more.

## Constants
| Name | Value |
|---|---|
| `PREFIXES: tuple[str, ...]` | `("A_", "B_")` |
| `CONNECTIONS: dict[str, str]` | `{"A_L_out": "B_L_in", "B_R_out": "A_R_in"}`: the edge that follows each exit onto the connecting road |
| `ENTRY_EDGES: tuple[str, ...]` | `("A_L_in", "A_U_in", "A_D_in", "B_R_in", "B_U_in", "B_D_in")`: the 6 outer roads where new cars enter |
| `CONNECTING_LENGTH: float` | `400.0`: distance (m) between the centres of `A_J` and `B_J` |
| `MIN_CONNECTING_LENGTH: float` | `100.0` |
| `LIGHT_OFFSET: float` | `2.0`: with traffic lights, how much later (s) B turns green than A |

**Why 400 m:** each half of the connecting road is then 200 m, like every other
road, so each intersection is identical to the stage-2 one and the two-way
calibration stays valid.

**Why a minimum:** a car can only be held once it is past `M`, so it needs room
to brake there. In a test at the default speed, 60 m still worked, but at 50 m
SUMO refused 15 stops and there were 6 collisions. 100 m keeps a margin.

| `connecting_length` | Length of each half (compiled lane) | Cars it can hold, per direction |
|---|---|---|
| 400 m | 192.8 m | 51 |
| 100 m | 42.8 m | 11 |

The last column is `int(sum of the two lane lengths / 7.5)`: a car takes 7.5 m
(5 m plus a 2.5 m gap).

## `build_two_intersection_network`
`build_two_intersection_network(out_dir: str | Path, config: NetworkConfig | None = None, connecting_length: float = CONNECTING_LENGTH, light_offset: float = LIGHT_OFFSET) -> Path`

1. Calls `write_plain_xml(out_dir, config)`: the three files of one intersection.
2. Makes two copies of their content, with the prefix added to every node and
   edge name. B is moved `connecting_length` to the east.
3. Replaces `A_E` and `B_W` by the single node `M`, at `(connecting_length / 2, 0)`,
   always of type `"priority"`.
4. Adds the two `<connection>` elements of `CONNECTIONS` (`fromLane="0"`,
   `toLane="0"`).
5. Overwrites the three files (`crossing.nod.xml`, `crossing.edg.xml`,
   `crossing.con.xml`), compiles them and returns the path of `crossing.net.xml`.
6. Only with `config.junction_type == "traffic_light"`: before returning, writes
   `offset="<light_offset>"` on the `<tlLogic id="B_J">` of `crossing.net.xml`
   ([baseline_lights.md](baseline_lights.md#a-small-delay-between-the-two-lights)).

Rules:
- `config = None` uses `NetworkConfig(two_way=True)`. `config.two_way = False`
  raises `ValueError` naming `two_way`.
- `connecting_length` must be finite and `>= MIN_CONNECTING_LENGTH`, otherwise
  `ValueError` naming `connecting_length`.
- `light_offset` must be finite and `>= 0`, otherwise `ValueError` naming `light_offset`.
- `config.junction_type` applies to both intersections, so `"traffic_light"`
  gives a light at A and one at B.
- `config.road_length` is the length of the 6 outer roads only.

**Compiling:** `build_network` already contains the `netconvert` call. Move that
part (its steps 2 to 4) into a function of `src/aim/sumo_network.py`, used by both:
`compile_network(nodes_path: Path, edges_path: Path, connections_path: Path, net_path: Path) -> Path`.
`build_network` behaves exactly as before.

## Cars: `Trip` and `generate_trips`
A car may cross two intersections, so one `Vehicle` (one lane, one movement) is
not enough to describe its whole route. `Vehicle` does not change: it still
describes a car at **one** intersection. The whole route is a `Trip`, a frozen
dataclass used only to write the route file:

| Field | Type | Meaning |
|---|---|---|
| `id` | `str` | where the car enters and its rank there, e.g. `"A_L1"`, `"B_U3"`; the same name at both intersections |
| `depart_time` | `float` | when it enters the network (s) |
| `edges` | `tuple[str, ...]` | all its edges in order: 2 if it crosses one intersection, 4 if it crosses both |

`generate_trips(n_cars: int, seed: int, arrival_rate: float = 0.2) -> list[Trip]`

With `rng = random.Random(seed)`, for each car, in this order:
1. Add `rng.expovariate(arrival_rate * 6)` to the clock.
2. Entry road: `rng.choice(ENTRY_EDGES)`.
3. Movement: `rng.choice(MOVEMENTS)`, which gives the exit edge (`EXIT_EDGES`,
   with the prefix).
4. If the exit edge is in `CONNECTIONS`, the car goes on to the next
   intersection: draw a second movement the same way.

Departure times are rounded to 0.01 s, and moved by 0.01 s if needed so that they
strictly increase on each entry road, like `generate_batch`
([dataset.md](dataset.md#instance-generator)).

Rules:
- `arrival_rate` is per entry road, in cars/s (finite and `> 0`).
- `n_cars` (`>= 0`) counts the cars that enter the network. A car that crosses
  both intersections counts once.
- An invalid value raises `ValueError` naming the parameter.
- The three movements are equally likely, so on average one car in three crosses
  both intersections.
- The result is sorted by `(depart_time, id)`.

## Route file: `write_trips`
`write_trips(trips: list[Trip], path: str | Path, vtype: VehicleTypeConfig | None = None) -> Path`

Writes the `.rou.xml` file: the same `<vType>` as `write_routes`, then one
`<vehicle>` per trip, sorted by `(depart_time, id)`, with its own `<route>` inside:

```xml
<vehicle id="B_R1" type="car" depart="1.55" departLane="0" departSpeed="max" departPos="base">
  <route edges="B_R_in B_R_out A_R_in A_U_out" />
</vehicle>
```

An empty list is valid. The input list is not modified. The `.sumocfg` file is
written with `write_sumocfg`, unchanged.

## Worked example
`generate_trips(6, seed=0)`:

| `id` | `depart_time` | `edges` |
|---|---|---|
| `B_R1` | 1.55 | `B_R_in`, `B_R_out`, `A_R_in`, `A_U_out` |
| `B_R2` | 4.36 | `B_R_in`, `B_U_out` |
| `A_D1` | 6.44 | `A_D_in`, `A_R_out` |
| `A_U1` | 6.81 | `A_U_in`, `A_R_out` |
| `A_U2` | 6.94 | `A_U_in`, `A_U_out` |
| `A_D2` | 7.74 | `A_D_in`, `A_L_out`, `B_L_in`, `B_U_out` |

`B_R1` goes straight at B, then turns left at A. `A_D2` turns right at A, arrives
at B on lane `L` and turns right again. The other four cross only one
intersection.

## Properties (useful for tests)
Without SUMO:
- `generate_trips(6, seed=0)` gives the table above. The same seed always gives
  the same trips.
- Every trip starts on an edge of `ENTRY_EDGES` and has 2 or 4 edges; with 4,
  `edges[2] == CONNECTIONS[edges[1]]`.
- `write_trips` writes one `<vehicle>` per trip, in departure order, with the
  right edges.

With SUMO (`@pytest.mark.sumo`):
- For 400 m and 100 m, the compiled network has 16 edges and 26 connections
  (12 per intersection, plus 2 at `M`), without counting the internal ones.
- SUMO runs the 60 cars of `generate_trips(60, seed=0)` until they have all left,
  without any warning.

## Suggested ticket
1. Two-intersection scenario: this whole spec, except `light_offset`, which comes with the
   lights ([baseline_lights.md](baseline_lights.md#suggested-tickets)).
   Files: `src/aim/two_intersection_network.py`, `src/aim/sumo_network.py`
   (only `compile_network`), `tests/test_two_intersection_network.py`.
   Depends on: nothing.

## Not in this spec
- Reading only one half of the network, the arrival time at the second
  intersection, counting the cars on the connecting road: `sumo_env.md`.
- One controller per intersection, and holding cars when the connecting road is
  full: `controller.md`.
- Launching a run: `run.md`. KPIs of the two intersections together:
  [kpis.md](kpis.md#two-intersections-stage-3).
- One-way roads, other turn shares, more than two intersections.
