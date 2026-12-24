# SUMO network: stage-1 one-way and stage-2 two-way crossing

Builds the SUMO files for the single-intersection scenario: plain XML sources,
compiled `.net.xml` network, `.rou.xml` route file and `.sumocfg` configuration
file. Supports both Stage 1 (two one-way roads, straight only, `two_way=False`)
and Stage 2 (two two-way roads, 4 incoming lanes, 12 straight/left/right
manoeuvres with no U-turns, `two_way=True`). Builds on [model.md](model.md),
[compatibility.md](compatibility.md), [dataset.md](dataset.md) and
[kpis.md](kpis.md).

Code is split by concern:
- `src/aim/sumo_network.py`: pure Python (standard library only; no `traci` or
  `sumolib`), generates the XML files and invokes `netconvert`;
- `scripts/build_sumo_network.py`: thin CLI script that builds a ready-to-run
  scenario on disk.

## Geometry and IDs
In SUMO's Cartesian frame (`+x` is east, `+y` is north), the intersection sits
at the origin `(0, 0)` with right-hand traffic, matching the lane labels and
movements of [model.md](model.md#lanes-and-movements).

### Nodes (both stages)
| Node ID | Coordinates `(x, y)` | `type` | Role |
|---|---|---|---|
| `W` | `(-road_length, 0)` | `dead_end` | west arm end |
| `E` | `(+road_length, 0)` | `dead_end` | east arm end |
| `N` | `(0, +road_length)` | `dead_end` | north arm end |
| `S` | `(0, -road_length)` | `dead_end` | south arm end |
| `J` | `(0, 0)` | `config.junction_type` | center intersection |

### Edges
All edges have `numLanes="1"` and `speed=config.max_speed`.

- **Stage 1 (`two_way=False`):** 4 edges (`L_in`, `L_out`, `U_in`, `U_out`),
  each with `spreadType="center"` so each one-way road lies on its axis
  (`y = 0` or `x = 0`).
- **Stage 2 (`two_way=True`):** 8 edges (all rows below), each with
  `spreadType="right"` so opposing edges on the same road arm (e.g. `L_in` and
  `R_out` between `W` and `J`) are offset side-by-side in right-hand traffic
  instead of overlapping on the centerline.

| Edge ID | `from` | `to` | Stage | Role |
|---|---|---|---|---|
| `L_in` | `W` | `J` | 1 & 2 | incoming approach from west (lane `L`) |
| `L_out` | `J` | `E` | 1 & 2 | outgoing road to east (straight exit of `L`) |
| `R_in` | `E` | `J` | 2 | incoming approach from east (lane `R`) |
| `R_out` | `J` | `W` | 2 | outgoing road to west (straight exit of `R`) |
| `U_in` | `N` | `J` | 1 & 2 | incoming approach from north (lane `U`) |
| `U_out` | `J` | `S` | 1 & 2 | outgoing road to south (straight exit of `U`) |
| `D_in` | `S` | `J` | 2 | incoming approach from south (lane `D`) |
| `D_out` | `J` | `N` | 2 | outgoing road to north (straight exit of `D`) |

### Connections and routes
All connections use `fromLane="0"` and `toLane="0"`; no U-turns are defined
(`--no-turnarounds` is passed to `netconvert`).

- **Stage 1 (`two_way=False`):** 2 straight-only connections and 2 routes:
  - `L_in` -> `L_out` (`route_L`)
  - `U_in` -> `U_out` (`route_U`)

- **Stage 2 (`two_way=True`):** 12 explicit connections and 12 routes, one per
  `(lane, movement)` pair in `LANES` x `MOVEMENTS` order:

| Lane | Movement | Exits to | `from` edge | `to` edge | Route ID |
|---|---|---|---|---|---|
| `L` | `straight` | east | `L_in` | `L_out` | `route_L_straight` |
| `L` | `left` | north | `L_in` | `D_out` | `route_L_left` |
| `L` | `right` | south | `L_in` | `U_out` | `route_L_right` |
| `R` | `straight` | west | `R_in` | `R_out` | `route_R_straight` |
| `R` | `left` | south | `R_in` | `U_out` | `route_R_left` |
| `R` | `right` | north | `R_in` | `D_out` | `route_R_right` |
| `U` | `straight` | south | `U_in` | `U_out` | `route_U_straight` |
| `U` | `left` | east | `U_in` | `L_out` | `route_U_left` |
| `U` | `right` | west | `U_in` | `R_out` | `route_U_right` |
| `D` | `straight` | north | `D_in` | `D_out` | `route_D_straight` |
| `D` | `left` | west | `D_in` | `R_out` | `route_D_left` |
| `D` | `right` | east | `D_in` | `L_out` | `route_D_right` |

**Junction radius and SUMO compatibility check:** with `spreadType="right"` and
SUMO's default junction radius (no explicit `radius` attribute on `J`; `netconvert`
defaults to `4.0` m, giving `192.8` m incoming lane length for
`road_length = 200.0` m), SUMO's generated `foes` conflict matrix agrees with
[compatibility.md](compatibility.md) on all **54 different-lane** manoeuvre
pairs, for every junction type in `JUNCTION_TYPES`: all 24 compatible pairs
have about `3.2` m (at least `3.17` m) clearance between internal lane
centerlines and zero SUMO foes, and all 30 different-lane conflicting pairs
(12 merging, 16 crossing, and the 2 opposite left turns at `~1.70` m) are
flagged as foes by SUMO.

The other **12 same-lane** pairs (3 per incoming lane, e.g. `("L", "straight")`
and `("L", "left")`) are excluded from this check: `compatibility.md` treats
them as conflicting (two cars of one lane cannot enter together), but SUMO
never marks two connections leaving the same lane as foes, because cars on one
lane are always one behind the other and are handled by car-following. So the
foes check covers `54` of the `66` pairs, not all `66`.

### Public constants
In `src/aim/sumo_network.py`:
- `JUNCTION_ID: str = "J"`
- `INCOMING_EDGES: dict[str, str] = {"L": "L_in", "R": "R_in", "U": "U_in", "D": "D_in"}`
- `OUTGOING_EDGES: dict[str, str] = {"L": "L_out", "R": "R_out", "U": "U_out", "D": "D_out"}`
- `EXIT_EDGES: dict[tuple[str, str], str]` — maps each of the 12
  `(lane, movement)` pairs to its `to` edge from the table above
- `ROUTE_IDS: dict[str, str] = {"L": "route_L", "U": "route_U"}` (Stage-1 route
  IDs, preserved for backward compatibility)
- `MANOEUVRE_ROUTE_IDS: dict[tuple[str, str], str]` — maps each of the 12
  `(lane, movement)` pairs to `f"route_{lane}_{movement}"`
- `JUNCTION_TYPES: tuple[str, ...] = ("priority", "right_before_left", "traffic_light")`
- `COLLISION_ACTIONS: tuple[str, ...] = ("warn", "remove", "teleport", "none")`
- `ROAD_LENGTH: float = 200.0` (m)
- `MAX_SPEED: float = 13.89` (m/s, 50 km/h)
- `STEP_LENGTH: float = 0.1` (s)
- `TIME_TO_TELEPORT: float = 300.0` (s)

**Why `"unregulated"` is disallowed:** SUMO never checks junction collisions on
nodes of type `unregulated`, even with `--collision.check-junctions` enabled.
Because `collisions` must be measured inside the intersection
([kpis.md](kpis.md#raw-data-sumo-must-log)), `J` uses `"priority"` by default.

## Configuration
All three configs are frozen dataclasses in `src/aim/sumo_network.py`. An
invalid value raises `ValueError` naming the field (in `__post_init__`).

### `NetworkConfig`
| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `road_length` | `float` | `ROAD_LENGTH` (`200.0`) | length of each incoming and outgoing arm (m) | finite and `> 0` |
| `max_speed` | `float` | `MAX_SPEED` (`13.89`) | speed limit of every edge (m/s) | finite and `> 0` |
| `junction_type` | `str` | `"priority"` | SUMO node `type` of `J` | in `JUNCTION_TYPES` |
| `two_way` | `bool` | `False` | `False` = Stage-1 one-way crossing (4 edges, 2 straight connections, `spreadType="center"`); `True` = Stage-2 two-way crossing (8 edges, 12 connections, `spreadType="right"`) | `bool` |

### `VehicleTypeConfig`
| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `id` | `str` | `"car"` | SUMO `<vType id>` | not empty |
| `length` | `float` | `5.0` | vehicle length (m) | finite and `> 0` |
| `min_gap` | `float` | `2.5` | standstill gap to car ahead (m, SUMO `minGap`) | finite and `>= 0` |
| `accel` | `float` | `2.6` | max acceleration (m/s²) | finite and `> 0` |
| `decel` | `float` | `4.5` | max deceleration (m/s²) | finite and `> 0` |
| `max_speed` | `float` | `MAX_SPEED` (`13.89`) | max vehicle speed (m/s, SUMO `maxSpeed`) | finite and `> 0` |
| `sigma` | `float` | `0.0` | Krauss driver imperfection (`0.0` = deterministic autonomous vehicle) | finite and in `[0, 1]` |
| `speed_dev` | `float` | `0.0` | spread of each car's desired speed factor (SUMO `speedDev`); `0.0` = every car drives exactly at the speed limit, which keeps `sumo_env`'s free-flow arrival estimate exact. Always written explicitly, because SUMO's own default is `0.1` (random speeds, about 80-120% of the limit) | finite and `>= 0` |
| `tau` | `float` | `1.0` | desired time headway (s) | finite and `> 0` |
| `v_class` | `str` | `"passenger"` | SUMO `vClass` | not empty |

### `SimConfig`
| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `step_length` | `float` | `STEP_LENGTH` (`0.1`) | simulation step duration (s) | finite and `> 0` |
| `begin_time` | `float` | `0.0` | simulation start time (s) | finite and `>= 0` |
| `end_time` | `float \| None` | `None` | simulation end time (s); `None` omits `<end>` so standalone SUMO stops when all vehicles have left | `None`, or finite and `> begin_time` |
| `check_junction_collisions` | `bool` | `True` | SUMO `collision.check-junctions` | `bool` |
| `collision_action` | `str` | `"warn"` | SUMO `collision.action` (`"warn"` reports collisions without artificially teleporting cars) | in `COLLISION_ACTIONS` |
| `time_to_teleport` | `float` | `TIME_TO_TELEPORT` (`300.0`) | seconds halted before SUMO teleports a car (`-1` disables) | finite, and `> 0` or `== -1` |

## Plain XML files
In `src/aim/sumo_network.py`:

`write_plain_xml(out_dir: str | Path, config: NetworkConfig | None = None, prefix: str = "crossing") -> tuple[Path, Path, Path]`

Creates `out_dir` if needed and writes the three plain XML inputs for
`netconvert`, returning `(nodes_path, edges_path, connections_path)`:
1. `<prefix>.nod.xml`: root `<nodes>` with the five `<node>` elements
   (`W`, `E`, `N`, `S`, `J`).
2. `<prefix>.edg.xml`: root `<edges>` with:
   - if `config.two_way` is `False`: the 4 Stage-1 edges (`L_in`, `L_out`,
     `U_in`, `U_out`) with `spreadType="center"`;
   - if `config.two_way` is `True`: all 8 Stage-2 edges (`L_in`, `L_out`,
     `R_in`, `R_out`, `U_in`, `U_out`, `D_in`, `D_out`) with
     `spreadType="right"`.
3. `<prefix>.con.xml`: root `<connections>` with:
   - if `config.two_way` is `False`: the 2 straight-through `<connection>`
     elements (`L_in -> L_out`, `U_in -> U_out`);
   - if `config.two_way` is `True`: the 12 explicit `<connection>` elements
     from the Stage-2 table above (all `fromLane="0"`, `toLane="0"`).

   When explicit connections are given for a `from` edge, `netconvert`
   suppresses guessed turns from that edge.

Rules:
- `config = None` uses `NetworkConfig()` (Stage 1, `two_way=False`).
- `prefix` must be non-empty and contain no path separators (`/` or `\`),
  otherwise `ValueError` naming `prefix`.
- All XML files are UTF-8 encoded with an XML declaration (`xml.etree.ElementTree`,
  indented with `ET.indent`). Numeric values are written as plain decimals
  (no scientific notation).

## Compiling the network
In `src/aim/sumo_network.py`:

`find_netconvert() -> Path`
- Looks up `netconvert` on `PATH` (`shutil.which("netconvert")`).
- If not found, checks `$SUMO_HOME/bin` (`shutil.which("netconvert", path=str(Path(sumo_home) / "bin"))`).
- Raises `FileNotFoundError` with a clear message if `netconvert` cannot be
  found.

`build_network(out_dir: str | Path, config: NetworkConfig | None = None, prefix: str = "crossing", keep_plain_xml: bool = True) -> Path`
1. Calls `write_plain_xml(out_dir, config, prefix)`.
2. Resolves `netconvert` via `find_netconvert()`.
3. Runs `netconvert` with `subprocess.run` (same command for both stages):
   ```
   netconvert --node-files <nod> --edge-files <edg> --connection-files <con> --no-turnarounds --output-file <net>
   ```
   where `<net>` is `Path(out_dir) / f"{prefix}.net.xml"`.
4. If `netconvert` exits with a non-zero return code, raises `RuntimeError`
   including `stderr`.
5. If `keep_plain_xml` is `False`, removes the three plain XML files.
6. Returns `<net>`.

## Route file
In `src/aim/sumo_network.py`:

`write_routes(vehicles: list[Vehicle], path: str | Path, vtype: VehicleTypeConfig | None = None, two_way: bool = False) -> Path`

Writes a SUMO `.rou.xml` file from a list of `Vehicle` objects (e.g. produced by
`generate_batch` in [dataset.md](dataset.md#instance-generator) or hand-crafted
for calibration/tests):
1. Checks that `two_way` is a `bool` (otherwise `ValueError` naming `two_way`).
2. Checks that all `vehicle.id` values are unique (otherwise `ValueError`
   naming `vehicles`).
3. Checks each vehicle's lane, then its movement (the lane check comes first,
   and `vehicle.movement` is read only after the lane passed):
   - when `two_way` is `False`: every `vehicle.lane` must be in `STAGE1_LANES`
     (otherwise `ValueError` naming `lane`) and `vehicle.movement` must be
     `"straight"` (otherwise `ValueError` naming `movement`);
   - when `two_way` is `True`: every `vehicle.lane` must be in `LANES`
     (otherwise `ValueError` naming `lane`) and every
     `(vehicle.lane, vehicle.movement)` must be in `MANOEUVRE_ROUTE_IDS`
     (otherwise `ValueError` naming `movement`).

   A real `Vehicle` always has a lane in `LANES` and a movement in `MOVEMENTS`
   ([model.md](model.md#vehicle)), so the `two_way=True` errors can only be
   triggered in tests with a stand-in object (e.g.
   `types.SimpleNamespace(id=..., lane=..., movement=..., arrival_time=...)`).
   The existing Stage-1 test passes a stand-in with no `movement` attribute and
   expects the `lane` error: it must keep passing.
4. Copies and sorts the vehicles by `(v.arrival_time, v.id)` — SUMO requires
   `<vehicle>` elements in a route file to be sorted by `depart`. Never
   modifies the input list.
5. Creates the parent directory of `path` if needed.
6. Writes `<routes>` containing:
   - one `<vType>` from `vtype` (or `VehicleTypeConfig()`), with attributes
     `id`, `vClass`, `length`, `minGap`, `accel`, `decel`, `maxSpeed`, `sigma`,
     `speedDev`, `tau`;
   - `<route>` elements:
     - when `two_way` is `False`: the 2 Stage-1 routes (`route_L`, `route_U`)
       in `STAGE1_LANES` order;
     - when `two_way` is `True`: all 12 Stage-2 routes
       (`route_L_straight`, `route_L_left`, ..., `route_D_right`) in
       `LANES` x `MOVEMENTS` order, each with
       `edges=f"{INCOMING_EDGES[lane]} {EXIT_EDGES[(lane, movement)]}"`;
   - one `<vehicle>` per car in sorted order:
     `id`, `type=vtype.id`,
     `route=ROUTE_IDS[v.lane]` (if `not two_way`) or
     `route=MANOEUVRE_ROUTE_IDS[(v.lane, v.movement)]` (if `two_way`),
     `depart=v.arrival_time`, `departLane="0"`, `departSpeed="max"`,
     `departPos="base"`.
7. Returns `Path(path)`.

Rules and semantics:
- An empty `vehicles` list is valid: it writes `<vType>` and all 2 (Stage 1)
  or 12 (Stage 2) `<route>` elements with zero `<vehicle>` elements.
- `depart` is the time the car enters the **upstream start** of its approach
  (`L_in`, `R_in`, `U_in` or `D_in`). Because all approaches have the same
  length and speed limit, reusing `Vehicle.arrival_time` from `generate_batch`
  preserves the Poisson arrival process and shifts every car's free-flow
  junction arrival by the same constant travel time (`sumo_env.md` computes
  the free-flow junction arrival estimate from the compiled lane length).

## SUMO configuration
In `src/aim/sumo_network.py` (same for both stages):

`write_sumocfg(net_file: str | Path, route_file: str | Path, path: str | Path, sim_config: SimConfig | None = None) -> Path`

1. Creates the parent directory of `path` if needed.
2. Computes the relative paths from `Path(path).parent` to `net_file` and
   `route_file` (using `os.path.relpath` with POSIX `/` separators so the file
   works on Windows and Linux).
3. Writes `<configuration>` with:
   - `<input>`: `<net-file value="..."/>` and `<route-files value="..."/>`;
   - `<time>`: `<begin value="..."/>`, `<end value="..."/>` (only when
     `sim_config.end_time is not None`), and `<step-length value="..."/>`;
   - `<processing>`: `<collision.check-junctions value="true|false"/>`,
     `<collision.action value="..."/>`, and `<time-to-teleport value="..."/>`.
4. Returns `Path(path)`.

## Build script
`scripts/build_sumo_network.py` builds a complete, runnable scenario from the
command line using `argparse`:

| Argument | Default | Passed to |
|---|---|---|
| `--two-way` | `False` (`action="store_true"`) | `NetworkConfig.two_way` and `write_routes(..., two_way=...)` |
| `--out-dir` | `sumo/stage1`, or `sumo/stage2` when `--two-way` is passed and `--out-dir` is not given on the command line | `build_network`, output paths for `.rou.xml` and `.sumocfg` |
| `--prefix` | `crossing` | file prefix (`<prefix>.net.xml`, `<prefix>.rou.xml`, `<prefix>.sumocfg`) |
| `--road-length` | `200.0` | `NetworkConfig.road_length` |
| `--max-speed` | `13.89` | `NetworkConfig.max_speed` and `VehicleTypeConfig.max_speed` |
| `--junction-type` | `"priority"` | `NetworkConfig.junction_type` |
| `--n-cars` | `20` | `generate_batch` |
| `--seed` | `0` | `generate_batch` |
| `--arrival-rate` | `0.2` | `generate_batch` |
| `--step-length` | `0.1` | `SimConfig.step_length` |
| `--end-time` | `None` | `SimConfig.end_time` |

Steps:
1. Build the network with
   `build_network(out_dir, NetworkConfig(..., two_way=two_way), prefix=prefix)`.
2. Generate cars with `generate_batch(n_cars=n_cars, seed=seed, arrival_rate=arrival_rate)`.
3. Write `<out_dir>/<prefix>.rou.xml` with
   `write_routes(vehicles, rou_path, vtype, two_way=two_way)`.
4. Write `<out_dir>/<prefix>.sumocfg` with `write_sumocfg(net_path, rou_path, cfg_path, sim_config)`.

To tell whether `--out-dir` was given, the parser uses `default=None` for it
and the script resolves `None` to `sumo/stage1` or `sumo/stage2` after parsing.

**Traffic in a `--two-way` scenario:** `generate_batch` is unchanged and still
produces Stage-1 cars only (lanes in `STAGE1_LANES`, movement `"straight"`;
see [dataset.md](dataset.md#instance-generator) and
[model.md](model.md)). These are valid Stage-2 manoeuvres, so
`write_routes(..., two_way=True)` accepts them, but the scenario has no cars
on `R` or `D` and no turns, even though the network has all 12 routes. This is
expected: random 4-lane batches with turns come with the Stage-2 update of
`dataset.md`. Do not invent random lanes or movements in the script.

## Worked example (Stage 1)
With `NetworkConfig()` (defaults: `road_length = 200.0`, `max_speed = 13.89`,
`junction_type = "priority"`, `two_way = False`), `write_plain_xml("sumo/stage1")`
writes:

`crossing.nod.xml`:
```xml
<?xml version='1.0' encoding='utf-8'?>
<nodes>
  <node id="W" x="-200" y="0" type="dead_end" />
  <node id="E" x="200" y="0" type="dead_end" />
  <node id="N" x="0" y="200" type="dead_end" />
  <node id="S" x="0" y="-200" type="dead_end" />
  <node id="J" x="0" y="0" type="priority" />
</nodes>
```

`crossing.edg.xml`:
```xml
<?xml version='1.0' encoding='utf-8'?>
<edges>
  <edge id="L_in" from="W" to="J" numLanes="1" speed="13.89" spreadType="center" />
  <edge id="L_out" from="J" to="E" numLanes="1" speed="13.89" spreadType="center" />
  <edge id="U_in" from="N" to="J" numLanes="1" speed="13.89" spreadType="center" />
  <edge id="U_out" from="J" to="S" numLanes="1" speed="13.89" spreadType="center" />
</edges>
```

`crossing.con.xml`:
```xml
<?xml version='1.0' encoding='utf-8'?>
<connections>
  <connection from="L_in" to="L_out" fromLane="0" toLane="0" />
  <connection from="U_in" to="U_out" fromLane="0" toLane="0" />
</connections>
```

With `vehicles = generate_batch(5, seed=1)` ([dataset.md](dataset.md#instance-generator):
`L1` at `0.36`, `U1` at `1.1`, `U2` at `4.67`, `L2` at `7.31`, `L3` at `7.56`),
`write_routes(vehicles, "sumo/stage1/crossing.rou.xml")` writes:

```xml
<?xml version='1.0' encoding='utf-8'?>
<routes>
  <vType id="car" vClass="passenger" length="5" minGap="2.5" accel="2.6" decel="4.5" maxSpeed="13.89" sigma="0" speedDev="0" tau="1" />
  <route id="route_L" edges="L_in L_out" />
  <route id="route_U" edges="U_in U_out" />
  <vehicle id="L1" type="car" route="route_L" depart="0.36" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="U1" type="car" route="route_U" depart="1.1" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="U2" type="car" route="route_U" depart="4.67" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="L2" type="car" route="route_L" depart="7.31" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="L3" type="car" route="route_L" depart="7.56" departLane="0" departSpeed="max" departPos="base" />
</routes>
```

And `write_sumocfg("sumo/stage1/crossing.net.xml", "sumo/stage1/crossing.rou.xml", "sumo/stage1/crossing.sumocfg")` writes:

```xml
<?xml version='1.0' encoding='utf-8'?>
<configuration>
  <input>
    <net-file value="crossing.net.xml" />
    <route-files value="crossing.rou.xml" />
  </input>
  <time>
    <begin value="0" />
    <step-length value="0.1" />
  </time>
  <processing>
    <collision.check-junctions value="true" />
    <collision.action value="warn" />
    <time-to-teleport value="300" />
  </processing>
</configuration>
```

## Worked example (Stage 2)
With `NetworkConfig(two_way=True)`, `write_plain_xml("sumo/stage2", config)`
writes the same `crossing.nod.xml` as Stage 1, and:

`crossing.edg.xml`:
```xml
<?xml version='1.0' encoding='utf-8'?>
<edges>
  <edge id="L_in" from="W" to="J" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="L_out" from="J" to="E" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="R_in" from="E" to="J" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="R_out" from="J" to="W" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="U_in" from="N" to="J" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="U_out" from="J" to="S" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="D_in" from="S" to="J" numLanes="1" speed="13.89" spreadType="right" />
  <edge id="D_out" from="J" to="N" numLanes="1" speed="13.89" spreadType="right" />
</edges>
```

`crossing.con.xml`:
```xml
<?xml version='1.0' encoding='utf-8'?>
<connections>
  <connection from="L_in" to="L_out" fromLane="0" toLane="0" />
  <connection from="L_in" to="D_out" fromLane="0" toLane="0" />
  <connection from="L_in" to="U_out" fromLane="0" toLane="0" />
  <connection from="R_in" to="R_out" fromLane="0" toLane="0" />
  <connection from="R_in" to="U_out" fromLane="0" toLane="0" />
  <connection from="R_in" to="D_out" fromLane="0" toLane="0" />
  <connection from="U_in" to="U_out" fromLane="0" toLane="0" />
  <connection from="U_in" to="L_out" fromLane="0" toLane="0" />
  <connection from="U_in" to="R_out" fromLane="0" toLane="0" />
  <connection from="D_in" to="D_out" fromLane="0" toLane="0" />
  <connection from="D_in" to="R_out" fromLane="0" toLane="0" />
  <connection from="D_in" to="L_out" fromLane="0" toLane="0" />
</connections>
```

With `[Vehicle("L1", "L", "left", 0.5, 2.0), Vehicle("R1", "R", "right", 0.0, 2.0)]`,
`write_routes(vehicles, "sumo/stage2/crossing.rou.xml", two_way=True)` emits
`<vType>`, all 12 `<route id="route_<lane>_<movement>" .../>` elements, and:
```xml
  <vehicle id="R1" type="car" route="route_R_right" depart="0" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="L1" type="car" route="route_L_left" depart="0.5" departLane="0" departSpeed="max" departPos="base" />
```

`R1` comes first because `write_routes` sorts by `(arrival_time, id)`.
`write_sumocfg` output has the same form as in Stage 1.

## Properties (useful for tests)
Without SUMO installed (pure XML tests):
- Stage 1 (`two_way=False`): 5 nodes, 4 edges (`spreadType="center"`), 2
  straight-only connections (no turn connection between `L_in` and `U_out` or
  between `U_in` and `L_out`), 2 routes (`route_L`, `route_U`); rejects lanes
  outside `STAGE1_LANES` or movements other than `"straight"`. The Stage-1
  worked example above is reproduced exactly.
- Stage 2 (`two_way=True`): 5 nodes, 8 edges (`spreadType="right"`), 12
  explicit connections (no U-turns: no `L_in -> R_out`, `R_in -> L_out`,
  `U_in -> D_out`, `D_in -> U_out`), 12 routes (`route_<lane>_<movement>`).
- Every generated XML parses cleanly with `xml.etree.ElementTree.parse` and
  uses plain decimal numbers (no scientific notation).
- `write_routes` does not modify its input list; the `<vehicle>` elements in
  the output always have non-decreasing `depart` times even when the input
  list is unsorted.
- `write_routes` always writes `speedDev` on the `<vType>` (`"0"` by default),
  so SUMO never applies its own random default.
- `write_sumocfg` stores relative POSIX paths (no backslashes) and omits
  `<end>` when `end_time is None`.
- Every invalid config value, non-bool `two_way`, invalid `(lane, movement)` or
  duplicate vehicle ID raises `ValueError` naming the offending parameter.

With SUMO installed (`@pytest.mark.sumo`):
- Stage 1 (`two_way=False`): `build_network` produces a `.net.xml` containing
  edges `L_in`, `L_out`, `U_in`, `U_out`, junction `J`, and only 2
  non-internal connections (straight only, zero turns and zero turnarounds);
  running `sumo -c crossing.sumocfg --no-step-log` on the Stage-1 worked
  example exits with code 0 and zero warnings about unsorted routes or invalid
  connections.
- Stage 2 (`two_way=True`):
  - compiles with 8 non-internal edges, junction `J`, and 12 non-internal
    connections (0 turnarounds) for both `junction_type="priority"` and
    `junction_type="traffic_light"`;
  - for both junction types, SUMO's generated `request/@foes` bitmasks on `J`
    match `aim.compatibility.COMPATIBLE_PAIRS` on all 54 **different-lane**
    manoeuvre pairs: two connections are foes exactly when their pair is not in
    the table (0 mismatches). The 12 same-lane pairs are skipped (SUMO never marks
    them as foes; see
    [Junction radius and SUMO compatibility check](#connections-and-routes)).
    To map a request index to its manoeuvre: request `k` belongs to the
    non-internal connection whose `via` is `:J_<k>_0`;
  - running `sumo -c crossing.sumocfg --no-step-log` with vehicles covering all
    12 `(lane, movement)` routes exits with code 0 and zero route/connection
    warnings.

## Storage and dependencies
- No new Python dependency: `src/aim/sumo_network.py` uses only the standard
  library.
- Compiling `.net.xml` and running `@pytest.mark.sumo` tests requires Eclipse
  SUMO installed with `netconvert` and `sumo` on `PATH` (or `SUMO_HOME` set).
- Generated network, route and config files go to `sumo/stage1/` (Stage 1) or
  `sumo/stage2/` (Stage 2) by default, and `sumo/` is in `.gitignore` (rebuilt
  by the script or in temporary folders during tests).

## Suggested tickets
1. Stage-2 SUMO network support: expand `INCOMING_EDGES` / `OUTGOING_EDGES`,
   add `EXIT_EDGES`, `MANOEUVRE_ROUTE_IDS`, `NetworkConfig.two_way`, update
   `write_plain_xml`, `write_routes`, `scripts/build_sumo_network.py`, and add
   Stage-2 XML + `@pytest.mark.sumo` tests (including the `foes` vs
   `compatibility.py` check on the 54 different-lane pairs). Stage-1 behaviour
   and output stay exactly the same, and every existing Stage-1 test keeps
   passing unchanged, except two asserts that this spec changes:
   - `test_public_constants_match_spec`: the `INCOMING_EDGES` /
     `OUTGOING_EDGES` asserts take the 4-lane values above;
   - `test_build_script_defaults_write_scenario`: the parsed defaults now have
     `"out_dir": None` and `"two_way": False` (the rest of that test, including
     the files written into `sumo/stage1`, stays the same).
   Files: `src/aim/sumo_network.py`, `scripts/build_sumo_network.py`,
   `tests/test_sumo_network.py`.
   Depends on: Stage-2 model (`specs/model.md`) and compatibility
   (`specs/compatibility.md`).

## Not in this spec
- Generating random Stage-2 batches (4 lanes + random movements): Stage-2
  update of [dataset.md](dataset.md).
- Reading Stage-2 routes/movements and holding/releasing compatible cars in
  parallel via TraCI: Stage-2 updates of [sumo_env.md](sumo_env.md),
  [controller.md](controller.md), [calibration.md](calibration.md),
  [baseline_lights.md](baseline_lights.md) and [run.md](run.md).
- Two adjacent intersections: Stage 3 (`network.md`).
- TraCI connection, reading vehicle positions, estimating `arrival_time`,
  controlling speeds/stops, and logging raw KPI data: `sumo_env.md`.
- Measuring `crossing_time` and `switch_time` from SUMO runs: `calibration.md`.
- Traffic-light signal plans and timing baseline: `baseline_lights.md`.
- Mixed speeds (`speed_dev > 0`) and using each car's own speed factor in the
  arrival estimate: later phase ([sumo_env.md](sumo_env.md)).
