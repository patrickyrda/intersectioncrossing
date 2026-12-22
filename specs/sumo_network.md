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
`road_length = 200.0` m), SUMO's generated `foes` conflict matrix agrees
**66/66** with [compatibility.md](compatibility.md): all 24 compatible pairs
have >= `3.2` m clearance between internal lane centerlines and zero SUMO foes,
and all 30 different-lane conflicting pairs (including opposite left turns at
`~1.70` m) are flagged as foes by SUMO.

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
| `speed_dev` | `float` | `0.0` | spread of each car's desired speed factor (SUMO `speedDev`); always written explicitly | finite and `>= 0` |
| `tau` | `float` | `1.0` | desired time headway (s) | finite and `> 0` |
| `v_class` | `str` | `"passenger"` | SUMO `vClass` | not empty |

### `SimConfig`
| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `step_length` | `float` | `STEP_LENGTH` (`0.1`) | simulation step duration (s) | finite and `> 0` |
| `begin_time` | `float` | `0.0` | simulation start time (s) | finite and `>= 0` |
| `end_time` | `float \| None` | `None` | simulation end time (s); `None` omits `<end>` | `None`, or finite and `> begin_time` |
| `check_junction_collisions` | `bool` | `True` | SUMO `collision.check-junctions` | `bool` |
| `collision_action` | `str` | `"warn"` | SUMO `collision.action` | in `COLLISION_ACTIONS` |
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

Rules:
- `config = None` uses `NetworkConfig()` (Stage 1, `two_way=False`).
- `prefix` must be non-empty and contain no path separators (`/` or `\`),
  otherwise `ValueError` naming `prefix`.
- All XML files are UTF-8 encoded with an XML declaration (`xml.etree.ElementTree`,
  indented with `ET.indent`). Numeric values are written as plain decimals
  (no scientific notation).

## Compiling the network
In `src/aim/sumo_network.py`:

`find_netconvert() -> Path` — unchanged (checks `PATH`, then `$SUMO_HOME/bin`,
raises `FileNotFoundError` if missing).

`build_network(out_dir: str | Path, config: NetworkConfig | None = None, prefix: str = "crossing", keep_plain_xml: bool = True) -> Path`
1. Calls `write_plain_xml(out_dir, config, prefix)`.
2. Resolves `netconvert` via `find_netconvert()`.
3. Runs `netconvert`:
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

Writes a SUMO `.rou.xml` file from a list of `Vehicle` objects:
1. Checks that `two_way` is a `bool` (otherwise `ValueError` naming `two_way`).
2. Checks that all `vehicle.id` values are unique (otherwise `ValueError`
   naming `vehicles`):
   - when `two_way` is `False`: every `vehicle.lane` must be in `STAGE1_LANES`
     (otherwise `ValueError` naming `lane`) and `vehicle.movement` must be
     `"straight"` (otherwise `ValueError` naming `movement`);
   - when `two_way` is `True`: every `(vehicle.lane, vehicle.movement)` must be
     in `MANOEUVRE_ROUTE_IDS` (otherwise `ValueError` naming `lane` or
     `movement`).
3. Copies and sorts the vehicles by `(v.arrival_time, v.id)` without modifying
   the input list.
4. Creates the parent directory of `path` if needed.
5. Writes `<routes>` containing:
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
6. Returns `Path(path)`.

An empty `vehicles` list is valid: it writes `<vType>` and all 2 (Stage 1) or
12 (Stage 2) `<route>` elements with zero `<vehicle>` elements.

## SUMO configuration
`write_sumocfg(net_file: str | Path, route_file: str | Path, path: str | Path, sim_config: SimConfig | None = None) -> Path`
— unchanged.

## Build script
`scripts/build_sumo_network.py` adds `--two-way` (`action="store_true"`,
default `False`):
- When `--two-way` is omitted: builds Stage-1 scenario (default `--out-dir` is
  `sumo/stage1`, `NetworkConfig(two_way=False)`, `write_routes(..., two_way=False)`).
- When `--two-way` is passed: sets `NetworkConfig(two_way=True)` and
  `write_routes(..., two_way=True)`; if `--out-dir` was not explicitly provided
  on the command line, defaults to `sumo/stage2`.

All other CLI options (`--out-dir`, `--prefix`, `--road-length`, `--max-speed`,
`--junction-type`, `--n-cars`, `--seed`, `--arrival-rate`, `--step-length`,
`--end-time`) remain unchanged.

## Worked example (Stage 2)
With `NetworkConfig(two_way=True)`, `write_plain_xml("sumo/stage2", config)`
writes:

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

*(The Stage-1 `two_way=False` XML output remains identical to the original
Stage-1 specification.)*

## Properties (useful for tests)
Without SUMO installed (pure XML tests):
- Stage 1 (`two_way=False`): 5 nodes, 4 edges (`spreadType="center"`), 2
  straight-only connections, 2 routes (`route_L`, `route_U`); rejects lanes
  outside `STAGE1_LANES` or movements other than `"straight"`.
- Stage 2 (`two_way=True`): 5 nodes, 8 edges (`spreadType="right"`), 12
  explicit connections (no U-turns: no `L_in -> R_out`, `R_in -> L_out`,
  `U_in -> D_out`, `D_in -> U_out`), 12 routes (`route_<lane>_<movement>`).
- Every generated XML parses cleanly with `xml.etree.ElementTree.parse`, uses
  plain decimal numbers (no scientific notation), and `write_routes` never
  mutates its input list.
- Every invalid config value, non-bool `two_way`, invalid `(lane, movement)` or
  duplicate vehicle ID raises `ValueError` naming the offending parameter.

With SUMO installed (`@pytest.mark.sumo`):
- Stage 1 (`two_way=False`): compiles with 4 non-internal edges and 2
  non-internal connections; `sumo -c crossing.sumocfg --no-step-log` exits 0.
- Stage 2 (`two_way=True`):
  - compiles with 8 non-internal edges, junction `J`, and 12 non-internal
    connections (0 turnarounds) for both `junction_type="priority"` and
    `junction_type="traffic_light"`;
  - SUMO's generated `request/@foes` bitmasks on `J` match
    `aim.compatibility.conflicts` across all 66 manoeuvre pairs (0 mismatches);
  - running `sumo -c crossing.sumocfg --no-step-log` with vehicles covering all
    12 `(lane, movement)` routes exits with code 0 and zero route/connection
    warnings.

## Storage and dependencies
- No new Python dependency: `src/aim/sumo_network.py` uses only the standard
  library.
- Compiling `.net.xml` and running `@pytest.mark.sumo` tests requires Eclipse
  SUMO (`netconvert` and `sumo`).
- Generated files go to `sumo/stage1/` (Stage 1) or `sumo/stage2/` (Stage 2);
  `sumo/` is in `.gitignore`.

## Suggested tickets
1. Stage-2 SUMO network support: expand `INCOMING_EDGES` / `OUTGOING_EDGES`,
   add `EXIT_EDGES`, `MANOEUVRE_ROUTE_IDS`, `NetworkConfig.two_way`, update
   `write_plain_xml`, `write_routes`, `scripts/build_sumo_network.py`, and add
   Stage-2 XML + `@pytest.mark.sumo` tests (including the 66/66 `foes` vs
   `compatibility.py` check).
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
