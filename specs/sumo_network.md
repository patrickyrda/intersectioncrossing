# SUMO network: stage-1 one-way crossing

Builds the SUMO files for the stage-1 intersection (two one-way roads crossing
at one junction, straight movements only): plain XML sources, compiled
`.net.xml` network, `.rou.xml` route file and `.sumocfg` configuration file.
Stage 1 only. Builds on [model.md](model.md), [dataset.md](dataset.md) and
[kpis.md](kpis.md).

Code is split by concern:
- `src/aim/sumo_network.py`: pure Python (standard library only; no `traci` or
  `sumolib`), generates the XML files and invokes `netconvert`;
- `scripts/build_sumo_network.py`: thin CLI script that builds a ready-to-run
  scenario on disk.

## Geometry and IDs
In SUMO's Cartesian frame (`+x` is east, `+y` is north), the intersection sits
at the origin `(0, 0)` and matches the lane labels of [model.md](model.md#lanes):

- `L` comes from the west (`W`) and heads east (`E`) along `y = 0`.
- `U` comes from the north (`N`) and heads south (`S`) along `x = 0`.

Nodes:

| Node ID | Coordinates `(x, y)` | `type` | Role |
|---|---|---|---|
| `W` | `(-road_length, 0)` | `dead_end` | west entry (start of `L`) |
| `E` | `(+road_length, 0)` | `dead_end` | east exit (end of `L`) |
| `N` | `(0, +road_length)` | `dead_end` | north entry (start of `U`) |
| `S` | `(0, -road_length)` | `dead_end` | south exit (end of `U`) |
| `J` | `(0, 0)` | `config.junction_type` | center intersection |

Edges (all `numLanes="1"`, `speed=config.max_speed`, `spreadType="center"`):

| Edge ID | `from` | `to` | Lane (`model.md`) | Role |
|---|---|---|---|---|
| `L_in` | `W` | `J` | `L` | incoming approach from west |
| `L_out` | `J` | `E` | `L` | outgoing road to east |
| `U_in` | `N` | `J` | `U` | incoming approach from north |
| `U_out` | `J` | `S` | `U` | outgoing road to south |

`spreadType="center"` aligns each single-lane road on its axis (`y = 0` or
`x = 0`) so both approaches are symmetric.

Connections (straight only; no turns, no U-turns):
- `L_in` lane `0` → `L_out` lane `0`
- `U_in` lane `0` → `U_out` lane `0`

Public constants in `src/aim/sumo_network.py`:
- `JUNCTION_ID: str = "J"`
- `INCOMING_EDGES: dict[str, str] = {"L": "L_in", "U": "U_in"}`
- `OUTGOING_EDGES: dict[str, str] = {"L": "L_out", "U": "U_out"}`
- `ROUTE_IDS: dict[str, str] = {"L": "route_L", "U": "route_U"}`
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
| `check_junction_collisions` | `bool` | `True` | SUMO `collision.check-junctions` | bool |
| `collision_action` | `str` | `"warn"` | SUMO `collision.action` (`"warn"` reports collisions without artificially teleporting cars) | in `COLLISION_ACTIONS` |
| `time_to_teleport` | `float` | `TIME_TO_TELEPORT` (`300.0`) | seconds halted before SUMO teleports a car (`-1` disables) | finite, and `> 0` or `== -1` |

## Plain XML files
In `src/aim/sumo_network.py`:

`write_plain_xml(out_dir: str | Path, config: NetworkConfig | None = None, prefix: str = "crossing") -> tuple[Path, Path, Path]`

Creates `out_dir` if needed and writes the three plain XML inputs for
`netconvert`, returning `(nodes_path, edges_path, connections_path)`:
1. `<prefix>.nod.xml`: root `<nodes>` with the five `<node>` elements
   (`W`, `E`, `N`, `S`, `J`) from the table above.
2. `<prefix>.edg.xml`: root `<edges>` with the four `<edge>` elements
   (`L_in`, `L_out`, `U_in`, `U_out`), each with `numLanes="1"`,
   `speed="<config.max_speed>"`, `spreadType="center"`.
3. `<prefix>.con.xml`: root `<connections>` with the two straight-through
   `<connection>` elements (`L_in` → `L_out`, `U_in` → `U_out`, `fromLane="0"`,
   `toLane="0"`). When explicit connections are given for a `from` edge,
   `netconvert` suppresses guessed turns from that edge.

Rules:
- `config = None` uses `NetworkConfig()`.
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
3. Runs `netconvert` with `subprocess.run`:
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

`write_routes(vehicles: list[Vehicle], path: str | Path, vtype: VehicleTypeConfig | None = None) -> Path`

Writes a SUMO `.rou.xml` file from a list of `Vehicle` objects (e.g. produced by
`generate_batch` in [dataset.md](dataset.md#instance-generator) or hand-crafted
for calibration/tests):
1. Checks that all `vehicle.id` values are unique (otherwise `ValueError` naming
   `vehicles`) and that every `vehicle.lane` is in `ROUTE_IDS` (otherwise
   `ValueError` naming `lane`).
2. Copies and sorts the vehicles by `(v.arrival_time, v.id)` — SUMO requires
   `<vehicle>` elements in a route file to be sorted by `depart`. Never modifies
   the input list.
3. Creates the parent directory of `path` if needed.
4. Writes `<routes>` containing:
   - one `<vType>` from `vtype` (or `VehicleTypeConfig()`), with attributes
     `id`, `vClass`, `length`, `minGap`, `accel`, `decel`, `maxSpeed`, `sigma`,
     `speedDev`, `tau`;
   - one `<route>` per lane in `LANES` order:
     - `<route id="route_L" edges="L_in L_out"/>`
     - `<route id="route_U" edges="U_in U_out"/>`
   - one `<vehicle>` per car in sorted order:
     `id`, `type=vtype.id`, `route=ROUTE_IDS[v.lane]`, `depart=v.arrival_time`,
     `departLane="0"`, `departSpeed="max"`, `departPos="base"`.
5. Returns `Path(path)`.

Rules and semantics:
- An empty `vehicles` list is valid: it writes `<vType>` and the two `<route>`
  elements with zero `<vehicle>` elements.
- `depart` is the time the car enters the **upstream start** of its approach
  (`L_in` or `U_in`). Because both approaches have the same length and speed
  limit, reusing `Vehicle.arrival_time` from `generate_batch` preserves the
  Poisson arrival process and shifts every car's free-flow junction arrival by
  the same constant travel time (`sumo_env.md` computes the free-flow junction
  arrival estimate from the compiled lane length).

## SUMO configuration
In `src/aim/sumo_network.py`:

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
`scripts/build_sumo_network.py` builds a complete, runnable stage-1 scenario
from the command line using `argparse`:

| Argument | Default | Passed to |
|---|---|---|
| `--out-dir` | `sumo/stage1` | `build_network`, output paths for `.rou.xml` and `.sumocfg` |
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
1. Build the network with `build_network(out_dir, net_config, prefix=prefix)`.
2. Generate cars with `generate_batch(n_cars=n_cars, seed=seed, arrival_rate=arrival_rate)`.
3. Write `<out_dir>/<prefix>.rou.xml` with `write_routes(vehicles, rou_path, vtype)`.
4. Write `<out_dir>/<prefix>.sumocfg` with `write_sumocfg(net_path, rou_path, cfg_path, sim_config)`.

## Worked example
With `NetworkConfig()` (defaults: `road_length = 200.0`, `max_speed = 13.89`,
`junction_type = "priority"`), `write_plain_xml("sumo/stage1")` writes:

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

## Properties (useful for tests)
Without SUMO installed (pure XML tests):
- Every generated file parses cleanly with `xml.etree.ElementTree.parse`.
- `write_plain_xml` creates 5 nodes, 4 edges and 2 straight-only connections;
  no turn connection exists between `L_in` and `U_out` or between `U_in` and
  `L_out`.
- `write_routes` does not modify its input list; the `<vehicle>` elements in the
  output always have non-decreasing `depart` times even when the input list is
  unsorted.
- `write_routes` with an empty list writes `<vType>` and both `<route>`
  elements and 0 `<vehicle>` elements.
- `write_routes` always writes `speedDev` on the `<vType>` (`"0"` by default),
  so SUMO never applies its own random default.
- `write_sumocfg` stores relative POSIX paths (no backslashes) and omits `<end>`
  when `end_time is None`.
- Every invalid config value or duplicate vehicle ID raises `ValueError` naming
  the offending field or parameter.

With SUMO installed (`@pytest.mark.sumo`):
- `build_network` produces a `.net.xml` containing edges `L_in`, `L_out`,
  `U_in`, `U_out`, junction `J`, and only 2 non-internal connections (straight
  only, zero turns and zero turnarounds).
- Running `sumo -c crossing.sumocfg --no-step-log` on the example above exits
  with code 0 and zero warnings about unsorted routes or invalid connections.

## Storage and dependencies
- No new Python dependency: `src/aim/sumo_network.py` uses only the standard
  library.
- Compiling `.net.xml` and running `@pytest.mark.sumo` tests requires Eclipse
  SUMO installed with `netconvert` and `sumo` on `PATH` (or `SUMO_HOME` set).
- Generated network, route and config files go to `sumo/stage1/` by default,
  and `sumo/` is in `.gitignore` (rebuilt by the script or in temporary folders
  during tests).

## Suggested tickets
1. XML builders: constants, `NetworkConfig`, `VehicleTypeConfig`, `SimConfig`,
   `write_plain_xml`, `write_routes`, `write_sumocfg`.
   Files: `src/aim/sumo_network.py`, `tests/test_sumo_network.py`.
   Spec: `specs/sumo_network.md#geometry-and-ids`, `#configuration`,
   `#plain-xml-files`, `#route-file`, `#sumo-configuration`.
   Depends on: `src/aim/model.py`. Runs without SUMO.
2. Network compiler and build script: `find_netconvert`, `build_network`,
   `scripts/build_sumo_network.py`, and `@pytest.mark.sumo` integration tests.
   Files: `src/aim/sumo_network.py`, `scripts/build_sumo_network.py`,
   `tests/test_sumo_network.py`.
   Spec: `specs/sumo_network.md#compiling-the-network`, `#build-script`.
   Depends on: ticket 1 and `src/aim/generator.py`. Before running the SUMO
   tests: install SUMO and make sure `netconvert` and `sumo` are on `PATH` (or
   set `SUMO_HOME`).

## Not in this spec
- TraCI connection, reading vehicle positions, estimating `arrival_time`,
  controlling speeds/stops, and logging raw KPI data: `sumo_env.md`.
- V2I passing-order controller loop (FCFS / GA / brute force): `controller.md`.
- Measuring `crossing_time` and `switch_time` from SUMO runs: `calibration.md`.
- Traffic-light signal plans and timing baseline: `baseline_lights.md`.
- Two-way roads (`R`, `D` and turns): stage 2 update of this spec.
- Mixed speeds (`speed_dev > 0`) and using each car's own speed factor in the
  arrival estimate: later phase ([sumo_env.md](sumo_env.md)).
