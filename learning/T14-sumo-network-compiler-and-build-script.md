# T14 - SUMO network compiler and build script

## 1. Description

`find_netconvert` locates SUMO's `netconvert` program (first on `PATH`, then in `$SUMO_HOME/bin`). `build_network` writes the three plain XML files (nodes, edges, connections) and runs `netconvert` on them to produce the compiled `<prefix>.net.xml`. It raises `RuntimeError` with `netconvert`'s stderr if the program fails, and it can delete the plain XML files afterwards. `scripts/build_sumo_network.py` chains it with `generate_batch`, `write_routes` and `write_sumocfg` to write a complete runnable stage-1 scenario (`.net.xml`, `.rou.xml`, `.sumocfg`) from command-line arguments. The project needs this so that SUMO (later driven through TraCI) has a real network to simulate.

## 2. Call flow

Main function: `build_scenario` in the script (it calls `build_network`).

```mermaid
sequenceDiagram
    participant CLI as build_scenario (script)
    participant BN as build_network
    participant WP as write_plain_xml
    participant FN as find_netconvert
    participant NC as netconvert (subprocess)
    participant WR as write_routes / write_sumocfg

    CLI->>BN: out_dir, NetworkConfig, prefix
    BN->>WP: out_dir, config, prefix
    WP-->>BN: nodes_path, edges_path, connections_path
    BN->>FN: (no arguments)
    alt not on PATH and not in $SUMO_HOME/bin
        FN-->>BN: raises FileNotFoundError
    else found
        FN-->>BN: Path to netconvert
    end
    BN->>NC: --node-files --edge-files --connection-files --no-turnarounds --output-file prefix.net.xml
    alt exit code != 0
        NC-->>BN: returncode, stderr
        BN-->>CLI: raises RuntimeError (includes stderr)
    else exit code == 0
        NC-->>BN: returncode 0
    end
    opt keep_plain_xml is False
        BN->>BN: delete the 3 plain XML files
    end
    BN-->>CLI: net_path
    Note over CLI: generate_batch(n_cars, seed, arrival_rate) gives the vehicles
    CLI->>WR: vehicles, VehicleTypeConfig(max_speed), net_path
    WR-->>CLI: rou_path, cfg_path
```

Points to know for the oral:
- The script passes `--max-speed` to both `NetworkConfig` and `VehicleTypeConfig`.
- The script calls `build_network` with the default `keep_plain_xml=True`, so the plain files stay next to the outputs. The simulation below uses `keep_plain_xml=False` to show the deletion.
- `main` turns a `ValueError` into an argparse error. It does not catch `FileNotFoundError` or `RuntimeError`.

## 3. Simulation

Input: 4 cars from `generate_batch(n_cars=4, seed=1)`, default `NetworkConfig()` (road length 200 m, max speed 13.89 m/s, junction type `priority`), prefix `demo`, output folder `learning/scratch/issue-30-out`, `keep_plain_xml=False`.

Script `learning/scratch/issue-30.py`:

```python
from pathlib import Path

from aim.generator import generate_batch
from aim.sumo_network import (
    NetworkConfig,
    SimConfig,
    VehicleTypeConfig,
    build_network,
    find_netconvert,
    write_routes,
    write_sumocfg,
)

out_dir = Path("learning/scratch/issue-30-out")

vehicles = generate_batch(n_cars=4, seed=1)
print("== vehicles")
for v in vehicles:
    print(v.id, v.lane, v.arrival_time)

print("== find_netconvert")
print(find_netconvert())

print("== build_network (keep_plain_xml=False)")
net = build_network(out_dir, NetworkConfig(), prefix="demo", keep_plain_xml=False)
print("returned:", net)
print("files:", sorted(p.name for p in out_dir.iterdir()))

vtype = VehicleTypeConfig(max_speed=NetworkConfig().max_speed)
rou = write_routes(vehicles, out_dir / "demo.rou.xml", vtype)
cfg = write_sumocfg(net, rou, out_dir / "demo.sumocfg", SimConfig())
print("files:", sorted(p.name for p in out_dir.iterdir()))
print("== demo.rou.xml")
print(rou.read_text())
print("== demo.sumocfg")
print(cfg.read_text())
print("== connections in net.xml (non-internal)")
for line in net.read_text().splitlines():
    if "<connection " in line and 'from=":' not in line:
        print(line.strip())
```

Command:

```
python learning/scratch/issue-30.py
```

Output:

```
== vehicles
L1 L 0.36
U1 U 1.1
U2 U 4.67
L2 L 7.31
== find_netconvert
C:\Program Files\SUMO\bin\netconvert.EXE
== build_network (keep_plain_xml=False)
returned: learning\scratch\issue-30-out\demo.net.xml
files: ['demo.net.xml']
files: ['demo.net.xml', 'demo.rou.xml', 'demo.sumocfg']
== demo.rou.xml
<?xml version='1.0' encoding='utf-8'?>
<routes>
  <vType id="car" vClass="passenger" length="5" minGap="2.5" accel="2.6" decel="4.5" maxSpeed="13.89" sigma="0" speedDev="0" tau="1" />
  <route id="route_L" edges="L_in L_out" />
  <route id="route_U" edges="U_in U_out" />
  <vehicle id="L1" type="car" route="route_L" depart="0.36" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="U1" type="car" route="route_U" depart="1.1" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="U2" type="car" route="route_U" depart="4.67" departLane="0" departSpeed="max" departPos="base" />
  <vehicle id="L2" type="car" route="route_L" depart="7.31" departLane="0" departSpeed="max" departPos="base" />
</routes>
== demo.sumocfg
<?xml version='1.0' encoding='utf-8'?>
<configuration>
  <input>
    <net-file value="demo.net.xml" />
    <route-files value="demo.rou.xml" />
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
== connections in net.xml (non-internal)
<connection from="L_in" to="L_out" fromLane="0" toLane="0" via=":J_1_0" dir="s" state="M"/>
<connection from="U_in" to="U_out" fromLane="0" toLane="0" via=":J_0_0" dir="s" state="m"/>
```

Step by step (the netconvert path in the output is from Patrick's machine; yours may differ):

| Step | What happens | Value |
|---|---|---|
| 1 | `generate_batch(4, seed=1)` | L1 (L, 0.36 s), U1 (U, 1.1 s), U2 (U, 4.67 s), L2 (L, 7.31 s) |
| 2 | `write_plain_xml` writes the 3 plain files | `demo.nod.xml`, `demo.edg.xml`, `demo.con.xml` in the output folder |
| 3 | `find_netconvert` | `C:\Program Files\SUMO\bin\netconvert.EXE` |
| 4 | `netconvert` runs with `--no-turnarounds` and exits with 0 | `demo.net.xml` created |
| 5 | `keep_plain_xml=False`: the three plain files are deleted | folder holds only `demo.net.xml` |
| 6 | `build_network` returns the net path | `learning\scratch\issue-30-out\demo.net.xml` |
| 7 | `write_routes` sorts by arrival time and writes one `<vType>`, two `<route>`s (`route_L`: `L_in L_out`, `route_U`: `U_in U_out`) and 4 `<vehicle>`s | `demo.rou.xml` |
| 8 | `write_sumocfg` writes the paths relative to the config's folder | `demo.sumocfg` with `net-file demo.net.xml`, `route-files demo.rou.xml`, step 0.1, no `<end>` |

Final output: three files on disk, `demo.net.xml`, `demo.rou.xml` and `demo.sumocfg`. The compiled network has exactly two non-internal connections, `L_in -> L_out` and `U_in -> U_out`, both straight (`dir="s"`). It has no turns and no turnarounds.
