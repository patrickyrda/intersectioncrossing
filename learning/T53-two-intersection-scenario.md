# T53 - Two-intersection scenario (#92)

## 1. Description

`build_two_intersection_network` in `src/aim/two_intersection_network.py` builds the stage-3 SUMO scenario: two adjacent intersections, A (west) and B (east), joined by a two-way connecting road. It makes two copies of the stage-2 intersection with a prefix on every name (`A_L_in`, `B_L_in`...), moves B east, and compiles the result with `netconvert`. `generate_trips` draws the cars, each as a `Trip` with its whole route, and `write_trips` writes them as `<vehicle>` elements. The project needs this so that the model, fitness and GA can stay unchanged: each copy still looks like one stage-2 intersection.

## 2. Call flow

`build_two_intersection_network`, the main function:

```mermaid
sequenceDiagram
    participant Caller
    participant Build as build_two_intersection_network
    participant Plain as write_plain_xml
    participant Compile as compile_network
    participant NC as netconvert (SUMO)
    Caller->>Build: out_dir, config, connecting_length
    alt config.two_way is False
        Build-->>Caller: ValueError naming two_way
    else connecting_length not finite or < 100 m
        Build-->>Caller: ValueError naming connecting_length
    end
    Build->>Plain: out_dir, config
    Plain-->>Build: crossing.nod.xml, .edg.xml, .con.xml
    loop for each of the 3 files
        Build->>Build: copy with prefix A_ and B_, shift B by connecting_length
        Build->>Build: replace A_E and B_W by node M, add 2 connections
    end
    Build->>Compile: the 3 plain files, crossing.net.xml
    Compile->>NC: command line
    alt netconvert not found
        NC-->>Caller: FileNotFoundError
    else non-zero exit code
        NC-->>Caller: RuntimeError with stderr
    end
    NC-->>Compile: crossing.net.xml
    Compile-->>Build: net path
    Build-->>Caller: Path of crossing.net.xml
```

## 3. Simulation

The main function takes no cars, so the run uses the two inputs it does need: the cars from `generate_trips(6, seed=0)` (the worked example of the spec), and the connecting road at 400 m and 100 m. The script builds both networks in a temporary folder and prints the real values.

### Script

File: `learning/scratch/issue-92.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-92.py
```

```python
"""Walkthrough script for #92: two-intersection scenario (needs SUMO's netconvert)."""

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from aim.two_intersection_network import (
    build_two_intersection_network,
    generate_trips,
    write_trips,
)

CAR_SPACE = 7.5  # metres per car: 5 m car plus 2.5 m gap


def lane_length(net_path: Path, lane_id: str) -> float:
    """Return the length (m) of one lane of the compiled network."""
    root = ET.parse(net_path).getroot()
    for lane in root.iter("lane"):
        if lane.get("id") == lane_id:
            return float(lane.get("length"))
    raise KeyError(lane_id)


def count_non_internal(net_path: Path) -> tuple[int, int]:
    """Return the number of non-internal edges and connections of the network."""
    root = ET.parse(net_path).getroot()
    edges = [edge for edge in root.iter("edge") if edge.get("function") != "internal"]
    connections = [
        con
        for con in root.iter("connection")
        if not con.get("from", "").startswith(":") and not con.get("to", "").startswith(":")
    ]
    return len(edges), len(connections)


trips = generate_trips(6, seed=0)
print("=== Trips: generate_trips(6, seed=0) ===")
print(f"{'id':<6}{'depart':<8}{'intersections':<15}edges")
for trip in trips:
    print(f"{trip.id:<6}{trip.depart_time:<8.2f}{len(trip.edges) // 2:<15}{' '.join(trip.edges)}")

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    print()
    print("=== Connecting road: two halves per direction ===")
    for length in (400.0, 100.0):
        net_path = build_two_intersection_network(
            tmp_dir / f"net{int(length)}", connecting_length=length
        )
        half_a = lane_length(net_path, "A_L_out_0")
        half_b = lane_length(net_path, "B_L_in_0")
        cars = int((half_a + half_b) / CAR_SPACE)
        edges, connections = count_non_internal(net_path)
        print(
            f"connecting_length = {length:.0f} m: A_L_out_0 = {half_a:.1f} m, "
            f"B_L_in_0 = {half_b:.1f} m, cars per direction = {cars}, "
            f"edges = {edges}, connections = {connections}"
        )

    print()
    print("=== Route file: the vehicle B_R1 written by write_trips ===")
    routes = write_trips(trips, tmp_dir / "routes.rou.xml")
    root = ET.parse(routes).getroot()
    for vehicle in root.iter("vehicle"):
        if vehicle.get("id") == "B_R1":
            print(ET.tostring(vehicle, encoding="unicode"))
```

### Output

```
=== Trips: generate_trips(6, seed=0) ===
id    depart  intersections  edges
B_R1  1.55    2              B_R_in B_R_out A_R_in A_U_out
B_R2  4.36    1              B_R_in B_U_out
A_D1  6.44    1              A_D_in A_R_out
A_U1  6.81    1              A_U_in A_R_out
A_U2  6.94    1              A_U_in A_U_out
A_D2  7.74    2              A_D_in A_L_out B_L_in B_U_out

=== Connecting road: two halves per direction ===
connecting_length = 400 m: A_L_out_0 = 192.8 m, B_L_in_0 = 192.8 m, cars per direction = 51, edges = 16, connections = 26
connecting_length = 100 m: A_L_out_0 = 42.8 m, B_L_in_0 = 42.8 m, cars per direction = 11, edges = 16, connections = 26

=== Route file: the vehicle B_R1 written by write_trips ===
<vehicle id="B_R1" type="car" depart="1.55" departLane="0" departSpeed="max" departPos="base">
    <route edges="B_R_in B_R_out A_R_in A_U_out" />
  </vehicle>
  
```

### Reading the output

- **Cars:** `B_R1` and `A_D2` cross both intersections, so their routes have 4 edges. The other four cross one, with 2 edges.
- **400 m:** each half of the connecting road is 192.8 m, and the two halves together hold 51 cars per direction.
- **100 m:** each half is 42.8 m, and the two halves together hold 11 cars per direction.
- **Network:** both sizes give 16 non-internal edges and 26 connections, so the length does not change the topology.
- **Route file:** `write_trips` writes `B_R1` with its departure time and its 4 edges, in one `<vehicle>` element.

### Why it works (for the oral)

- **Two copies with a prefix:** the model, the fitness and the GA do not change, because each half is a stage-2 intersection.
- **`Trip`, not `Vehicle`:** a car can cross two intersections, and `Vehicle` describes one crossing, so the whole route needs its own object.
- **At least 100 m:** a car can only be held once it is past `M`, so it needs room to brake there.
