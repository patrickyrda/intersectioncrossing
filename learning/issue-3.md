# Issue #3: Encode and decode passing orders

## 1. Description

`src/aim/encoding.py` converts between a lane-label code such as `"LUUL"` and the list of vehicles in that passing order. `decode(code, vehicles)` turns the code into vehicles: the k-th occurrence of a label is the k-th car of that lane. `encode(order)` does the reverse and raises `ValueError` if a lane's cars are out of order (overtaking). The GA and FCFS work on these codes, so every later ticket needs this conversion, and it guarantees that the lane order is always respected.

## 2. Call flow

```mermaid
flowchart TD
    D["decode(code, vehicles)"] -->|"vehicles"| LQ["lane_queues (aim.model)"]
    LQ -->|"queues: lane to cars sorted by (arrival_time, id)"| D
    D -->|"Counter(code) must equal the queue sizes, else ValueError"| D
    D -->|"list of Vehicle in passing order"| OUT1(("order"))
    E["encode(order)"] -->|"order"| LQ
    LQ -->|"queues of the order's vehicles"| E
    E -->|"each car must equal the next car of its lane, else ValueError (overtaking)"| E
    E -->|"code string"| OUT2(("code"))
```

## 3. Simulation

Four cars: L1 (t=0.0), L2 (t=1.0), U1 (t=0.5), U2 (t=2.0). The input list is shuffled on purpose. The code is `"LUUL"`.

Script `learning/scratch/issue-3.py`:

```python
from aim.model import Vehicle, lane_queues
from aim.encoding import decode, encode


def v(id, lane, t):
    return Vehicle(id, lane, "straight", t, 2.0)


L1 = v("L1", "L", 0.0)
L2 = v("L2", "L", 1.0)
U1 = v("U1", "U", 0.5)
U2 = v("U2", "U", 2.0)
vehicles = [U2, L2, U1, L1]  # shuffled on purpose
print("input ids:", [x.id for x in vehicles])
print("arrival:", {x.id: x.arrival_time for x in vehicles})
queues = lane_queues(vehicles)
for lane, q in queues.items():
    print("queue", lane, [x.id for x in q])
code = "LUUL"
pos = {lane: 0 for lane in queues}
for i, label in enumerate(code):
    car = queues[label][pos[label]]
    print(f"step {i}: label {label} -> occurrence #{pos[label] + 1} -> {car.id}")
    pos[label] += 1
order = decode(code, vehicles)
print("decode:", [x.id for x in order])
print("encode:", encode(order))
print("input unchanged:", [x.id for x in vehicles])
try:
    encode([L2, U1, L1, U2])
except ValueError as e:
    print("overtaking:", e)
try:
    decode("LLL", vehicles)
except ValueError as e:
    print("bad code:", e)
```

Command:

```
python learning/scratch/issue-3.py
```

Output:

```
input ids: ['U2', 'L2', 'U1', 'L1']
arrival: {'U2': 2.0, 'L2': 1.0, 'U1': 0.5, 'L1': 0.0}
queue L ['L1', 'L2']
queue U ['U1', 'U2']
step 0: label L -> occurrence #1 -> L1
step 1: label U -> occurrence #1 -> U1
step 2: label U -> occurrence #2 -> U2
step 3: label L -> occurrence #2 -> L2
decode: ['L1', 'U1', 'U2', 'L2']
encode: LUUL
input unchanged: ['U2', 'L2', 'U1', 'L1']
overtaking: overtaking in lane L: L2 before L1
bad code: code 'LLL' is not valid for lanes with vehicle counts {'L': 2, 'U': 2}
```

Step by step:

1. `lane_queues` sorts each lane by arrival time (ties by id), so the shuffled input becomes queue L = [L1, L2] and queue U = [U1, U2].
2. `decode` first checks that the code has exactly 2 `L` and 2 `U`. This matches the queue sizes.
3. It then walks through the code and takes the next unused car of each lane:

| Step | Label | Occurrence of the label | Car |
|------|-------|-------------------------|-----|
| 0 | L | 1st | L1 |
| 1 | U | 1st | U1 |
| 2 | U | 2nd | U2 |
| 3 | L | 2nd | L2 |

4. Result of `decode`: `[L1, U1, U2, L2]`. `encode` of that list gives back `"LUUL"`, and the input list is not modified.
5. Errors: `encode([L2, U1, L1, U2])` fails because L2 comes before L1. `decode("LLL", ...)` fails because the code has 3 `L` and no `U`, but the lanes hold 2 and 2 cars.
