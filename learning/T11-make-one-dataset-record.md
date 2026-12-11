# T11 - Make one dataset record (#13)

## 1. Description

`make_record` in `src/aim/dataset.py` solves one intersection instance three ways: FCFS, the genetic algorithm (GA) and, if the instance is small enough, brute force. It returns everything as one plain `dict`, one row of the future dataset. The row stores the input cars (in FCFS order), the three solutions with their fitness, the gain of the GA over FCFS, and whether the GA found the true optimum. The project needs this row to train the Seq2Seq model and to measure how good the GA is. The table functions (`build_dataset`, pandas) come in the next ticket.

## 2. Call flow

```mermaid
sequenceDiagram
    participant C as caller
    participant M as make_record
    participant F as fcfs / evaluate
    participant G as run_ga
    participant B as brute_force
    participant D as decode

    C->>M: vehicles, seed, arrival_rate, crossing_time, ga_config, brute_force_max
    M->>M: config = replace(ga_config or GAConfig(), seed=seed)
    M->>F: fcfs(vehicles)
    F-->>M: fcfs_code
    M->>F: evaluate(fcfs_code, vehicles, objective, switch_time)
    F-->>M: fcfs_fitness
    M->>G: run_ga(vehicles, config)
    G-->>M: best_code, best_fitness, top_codes, history, generations_run, stop_reason, runtime_s
    alt n_cars <= brute_force_max
        M->>B: brute_force(vehicles, objective, switch_time)
        B-->>M: best_code, best_fitness
        M->>M: ga_is_optimal = abs(ga_best - optimal) <= 1e-9
    else too many cars
        M->>M: optimal_code, optimal_fitness, ga_is_optimal = None
    end
    M->>D: decode(fcfs_code, vehicles)
    D-->>M: cars in FCFS order (turned into dicts)
    M->>M: gain_pct = 100 * (fcfs - best) / fcfs (0.0 if fcfs is 0)
    M-->>C: one dict (21 columns)
```

## 3. Simulation

Input: 3 cars. `L1` (lane L, arrives at t=0), `L2` (lane L, t=1), `U1` (lane U, t=0.5). All have `crossing_time=2.0`. Call: `make_record(vehicles, seed=7, arrival_rate=0.2, crossing_time=2.0)`.

Intermediate values (from the output below):

| Step | Value |
|---|---|
| Config used | defaults, with `seed=7`, `objective='clearing_time'`, `switch_time=1.0` |
| FCFS code (arrival order: L1 0.0, U1 0.5, L2 1.0) | `LUL`, fitness 8.0 |
| GA best | `LLU`, fitness 7.0 (stopped by `patience` after 50 generations) |
| GA top codes | `LLU` 7.0, `ULL` 7.5, `LUL` 8.0 |
| Brute force (3 <= 14) | `LLU`, fitness 7.0 |
| `ga_is_optimal` | `True` (7.0 vs 7.0) |
| `gain_pct` | 100 * (8.0 - 7.0) / 8.0 = 12.5 |

Why `LLU` wins: the two L cars go together without a switch, then one switch to U. `LUL` pays two switches.

Script `learning/scratch/issue-13.py`:

```python
from aim.model import Vehicle
from aim.fcfs import fcfs
from aim.fitness import evaluate
from aim.brute_force import brute_force
from aim.ga import GAConfig, run_ga
from aim.dataset import make_record

vs = [
    Vehicle(id="L1", lane="L", movement="straight", arrival_time=0.0, crossing_time=2.0),
    Vehicle(id="L2", lane="L", movement="straight", arrival_time=1.0, crossing_time=2.0),
    Vehicle(id="U1", lane="U", movement="straight", arrival_time=0.5, crossing_time=2.0),
]
print("INPUT", vs)
cfg = GAConfig(seed=7)
c = fcfs(vs)
print("fcfs_code", c, "fitness", evaluate(c, vs, cfg.objective, cfg.switch_time))
print("config", cfg)
g = run_ga(vs, cfg)
print("GA", g.best_code, g.best_fitness, g.top_codes, g.history, g.generations_run, g.stop_reason)
b = brute_force(vs, cfg.objective, cfg.switch_time)
print("BF", b.best_code, b.best_fitness)
r = make_record(vs, seed=7, arrival_rate=0.2, crossing_time=2.0)
for k, v in r.items():
    print(k, "=", v)
```

Command:

```
python learning/scratch/issue-13.py
```

Output (`runtime_s` changes at each run):

```
INPUT [Vehicle(id='L1', lane='L', movement='straight', arrival_time=0.0, crossing_time=2.0), Vehicle(id='L2', lane='L', movement='straight', arrival_time=1.0, crossing_time=2.0), Vehicle(id='U1', lane='U', movement='straight', arrival_time=0.5, crossing_time=2.0)]
fcfs_code LUL fitness 8.0
config GAConfig(pop_size=50, generations=200, tournament_size=3, elite=2, crossover_rate=0.9, mutation_rate=0.2, patience=50, time_limit_s=None, seed=7, objective='clearing_time', switch_time=1.0, top_k=5)
GA LLU 7.0 [('LLU', 7.0), ('ULL', 7.5), ('LUL', 8.0)] [7.0, ... 51 values, all 7.0 ...] 50 patience
BF LLU 7.0
id = n3-s7
seed = 7
n_cars = 3
arrival_rate = 0.2
crossing_time = 2.0
switch_time = 1.0
objective = clearing_time
vehicles = [{'id': 'L1', 'lane': 'L', 'movement': 'straight', 'arrival_time': 0.0, 'crossing_time': 2.0}, {'id': 'U1', 'lane': 'U', 'movement': 'straight', 'arrival_time': 0.5, 'crossing_time': 2.0}, {'id': 'L2', 'lane': 'L', 'movement': 'straight', 'arrival_time': 1.0, 'crossing_time': 2.0}]
fcfs_code = LUL
fcfs_fitness = 8.0
best_code = LLU
best_fitness = 7.0
gain_pct = 12.5
optimal_code = LLU
optimal_fitness = 7.0
ga_is_optimal = True
top_codes = [['LLU', 7.0], ['ULL', 7.5], ['LUL', 8.0]]
history = [7.0, ... 51 values, all 7.0 ...]
generations_run = 50
stop_reason = patience
runtime_s = 0.04544940000050701
ga_config = {'pop_size': 50, 'generations': 200, 'tournament_size': 3, 'elite': 2, 'crossover_rate': 0.9, 'mutation_rate': 0.2, 'patience': 50, 'time_limit_s': None, 'seed': 7, 'objective': 'clearing_time', 'switch_time': 1.0, 'top_k': 5}
```

(The two `history` lists are shortened here for reading; the real output prints every value. The first two lines of the GA part are only shown by the script, `make_record` runs the same steps internally.)

Final output: the row above. Note that `vehicles` lists the cars as `L1, U1, L2` (FCFS order), not the input order, and that `[Vehicle(**v) for v in row["vehicles"]]` rebuilds them.
