# Genetic algorithm (GA)

Searches for the passing order with the lowest fitness (by default the clearing
time, see [fitness.md](fitness.md)). Stage 1 only. Its results also become the
training data of the Seq2Seq model (see [dataset.md](dataset.md)).

Code is split in three files, one ticket each:
`src/aim/crossover.py`, `src/aim/mutation.py`, `src/aim/ga.py`.

## Representation
- **Chromosome:** a code, i.e. a string of lane labels such as `"LLUL"` (see
  [encoding.md](encoding.md#solution-encoding)). The GA only rearranges letters;
  it never touches vehicles or times directly.
- **Label counts:** how many times each label appears, e.g. `"LLUL"` has 3 `L`
  and 1 `U`. Every code the GA creates has the same label counts as the FCFS code,
  so it is always valid.
- **Fitness:** `evaluate(code, vehicles, objective, switch_time)` from
  [fitness.md](fitness.md#objectives). **Lower is better.**
- **Ranking:** codes are compared by fitness rounded to 9 decimals, then
  alphabetically. So among codes with the same fitness, the alphabetically
  smallest one ranks first (`"LLU"` before `"ULL"`). This tie rule keeps the
  Seq2Seq labels consistent.

## Operator interface
Crossover and mutation functions are passed to `run_ga`, so new ones plug in
without changing `ga.py`:

```python
crossover(parent1: str, parent2: str, rng: random.Random) -> str
mutation(code: str, rng: random.Random) -> str
```

- The result keeps the label counts of its input.
- Operators use only the `rng` they receive, never the global `random` module,
  so a run is reproducible from its seed.
- Operators never modify their inputs (strings are immutable anyway).

## Crossover
In `src/aim/crossover.py`. More crossovers may be added in later tickets.

`order_crossover_slice(parent1: str, parent2: str, start: int, end: int) -> str`,
the deterministic core:
1. the child keeps `parent1[start:end]` at the same positions;
2. the other positions are filled from left to right with the labels of
   `parent2`, read in order, skipping a label when the child already has as many
   of it as `parent1` has.

Rules:
- `parent1` and `parent2` must have the same label counts, otherwise `ValueError`;
- `0 <= start <= end <= len(parent1)`, otherwise `ValueError`.

Example: `parent1 = "LLLUU"`, `parent2 = "UULLL"`, `start = 1`, `end = 3`.
- Kept from parent 1 (positions 1 and 2): `_LL__`. Still to place: one `L`, two `U`.
- Read parent 2 in order: `U` goes to position 0, the next `U` to position 3, then
  `L` to position 4; the remaining `L`s are skipped (none left to place).
- Child: `"ULLUL"` (3 `L`, 2 `U`, like both parents).

`order_crossover(parent1: str, parent2: str, rng: random.Random) -> str`, the
operator used by the GA:
- if `len(parent1) < 2`, return `parent1`;
- otherwise draw `start, end = sorted(rng.sample(range(len(parent1) + 1), 2))`
  and return `order_crossover_slice(parent1, parent2, start, end)`.

## Mutations
In `src/aim/mutation.py`. Only a basic mutation for now; later tickets will add
insertion, the directed mutation (bring the first compatible car right after the
previous one) and the mini-group mutation.

`swap_mutation(code: str, rng: random.Random) -> str`:
- if `code` has fewer than 2 different labels (one lane only, or empty), return
  it unchanged;
- otherwise pick a position `i = rng.randrange(len(code))`, then a position `j`
  with `rng.choice` among the positions whose label differs from `code[i]`, and
  swap the two labels.

So the result keeps the label counts and differs from `code` in exactly 2
positions. Example: `"LLUL"` with `i = 1`, `j = 2` gives `"LULL"`.

## Skeleton
In `src/aim/ga.py`.

### Configuration
`GAConfig` is a frozen dataclass; an invalid value raises `ValueError` naming the
field (in `__post_init__`):

| Field | Default | Meaning | Rule |
|---|---|---|---|
| `pop_size` | 50 | codes per generation | `>= 2` |
| `generations` | 200 | maximum number of generations | `>= 0` |
| `tournament_size` | 3 | codes drawn per tournament | `1 <= ... <= pop_size` |
| `elite` | 2 | best codes copied unchanged to the next generation | `0 <= ... < pop_size` |
| `crossover_rate` | 0.9 | probability of applying crossover (otherwise the child copies parent 1) | in `[0, 1]` |
| `mutation_rate` | 0.2 | probability of applying mutation to a child | in `[0, 1]` |
| `patience` | 50 | stop after this many generations without improvement; `None` = off | `None` or `>= 1` |
| `time_limit_s` | `None` | stop once this many seconds have passed; `None` = off | `None` or `> 0` |
| `seed` | 0 | seed of the run's `random.Random` | any int |
| `objective` | `"clearing_time"` | passed to `evaluate` | in `OBJECTIVES` |
| `switch_time` | `SWITCH_TIME` | passed to `evaluate` | finite and `>= 0` |
| `top_k` | 5 | how many best codes `GAResult.top_codes` keeps | `>= 1` |

### Result
`GAResult` is a frozen dataclass:

| Field | Type | Meaning |
|---|---|---|
| `best_code` | `str` | the best code found (first in the ranking) |
| `best_fitness` | `float` | its fitness |
| `top_codes` | `list[tuple[str, float]]` | the `top_k` best distinct codes evaluated during the run, with their fitness, in ranking order (`top_codes[0]` is the best) |
| `history` | `list[float]` | best fitness so far: `history[0]` for the initial population, then one value per generation; length `generations_run + 1` |
| `generations_run` | `int` | how many generations ran |
| `runtime_s` | `float` | wall-clock seconds of the run |
| `seed` | `int` | the seed used |
| `stop_reason` | `str` | `"generations"`, `"patience"`, `"time_limit"` or `"single_solution"` |

The GA only returns data. It never writes files and never stores the vehicles:
whoever calls it already has them (see [dataset.md](dataset.md)).

### Algorithm
`run_ga(vehicles: list[Vehicle], config: GAConfig | None = None, crossover=order_crossover, mutation=swap_mutation) -> GAResult`
(`None` means `GAConfig()`):

1. **One random generator** for the whole run: `rng = random.Random(config.seed)`.
   It is used for everything random, and passed to the operators.
2. **Only one possible order?** If the vehicles use fewer than 2 lanes (no car,
   one car, or one lane only), return the FCFS code right away:
   `generations_run = 0`, `history = [its fitness]`,
   `stop_reason = "single_solution"`. With no car: `best_code = ""` and
   `best_fitness = 0.0`.
3. **Initial population:** the FCFS code ([encoding.md](encoding.md#fcfs)), then
   random valid codes (the FCFS labels shuffled with `rng.shuffle`) until there
   are `pop_size` codes. Duplicates are allowed.
4. **Evaluate** every code. Keep a cache (`dict` code → fitness) so a code is
   never evaluated twice in a run.
5. **One generation:**
   - **elitism:** the `elite` best codes of the current population (by ranking)
     go to the next one unchanged;
   - **children,** until the new population has `pop_size` codes: pick two
     parents by **tournament** (`rng.sample` of `tournament_size` codes from the
     population, the best by ranking wins); if `rng.random() < crossover_rate`
     the child is `crossover(parent1, parent2, rng)`, else a copy of parent 1;
     then if `rng.random() < mutation_rate`, `child = mutation(child, rng)`;
   - evaluate the new codes, then append the best fitness so far to `history`.
6. **Stop** at the first of these, checked in this order:
   `generations` reached → `"generations"`; no improvement (a drop of more than
   `1e-9` in the best fitness) for `patience` generations in a row →
   `"patience"`; `time_limit_s` seconds passed since the start → `"time_limit"`.
7. **Result:** rank every code evaluated during the run; `top_codes` are the
   `top_k` first, and `best_code` is the first of them.

### Example
With the three cars of [fitness.md](fitness.md#schedule) (`L1`, `L2`, `U1`) and
the default config, the only valid codes are `"LLU"` (7.0), `"ULL"` (7.5) and
`"LUL"` (8.0). The GA returns `best_code = "LLU"`, `best_fitness = 7.0`,
`top_codes = [("LLU", 7.0), ("ULL", 7.5), ("LUL", 8.0)]` and
`stop_reason = "patience"` (the best is already in the initial population, so 50
generations pass without improvement).

## Guarantees (useful for tests)
- `best_code` is valid for the vehicles, and its fitness is never worse than
  FCFS (FCFS is in the initial population and elitism keeps the best).
- `history` never goes up, and its length is `generations_run + 1`.
- Same vehicles, config and operators give the same result (except `runtime_s`).
- With 6 cars or fewer, `best_fitness` equals the brute-force optimum (see
  [brute_force.md](brute_force.md)).
- Every operator result keeps the label counts; `swap_mutation` changes exactly 2
  positions when there are 2 lanes or more.
- `top_codes` has no duplicates, is in ranking order, and has at most `top_k`
  entries.

## Suggested tickets
1. Crossover: `order_crossover_slice`, `order_crossover`. Files:
   `src/aim/crossover.py`, `tests/test_crossover.py`. Spec: `specs/ga.md#crossover`.
2. Mutation: `swap_mutation`. Files: `src/aim/mutation.py`,
   `tests/test_mutation.py`. Spec: `specs/ga.md#mutations`.
3. Skeleton: `GAConfig`, `GAResult`, `run_ga`. Files: `src/aim/ga.py`,
   `tests/test_ga.py`. Spec: `specs/ga.md#skeleton`. Depends on tickets 1 and 2,
   on the fitness ticket that provides `evaluate`, on FCFS (initial population)
   and on brute force (its tests compare with the optimum).

Tickets 1 and 2 are independent of each other.

## Not in this spec
- More operators (insertion, directed and mini-group mutations, other
  crossovers): later tickets, added to the sections above.
- Generating instances and saving results for Seq2Seq: `dataset.md`.
- Comparing operators and parameters: experiments, later.
