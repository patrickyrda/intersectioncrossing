# Genetic algorithm (GA)

Searches for the passing order with the lowest fitness (by default the clearing
time, see [fitness.md](fitness.md)). Covers Stage 2 (two-way roads with
compatible parallel movements) and stays backward-compatible with Stage 1.
Builds on [model.md](model.md), [encoding.md](encoding.md),
[compatibility.md](compatibility.md) and [fitness.md](fitness.md). Its results
also become the training data of the Seq2Seq model (see [dataset.md](dataset.md)).

Code is split in three files:
`src/aim/crossover.py`, `src/aim/mutation.py`, `src/aim/ga.py`.

## Representation
- **Chromosome:** a code, i.e. a string of lane labels such as `"LRUDLL"` (see
  [encoding.md](encoding.md#solution-encoding)). The GA only rearranges letters;
  it never modifies vehicles or times.
- **Label counts:** how many times each label appears, e.g. `"LRUDLL"` has
  3 `L`, 1 `R`, 1 `U`, 1 `D`. Every code the GA creates has the same label
  counts as the FCFS code, so it is always valid.
- **Fitness:** `evaluate(code, vehicles, objective, switch_time)` from
  [fitness.md](fitness.md#objectives). **Lower is better.**
- **Ranking:** codes are compared by fitness rounded to 9 decimals, then
  alphabetically. So among codes with the same fitness, the alphabetically
  smallest one ranks first (`"LLU"` before `"ULL"`). This tie rule keeps the
  Seq2Seq labels consistent.

## Operator interface
Crossover and mutation functions can be passed to `run_ga`, so custom operators
plug in without changing `ga.py`:

```python
CrossoverFn = Callable[[str, str, random.Random], str]
MutationFn = Callable[[str, random.Random], str]
```

- Every operator result keeps the exact label counts of its input
  (`Counter(result) == Counter(code)`).
- Operators use only the `rng` they receive, never the global `random` module,
  so a run is reproducible from its seed.
- Operators never modify their inputs.
- Context-aware mutations (such as `directed_mutation`, which needs `vehicles`
  to decode movements and check compatibility) are adapted to `MutationFn` via
  `make_mutation(vehicles, weights, max_group_size)`.

## Crossover
In `src/aim/crossover.py`.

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
In `src/aim/mutation.py`. Four complementary operators — all preserve exact
label counts (`Counter(result) == Counter(code)`) and never consume `rng` when
no valid move exists.

`MUTATION_NAMES: tuple[str, ...] = ("swap", "insertion", "directed", "mini_group")`

### `swap_mutation`
`swap_mutation(code: str, rng: random.Random) -> str`:
- if `code` has fewer than 2 distinct labels (one lane only, or empty), return
  it unchanged without consuming `rng`;
- otherwise pick a position `i = rng.randrange(len(code))`, then a position `j`
  with `rng.choice` among the positions whose label differs from `code[i]`, and
  swap the two labels.

Result keeps label counts and differs from `code` in exactly 2 positions.
Example: `"LLUL"` with `i = 1`, `j = 2` gives `"LULL"`.

### `insertion_mutation`
`insertion_mutation(code: str, rng: random.Random) -> str`:
Removes one label at position `i` and re-inserts it at another position `j`,
shifting the intervening labels by one.
- if `code` has fewer than 2 distinct labels (one lane only, or empty), return
  it unchanged without consuming `rng`;
- otherwise:
  1. pick `i = rng.randrange(len(code))`, let `label = code[i]` and
     `rest = code[:i] + code[i + 1 :]`;
  2. build `valid_targets = [j for j in range(len(code)) if rest[:j] + label + rest[j:] != code]`
     (always non-empty when `len(set(code)) >= 2`);
  3. pick `j = rng.choice(valid_targets)` and return
     `rest[:j] + label + rest[j:]`.

Result keeps label counts and is always strictly different from `code` when
`len(set(code)) >= 2`.
Example: `"LLUR"` with `i = 3` (`"R"`), `rest = "LLU"`, `j = 1` gives `"LRLU"`.

### `directed_mutation`
`directed_mutation(code: str, vehicles: list[Vehicle], rng: random.Random) -> str`:
Stage-2 compatibility-guided move: picks an anchor car `order[i]` and brings
the **first movable compatible car** `order[j]` (`j > i + 1`) right after it
(at position `i + 1`) so they can cross in parallel.
1. Decode `order = decode(code, vehicles)` (raises `ValueError` if `code` is
   not valid for `vehicles`).
2. If `len(order) < 3`, return `code` unchanged without consuming `rng`.
3. Collect all candidate pairs `(i, j)` as follows: for each anchor
   `i` from `0` to `len(order) - 3`:
   - initialize `seen_lanes = {order[i + 1].lane}`;
   - scan `j` from `i + 2` to `len(order) - 1`:
     - if `order[j].lane` is in `seen_lanes`, skip `j` (an earlier car of the
       same lane sits in `order[i + 1 : j]`, so moving `code[j]` to `i + 1`
       would violate no-overtaking and move that earlier car instead);
     - add `order[j].lane` to `seen_lanes`;
     - if `vehicles_compatible(order[i], order[j])`
       ([compatibility.md](compatibility.md)): append `(i, j)` to `candidates`
       and stop scanning for this `i` (first movable compatible car).
4. If `candidates` is empty (e.g. Stage-1 inputs where no two lanes are
   compatible, or all compatible pairs are already adjacent), return `code`
   unchanged without consuming `rng`.
5. Pick `(i, j) = rng.choice(candidates)` and return
   `code[:i + 1] + code[j] + code[i + 1 : j] + code[j + 1 :]`.

Because `code[j]` does not appear in `code[i + 1 : j]`, moving `code[j]` to
position `i + 1` keeps every lane's internal order intact and guarantees that
the exact vehicle `order[j]` now sits at position `i + 1` right after
`order[i]`, with `result != code`.

Example 1: `L1` (`L straight`), `U1` (`U straight`), `R1` (`R straight`),
`code = "LUR"`. For `i = 0` (`L1`), `j = 2` (`R1`) is compatible and unblocked,
so `(0, 2)` is the sole candidate -> returns `"LRU"`.

Example 2 (blocking check): `L1` (`L straight`), `U1` (`U straight`),
`R1` (`R left`), `R2` (`R straight`), `code = "LURR"`. For `i = 0` (`L1`),
`R1` conflicts with `L1` and adds `"R"` to `seen_lanes`, so `R2` (`j = 3`) is
skipped (cannot overtake `R1`). No candidate exists -> returns `"LURR"`
unchanged.

### `mini_group_mutation`
`mini_group_mutation(code: str, rng: random.Random, max_group_size: int = 3) -> str`:
Block-insertion (Or-opt) move: lifts a contiguous mini-group (platoon) of 2 to
`max_group_size` cars and moves it intact to another position in the sequence.
- `max_group_size` must be an `int >= 2` (a `bool` is not valid), otherwise
  raise `ValueError` naming `max_group_size`.
- if `len(code) < 3` or `len(set(code)) < 2`, return `code` unchanged without
  consuming `rng`;
- otherwise:
  1. let `hi = min(max_group_size, len(code) - 1)` and draw
     `k = rng.randint(2, hi)`;
  2. draw `start = rng.randrange(len(code) - k + 1)`;
  3. let `block = code[start : start + k]` and
     `rest = code[:start] + code[start + k :]`;
  4. build `valid_dests = [d for d in range(len(rest) + 1) if rest[:d] + block + rest[d:] != code]`
     (always non-empty when `len(code) >= 3` and `len(set(code)) >= 2`);
  5. draw `dest = rng.choice(valid_dests)` and return
     `rest[:dest] + block + rest[dest:]`.

Result keeps label counts and is always strictly different from `code` when
`len(code) >= 3` and `len(set(code)) >= 2`.
Example: `"UULLR"` with `k = 2`, `start = 2` (`block = "LL"`, `rest = "UUR"`),
`dest = 0` gives `"LLUUR"`.

### `MutationWeights` and `make_mutation`
In `src/aim/mutation.py`:

`MutationWeights` is a frozen dataclass specifying relative selection weights
across the four mutations (validated in `__post_init__`):

| Field | Default | Meaning | Rule |
|---|---|---|---|
| `swap` | `0.25` | relative weight of `swap_mutation` | finite and `>= 0.0` |
| `insertion` | `0.25` | relative weight of `insertion_mutation` | finite and `>= 0.0` |
| `directed` | `0.25` | relative weight of `directed_mutation` | finite and `>= 0.0` |
| `mini_group` | `0.25` | relative weight of `mini_group_mutation` | finite and `>= 0.0` |

- Any invalid field raises `ValueError` naming the field.
- The sum `swap + insertion + directed + mini_group` must be strictly `> 0.0`,
  otherwise raise `ValueError` naming `weights` (weights do not have to sum to
  `1.0`; any positive total is normalized by `rng.choices`).

`make_mutation(vehicles: list[Vehicle], weights: MutationWeights | None = None, max_group_size: int = 3) -> MutationFn`:
- `weights = MutationWeights()` if `None`;
- validates `max_group_size` is an `int >= 2` (not `bool`), otherwise raises
  `ValueError` naming `max_group_size`;
- captures a copy of `vehicles` (never mutates caller's list);
- returns a `MutationFn` `(code: str, rng: random.Random) -> str` that draws
  one operator name via
  `rng.choices(MUTATION_NAMES, weights=(w.swap, w.insertion, w.directed, w.mini_group), k=1)[0]`
  and delegates to the corresponding operator.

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
| `mutation_weights` | `MutationWeights()` | weights used to build the default portfolio mutation when `run_ga`'s `mutation` argument is `None` | `MutationWeights` instance |
| `max_group_size` | `3` | maximum block length passed to `mini_group_mutation` in the default portfolio | `int >= 2` (not `bool`) |

Because `MutationWeights` is a frozen dataclass, `GAConfig` remains immutable
and `dataclasses.asdict(config)` serializes cleanly to JSON (used by
[dataset.md](dataset.md) and [controller.md](controller.md)).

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
`run_ga(vehicles: list[Vehicle], config: GAConfig | None = None, crossover: CrossoverFn = order_crossover, mutation: MutationFn | None = None) -> GAResult`
(`None` for `config` means `GAConfig()`; `None` for `mutation` builds
`make_mutation(vehicles, config.mutation_weights, max_group_size=config.max_group_size)`):

1. **One random generator** for the whole run: `rng = random.Random(config.seed)`.
   It is used for everything random, and passed to the operators.
2. **Mutation operator:** if `mutation is None`, use
   `make_mutation(vehicles, config.mutation_weights, max_group_size=config.max_group_size)`;
   otherwise use the caller-supplied `mutation` directly (preserving full
   backward compatibility for custom operators or pure `swap_mutation`).
3. **Only one possible order?** If the vehicles use fewer than 2 lanes (no car,
   one car, or one lane only), return the FCFS code right away:
   `generations_run = 0`, `history = [its fitness]`,
   `stop_reason = "single_solution"`. With no car: `best_code = ""` and
   `best_fitness = 0.0`.
4. **Initial population:** the FCFS code ([encoding.md](encoding.md#fcfs)), then
   random valid codes (the FCFS labels shuffled with `rng.shuffle`) until there
   are `pop_size` codes. Duplicates are allowed.
5. **Evaluate** every code. Keep a cache (`dict` code -> fitness) so a code is
   never evaluated twice in a run.
6. **One generation:**
   - **elitism:** the `elite` best codes of the current population (by ranking)
     go to the next one unchanged;
   - **children,** until the new population has `pop_size` codes: pick two
     parents by **tournament** (`rng.sample` of `tournament_size` codes from the
     population, the best by ranking wins); if `rng.random() < crossover_rate`
     the child is `crossover(parent1, parent2, rng)`, else a copy of parent 1;
     then if `rng.random() < mutation_rate`, `child = mutation_fn(child, rng)`;
   - evaluate the new codes, then append the best fitness so far to `history`.
7. **Stop** at the first of these, checked in this order:
   `generations` reached -> `"generations"`; no improvement (a drop of more than
   `1e-9` in the best fitness) for `patience` generations in a row ->
   `"patience"`; `time_limit_s` seconds passed since the start -> `"time_limit"`.
8. **Result:** rank every code evaluated during the run; `top_codes` are the
   `top_k` first, and `best_code` is the first of them.

### Example
With the three Stage-1 cars of [fitness.md](fitness.md#worked-examples) (`L1`,
`L2`, `U1`) and the default config, the only valid codes are `"LLU"` (7.0),
`"ULL"` (7.5) and `"LUL"` (8.0). The GA returns `best_code = "LLU"`,
`best_fitness = 7.0`, `top_codes = [("LLU", 7.0), ("ULL", 7.5), ("LUL", 8.0)]`
and `stop_reason = "patience"`.

With the three Stage-2 cars of [fitness.md](fitness.md#worked-examples)
(`L1 straight`, `U1 straight`, `R1 straight`), the GA finds `best_code = "ULR"`
(`best_fitness = 5.2`) for `objective="clearing_time"`, and `best_code = "LRU"`
(`best_fitness = 1.1`) for `objective="average_waiting_time"`.

## Guarantees (useful for tests)
- `best_code` is valid for the vehicles, and its fitness is never worse than
  FCFS (FCFS is in the initial population and elitism keeps the best).
- `history` never goes up, and its length is `generations_run + 1`.
- Same vehicles, config and operators give the same result (except `runtime_s`).
- With 6 cars or fewer (Stage 1 or Stage 2), `best_fitness` equals the
  brute-force optimum (see [brute_force.md](brute_force.md)).
- Every mutation keeps exact label counts (`Counter(result) == Counter(code)`):
  - `swap_mutation` changes exactly 2 positions when `len(set(code)) >= 2`;
  - `insertion_mutation` returns a code `!= code` when `len(set(code)) >= 2`;
  - `mini_group_mutation` returns a code `!= code` when `len(code) >= 3` and
    `len(set(code)) >= 2`;
  - `directed_mutation` places a compatible vehicle right after its anchor when
    a movable compatible pair exists, and returns `code` unchanged otherwise.
- `top_codes` has no duplicates, is in ranking order, and has at most `top_k`
  entries.

## Suggested tickets
1. Stage-2 mutations: `MUTATION_NAMES`, `insertion_mutation`,
   `directed_mutation`, `mini_group_mutation`, `MutationWeights`,
   `make_mutation`.
   Files: `src/aim/mutation.py`, `tests/test_mutation.py`.
   Spec: `specs/ga.md#mutations`.
   Depends on: Stage-2 model (`specs/model.md`) and compatibility
   (`specs/compatibility.md`).
2. GA portfolio integration: add `mutation_weights` and `max_group_size` to
   `GAConfig`, update `run_ga` default `mutation=None` to build
   `make_mutation(...)`.
   Files: `src/aim/ga.py`, `tests/test_ga.py`.
   Spec: `specs/ga.md#skeleton`.
   Depends on: ticket 1 and Stage-2 fitness (`specs/fitness.md`).

## Not in this spec
- Additional crossover operators (if experiments show `order_crossover` needs
  alternatives).
- Tuning mutation weights or comparing operators empirically: `experiments.md`,
  later.
- Generating instances and saving results for Seq2Seq: [dataset.md](dataset.md).
