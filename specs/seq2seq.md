# Seq2Seq: neural passing-order model, training and live inference

A lightweight sequence-to-sequence neural model (PyTorch) that predicts a
near-optimal passing-order code directly from a snapshot of approaching
vehicles, trains offline on labelled JSONL datasets
([snapshot_dataset.md](snapshot_dataset.md) or [dataset.md](dataset.md)), saves
a portable checkpoint under `models/`, and runs in real time as the `"seq2seq"`
method of the V2I controller ([controller.md](controller.md), [run.md](run.md)).

Covers Stage 2 (two-way roads, 4 lanes and 3 movements) and Stage 1 (one-way
roads, `L`/`U` straight only) with the exact same feature representation and
model architecture. Builds on [model.md](model.md), [encoding.md](encoding.md),
[fitness.md](fitness.md), [dataset.md](dataset.md),
[snapshot_dataset.md](snapshot_dataset.md), [controller.md](controller.md),
[run.md](run.md) and [kpis.md](kpis.md).

Code is split by concern so that **non-Seq2Seq modules (`controller.py`,
`runner.py`, optimizers) never import `torch` at import time**:
- `src/aim/seq2seq_data.py`: pure Python + NumPy/pandas feature encoding,
  vocabulary, `FeatureScaler`, grouped train/val/test splitting (no `torch`
  and no `scikit-learn` import; testable without PyTorch);
- `src/aim/seq2seq.py`: PyTorch model (`Seq2SeqConfig`, `Seq2SeqModel`),
  constrained/free greedy decoding, `Seq2SeqPredictor` wrapper, checkpoint
  save/load (`models/<model_name>/`), and training loop (`TrainConfig`,
  `TrainResult`, `train_seq2seq`);
- `scripts/train_seq2seq.py`: lightweight CLI to train a model from a JSONL
  dataset and save its checkpoint and training metrics under `models/`;
- `src/aim/controller.py`, `src/aim/runner.py`, `scripts/run_sumo.py`:
  `"seq2seq"` method integration via an injected `Seq2SeqPredictorFn` callable
  and lazy import in `run_one`.

## 1. Vocabulary and feature representation
In `src/aim/seq2seq_data.py` (no `torch` import):

### Vocabulary
Output passing-order codes have known length `N = len(vehicles)` over `LANES`:
- `LANE_TO_ID: dict[str, int] = {"L": 0, "R": 1, "U": 2, "D": 3}`
- `ID_TO_LANE: tuple[str, ...] = ("L", "R", "U", "D")`
- `BOS_ID: int = 4` (decoder start token at step 0)
- `PAD_ID: int = 5` (padding token for mini-batching; ignored by loss)
- `VOCAB_SIZE: int = 6`
- `NUM_LANE_CLASSES: int = 4` (decoder output logits cover only indices `0..3`)

No `<EOS>` token is required because a valid code always has exact length `N`.

### Per-vehicle input features (`INPUT_DIM = 12`)
`encode_vehicles(vehicles: list[Vehicle], switch_time: float = SWITCH_TIME) -> tuple[list[Vehicle], np.ndarray]`

1. Validates `switch_time` is finite and `>= 0.0` (else `ValueError` naming
   `switch_time`).
2. If `vehicles` is empty, returns `([], np.zeros((0, INPUT_DIM), dtype=np.float32))`.
3. Orders vehicles in FCFS order: `ordered = decode(fcfs(vehicles), vehicles)`.
4. Computes the snapshot time origin `t0 = min(v.arrival_time for v in ordered)`.
   - Shifting every car by `-t0` guarantees **zero train/serve skew** between
     [snapshot_dataset.md](snapshot_dataset.md) (`ready - snapshot_time`),
     [dataset.md](dataset.md) (`t >= 0`), and live `solve_snapshot` (absolute
     simulation clock `t = 200+ s`).
   - Shifting all arrival times by a constant `-t0` shifts every scheduled
     entry/release time by `-t0`, leaves `waiting_time` unchanged, and
     preserves the exact ranking of all passing orders for both objectives.
5. Tracks per-lane rank (`0, 1, 2, ...` in `ordered`) and builds a
   `(N, 12)` `float32` array, one row per vehicle `ordered[i]`:

| Indices | Name | Dim | Definition |
|---|---|---|---|
| `0..3` | lane one-hot | 4 | `[v.lane == x for x in ("L", "R", "U", "D")]` |
| `4..6` | movement one-hot | 3 | `[v.movement == m for m in ("straight", "left", "right")]` |
| `7` | `rel_arrival` | 1 | `v.arrival_time - t0` (s, `>= 0.0`) |
| `8` | `gap_prev` | 1 | `v.arrival_time - ordered[i - 1].arrival_time` (`0.0` for `i == 0`) (s) |
| `9` | `crossing_time` | 1 | `v.crossing_time` (s) |
| `10` | `switch_time` | 1 | `switch_time` (s) |
| `11` | `lane_rank` | 1 | 0-based position of `v` in its own lane queue (`0.0, 1.0, ...`) |

- `CONTINUOUS_START: int = 7`, `CONTINUOUS_DIM: int = 5`, `INPUT_DIM: int = 12`.
- Never modifies `vehicles`.

### Continuous feature scaling (`FeatureScaler`)
Frozen dataclass in `src/aim/seq2seq_data.py` (validated in `__post_init__`,
raising `ValueError` naming the field):
- `mean: tuple[float, ...]` (length `CONTINUOUS_DIM = 5`, every entry finite)
- `std: tuple[float, ...]` (length `CONTINUOUS_DIM = 5`, every entry finite and `> 0`)

Functions:
- `fit_scaler(feature_arrays: Sequence[np.ndarray]) -> FeatureScaler`:
  computes per-column mean and population std over all rows of the **training
  split only** (concatenating columns `7..11`). Any column with `std < 1e-8`
  (e.g. constant `crossing_time` or `switch_time`) sets `std = 1.0` so
  standardized values become `0.0` without division by zero. Raises `ValueError`
  naming `feature_arrays` if no vehicle rows are provided.
- `apply_scaler(features: np.ndarray, scaler: FeatureScaler) -> np.ndarray`:
  returns a copy of `features` (`float32`) with columns `7..11` transformed as
  `(x - mean) / std` and one-hot columns `0..6` untouched. Never mutates
  `features`.

### Target encoding & remaining-counts helper
- `encode_code(code: str) -> np.ndarray`: converts a lane-label code (e.g.
  `"LRRU"`) into a 1D `int64` array `[0, 1, 1, 2]`; raises `ValueError` naming
  `code` on any unknown character.
- `decode_ids(ids: Sequence[int]) -> str`: inverse over `0..3`; raises
  `ValueError` naming `ids` if any index is outside `0..3`.
- `remaining_count_features(vehicles: list[Vehicle], target_ids: Sequence[int]) -> np.ndarray`:
  builds the `(N, 4)` `float32` matrix of normalized remaining lane counts
  before each step `t = 0 .. N - 1`: at step `t`, entry `l` is
  `remaining[l] / N` before emitting `target_ids[t]`. Causal and exact.

## 2. Grouped train / validation / test split
In `src/aim/seq2seq_data.py` (pure Python, no `torch` and no `scikit-learn`):

`split_dataset(df: pd.DataFrame, *, val_ratio: float = 0.15, test_ratio: float = 0.15, group_col: str | None = "seed", seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]`

Prevents data leakage across overlapping snapshots from the same SUMO scenario:
1. Validates:
   - `val_ratio` and `test_ratio` finite, each in `[0.0, 1.0)`, and
     `val_ratio + test_ratio < 1.0`, else `ValueError` naming the parameter;
   - `seed` is an `int` (not `bool`), else `ValueError` naming `seed`;
   - `group_col` is `None` or a column present in `df.columns`, else
     `ValueError` naming `group_col`.
2. If `group_col is not None`:
   - collects unique group values in deterministic sorted order (so the split
     is independent of row order) and shuffles them with
     `rng = random.Random(seed)`;
   - let `G = len(groups)`: computes
     `n_test = max(1, round(G * test_ratio))` if `test_ratio > 0` else `0`,
     `n_val = max(1, round(G * val_ratio))` if `val_ratio > 0` else `0`,
     `n_train = G - n_val - n_test`;
   - if `n_train < 1`, raises `ValueError` naming `df` (too few groups for the
     requested ratios);
   - assigns `test_groups = groups[:n_test]`,
     `val_groups = groups[n_test : n_test + n_val]`,
     `train_groups = groups[n_test + n_val :]`, and slices `df` accordingly
     (resetting index on each returned DataFrame).
3. If `group_col is None`: treats each row index as its own group and applies
   the same deterministic shuffle and split.
4. Target extraction helper
   `extract_examples(df: pd.DataFrame, *, target_col: str = "best_code") -> list[tuple[list[Vehicle], float, str]]`:
   reconstructs `([Vehicle(**v) for v in row["vehicles"]], float(row["switch_time"]), str(row[target_col]))`
   for each row, validating that `row[target_col]` is a valid code for its
   vehicles (`decode`). Raises `ValueError` naming `target_col` if missing or
   invalid.

Why `group_col="seed"` by default:
- On [snapshot_dataset.md](snapshot_dataset.md), all snapshots from the same
  scenario seed (even across `hybrid` and `fcfs` runs) stay in the same split
  -> **zero scenario leakage**.
- On [dataset.md](dataset.md), each synthetic instance already has a unique
  `seed`, so `group_col="seed"` works identically on both dataset types.
- Pass `group_col="run_id"` if a small dataset has few seeds across many
  `arrival_rate`s and run-level grouping is desired instead.

## 3. Model architecture (`Seq2SeqModel`)
In `src/aim/seq2seq.py` (PyTorch):

Designed to train fast on a laptop CPU (~30-60 s for 2,500 snapshots) and run
live inference in `< 3 ms` per snapshot.

### `Seq2SeqConfig`
Frozen dataclass (validated in `__post_init__`, raising `ValueError` naming the
invalid field):

| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `input_dim` | `int` | `INPUT_DIM` (`12`) | per-vehicle feature dimension | `>= 1` |
| `hidden_size` | `int` | `64` | GRU hidden state size (encoder per direction, and decoder) | `>= 8` |
| `embed_dim` | `int` | `16` | decoder input token embedding size | `>= 4` |
| `num_layers` | `int` | `1` | number of stacked GRU layers in encoder and decoder | `>= 1` |
| `dropout` | `float` | `0.1` | dropout on encoder/decoder projections (and between GRU layers if `num_layers > 1`) | finite and in `[0.0, 0.5]` |
| `use_remaining_counts` | `bool` | `True` | concatenate the 4-dim normalized remaining lane counts to decoder input at every step | `bool` |

### Forward architecture (`Seq2SeqModel(nn.Module)`)
1. **Input projection:** `Linear(input_dim, hidden_size)` + `ReLU` + `Dropout`.
2. **Bidirectional GRU encoder:**
   `nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True, dropout=...)`
   packed with `pack_padded_sequence` (using `lengths`, `enforce_sorted=False`)
   and unpacked with `pad_packed_sequence`.
   - Encoder outputs: `enc_out` of shape `[B, N_max, 2 * hidden_size]`.
   - Initial decoder hidden state `h_0` (`[num_layers, B, hidden_size]`): for each
     layer, concatenate final forward and backward hidden states
     (`[B, 2 * hidden_size]`) and pass through `Linear(2 * hidden_size, hidden_size)` + `Tanh`.
3. **Luong general attention** over `enc_out`:
   - `attn_proj = Linear(2 * hidden_size, hidden_size, bias=False)` projects
     encoder keys `K = attn_proj(enc_out)` (`[B, N_max, hidden_size]`).
   - Given decoder top-layer hidden state `s_t` (`[B, hidden_size]`):
     scores `e_t = bmm(K, s_t.unsqueeze(-1)).squeeze(-1) / sqrt(hidden_size)`
     (`[B, N_max]`); padded positions are masked with `-inf`;
     `alpha_t = softmax(e_t, dim=-1)`;
     context `c_t = bmm(alpha_t.unsqueeze(1), enc_out).squeeze(1)`
     (`[B, 2 * hidden_size]`).
4. **Autoregressive GRU decoder** (loop over `t = 0 .. N_max - 1`, no recursion):
   - Token embedding `nn.Embedding(VOCAB_SIZE, embed_dim, padding_idx=PAD_ID)`.
   - Decoder step input dimension:
     `dec_in_dim = embed_dim + (NUM_LANE_CLASSES if use_remaining_counts else 0)`.
   - `nn.GRU(dec_in_dim, hidden_size, num_layers=num_layers, batch_first=True, dropout=...)`.
   - Output head:
     `Linear(hidden_size + 2 * hidden_size, hidden_size)` + `Tanh` + `Dropout`
     + `Linear(hidden_size, NUM_LANE_CLASSES)` producing logits `[B, 4]` over
     `("L", "R", "U", "D")`.

With default settings (`hidden_size=64, embed_dim=16, num_layers=1`), the model
has ~85k parameters.

### `forward` (training / batched teacher forcing)
`forward(self, src_features: Tensor, src_lengths: Tensor, tgt_ids: Tensor, rem_counts: Tensor | None = None, teacher_forcing_ratio: float = 1.0, rng: random.Random | None = None) -> Tensor`
- Runs the encoder once, then loops `t = 0 .. T - 1` (`T = tgt_ids.size(1)`).
- At `t = 0`, previous token is `BOS_ID`; at `t > 0`, uses ground-truth
  `tgt_ids[:, t - 1]` with probability `teacher_forcing_ratio`, otherwise the
  model's own `argmax` prediction from step `t - 1`.
- When `use_remaining_counts=True` and `teacher_forcing_ratio == 1.0`, uses
  precomputed `rem_counts[:, t, :]`; when using a predicted token, updates the
  step's remaining counts dynamically from the emitted token (clamped `>= 0`).
- Returns logits of shape `[B, T, 4]`.

## 4. Decoding and inference (`decode_greedy`, `Seq2SeqPredictor`)
In `src/aim/seq2seq.py`:

### `decode_greedy`
`decode_greedy(model: Seq2SeqModel, vehicles: list[Vehicle], scaler: FeatureScaler, switch_time: float = SWITCH_TIME, *, constrained: bool = True, device: str = "cpu") -> str`

1. If `vehicles` is empty, returns `""`.
2. Calls `ordered, raw = encode_vehicles(vehicles, switch_time)` and
   `scaled = apply_scaler(raw, scaler)`.
3. Runs `model.eval()` inside `torch.no_grad()`, encodes `scaled` once
   (batch size 1, length `N = len(ordered)`).
4. Initializes `remaining = [count(lane) for lane in ID_TO_LANE]`,
   `prev_token = BOS_ID`, `out_ids = []`.
5. Loop `t = 0 .. N - 1`:
   - builds decoder input from `prev_token` and (if `use_remaining_counts`)
     `[r / N for r in remaining]`;
   - computes step logits `logits` of shape `[4]`;
   - if `constrained` is `True`: for each `lane_id` in `0..3`, if
     `remaining[lane_id] == 0`, sets `logits[lane_id] = -inf`;
   - picks `chosen = int(torch.argmax(logits).item())`;
   - appends `chosen` to `out_ids`, sets `prev_token = chosen`, and decrements
     `remaining[chosen] = max(0, remaining[chosen] - 1)`.
6. Returns `decode_ids(out_ids)`.

Properties of `decode_greedy`:
- With `constrained=True` (default): **100% guaranteed** to return a valid code
  for `vehicles` (`decode(code, vehicles)` always succeeds), because at every
  step `t < N` at least one lane has `remaining[l] > 0` and each lane is chosen
  exactly `count(lane)` times.
- With `constrained=False` (diagnostic mode for [seq2seq_eval.md](seq2seq_eval.md)): always
  returns a length-`N` string over `LANES`, which may violate lane counts and
  lets [seq2seq_eval.md](seq2seq_eval.md) measure raw validity rate.
- Deterministic for a given model checkpoint and input vehicles.

### `Seq2SeqPredictor`
Callable wrapper class in `src/aim/seq2seq.py` matching the controller's
interface `(ready: list[Vehicle], switch_time: float) -> str`:
- Stores `model`, `scaler`, `model_id: str`, `constrained: bool = True`,
  `device: str = "cpu"`.
- `__call__(self, vehicles: list[Vehicle], switch_time: float) -> str` delegates
  to `decode_greedy(self.model, vehicles, self.scaler, switch_time, constrained=self.constrained, device=self.device)`.
- Also exposes `predict_with_mode(vehicles: list[Vehicle], switch_time: float, *, constrained: bool) -> str`
  for [seq2seq_eval.md](seq2seq_eval.md).

## 5. Training and checkpoint persistence (lightweight MLOps)
In `src/aim/seq2seq.py`:

### `TrainConfig`
Frozen dataclass (validated in `__post_init__`, raising `ValueError` naming the
invalid field):

| Field | Type | Default | Meaning | Rule |
|---|---|---|---|---|
| `epochs` | `int` | `40` | maximum training epochs | `>= 1` |
| `batch_size` | `int` | `64` | mini-batch size | `>= 1` |
| `lr` | `float` | `1e-3` | AdamW learning rate | finite and `> 0` |
| `weight_decay` | `float` | `1e-4` | AdamW weight decay | finite and `>= 0` |
| `grad_clip` | `float` | `1.0` | max L2 gradient norm (`0.0` disables clipping) | finite and `>= 0` |
| `patience` | `int \| None` | `8` | early stopping epochs without validation loss improvement (`None` = off) | `None` or `>= 1` |
| `teacher_forcing_ratio` | `float` | `1.0` | teacher forcing probability during training | finite and in `[0.0, 1.0]` |
| `val_ratio` | `float` | `0.15` | fraction of groups for validation | finite and in `(0.0, 1.0)` |
| `test_ratio` | `float` | `0.15` | fraction of groups for held-out test | finite and in `[0.0, 1.0)` |
| `group_col` | `str \| None` | `"seed"` | grouping column for `split_dataset` | `None` or non-empty `str` |
| `target_col` | `str` | `"best_code"` | dataset target column | non-empty `str` |
| `seed` | `int` | `0` | controls split, weight init, batch shuffling and teacher forcing | `int` |
| `device` | `str` | `"cpu"` | PyTorch device (`"cpu"` default; `"cuda"` optional if available) | non-empty `str` |

Additional validation: `val_ratio + test_ratio < 1.0`.

### `TrainResult`
Frozen dataclass:
- `model: Seq2SeqModel` (loaded with the best validation checkpoint weights)
- `config: Seq2SeqConfig`
- `scaler: FeatureScaler`
- `best_epoch: int` (1-based)
- `best_val_loss: float`
- `val_token_accuracy: float` (token accuracy on validation split at `best_epoch`)
- `val_exact_match: float` (constrained greedy exact-match rate vs `target_col` on validation split at `best_epoch`)
- `history: list[dict[str, float | int]]` (one dict per completed epoch: `epoch`, `train_loss`, `val_loss`, `val_token_accuracy`, `val_exact_match`)
- `split_sizes: dict[str, int]` (`{"train": ..., "val": ..., "test": ...}`)
- `train_time_s: float`

### `train_seq2seq`
`train_seq2seq(df: pd.DataFrame, model_config: Seq2SeqConfig | None = None, train_config: TrainConfig | None = None) -> TrainResult`

Steps:
1. Seeds `random.Random(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)`.
2. Splits `df` with `split_dataset(df, val_ratio=..., test_ratio=..., group_col=..., seed=...)`.
3. Extracts `(vehicles, switch_time, target_code)` for train and val via
   `extract_examples`.
4. Encodes all train examples with `encode_vehicles` and fits `scaler = fit_scaler(...)`
   on **train only**.
5. Instantiates `Seq2SeqModel(model_config)` and `torch.optim.AdamW(model.parameters(), lr=..., weight_decay=...)`.
6. Loss: `nn.CrossEntropyLoss(ignore_index=PAD_ID)` over flattened `[B * T, 4]`
   logits and `[B * T]` targets.
7. Each epoch `1 .. epochs`:
   - shuffles train batches with the local `rng`; pads sequences in each batch
     to batch max length `T_batch` (input padded with `0.0`, targets padded
     with `PAD_ID`);
   - runs forward, backward, optional `clip_grad_norm_`, optimizer step;
   - evaluates on validation split (`val_loss` via teacher-forced loss,
     `val_token_accuracy` over non-pad tokens, and `val_exact_match` via
     `decode_greedy(..., constrained=True)`);
   - if `val_loss < best_val_loss - 1e-6`, saves a deep copy of
     `model.state_dict()` as `best_state` and resets stagnation counter; else
     increments stagnation counter and stops early once `patience` is reached.
8. Restores `best_state` into `model` and returns `TrainResult(...)`.

### Checkpoint format (`models/<model_name>/`)
Two persistence functions in `src/aim/seq2seq.py`:

`save_seq2seq_model(model_dir: str | Path, result: TrainResult, *, metadata: dict[str, Any] | None = None) -> dict[str, Path]`
Writes three files inside `model_dir` (creating it if needed, overwriting cleanly):
- `weights.pt`: `torch.save(result.model.state_dict(), path)` (pure tensor
  state dict, no pickled Python objects);
- `config.json`: JSON with `schema_version` (`1`), `arch` (`"gru_attn"`),
  `model_config` (`asdict(result.config)`), `scaler` (`{"mean": ..., "std": ...}`),
  and optional `metadata` (`two_way`, `objective`, `switch_time`, `dataset_path`);
- `metrics.json`: JSON with `best_epoch`, `best_val_loss`,
  `val_token_accuracy`, `val_exact_match`, `split_sizes`, `train_time_s`,
  `history`, `train_config`, and `created_at` (ISO-8601 UTC).

`load_seq2seq_predictor(model_path: str | Path, *, constrained: bool = True, device: str = "cpu") -> Seq2SeqPredictor`
- Accepts a checkpoint directory `models/<model_name>/` or its `weights.pt`
  file (resolving `model_dir = path.parent` when `path.is_file()` or
  `path.suffix == ".pt"`, else `model_dir = path`); raises `FileNotFoundError`
  if `config.json` or `weights.pt` is missing, and `ValueError` if
  `schema_version != 1`.
- Rebuilds `Seq2SeqConfig`, `FeatureScaler`, and `Seq2SeqModel`, loads weights
  with `torch.load(weights_path, map_location=device, weights_only=True)`, sets
  `model.eval()`, and returns
  `Seq2SeqPredictor(model=..., scaler=..., model_id=model_dir.name, constrained=constrained, device=device)`.
  In particular, both `models/v1` and `models/v1/weights.pt` produce
  `predictor.model_id == "v1"`.

## 6. Training CLI (`scripts/train_seq2seq.py`)
`main(argv: Sequence[str] | None = None) -> int`:
- `--dataset` (required `Path`): labelled JSONL from
  [snapshot_dataset.md](snapshot_dataset.md) or [dataset.md](dataset.md);
- `--out` (required `Path`, e.g. `models/two_way_gru64_v1`): output checkpoint
  directory;
- `--hidden-size` (default `64`), `--embed-dim` (default `16`),
  `--num-layers` (default `1`), `--dropout` (default `0.1`),
  `--no-remaining-counts` (`action="store_true"`);
- `--epochs` (default `40`), `--batch-size` (default `64`),
  `--lr` (default `1e-3`), `--patience` (default `8`),
  `--teacher-forcing` (default `1.0`), `--val-ratio` (default `0.15`),
  `--test-ratio` (default `0.15`), `--group-col` (default `"seed"`; `"none"`
  passes `None`), `--target-col` (default `"best_code"`), `--seed` (default `0`),
  `--device` (default `"cpu"`).

Loads the dataset with `aim.dataset.load_dataset`, runs `train_seq2seq`, saves
the checkpoint with `save_seq2seq_model` (storing `dataset_path`, `two_way`,
`objective`, `switch_time` inferred from the DataFrame in `config.json`
`metadata`), prints a concise summary (`best_epoch`, `best_val_loss`,
`val_token_accuracy`, `val_exact_match`, `train_time_s`, `out`), and returns `0`.

## 7. Live controller and runner integration
Updates to [controller.md](controller.md) and [run.md](run.md) (no `torch`
import in `controller.py` or top-level `runner.py`):

- **`src/aim/controller.py`:**
  - `Seq2SeqPredictorFn = Callable[[list[Vehicle], float], str]`
  - `METHODS = ("fcfs", "ga", "hybrid", "seq2seq")`
  - `SOLVERS = ("fcfs", "ga", "brute_force", "seq2seq")`
  - `ControllerConfig` gains two optional fields at the end:
    - `seq2seq_predictor: Seq2SeqPredictorFn | None = None`: required
      (callable) when `method == "seq2seq"`, else `ValueError` naming
      `seq2seq_predictor`; never serialized into `RunResult` or `run.json`;
    - `seq2seq_model_id: str | None = None`: metadata string copied into
      `RunResult` and `run.json` (must be `None` or non-empty `str` without `/`
      or `\`, else `ValueError` naming `seq2seq_model_id`).
  - `RunResult` gains `seq2seq_model_id: str | None = None` (default `None`,
    preserving compatibility with `run_baseline` and existing callers). Only
    `seq2seq_model_id` is serialized into `run.json` (`"seq2seq_model_id"`),
    never the callable `seq2seq_predictor`.
  - In `solve_snapshot`:
    - when `config.method == "seq2seq"`: `solver = "seq2seq"`;
    - on empty `vehicles`, returns `("", "seq2seq", [], 0.0)`;
    - inside the `perf_counter()` timer, calls
      `code = config.seq2seq_predictor(effective_ready, config.switch_time)` and
      validates by attempting `order = decode(code, effective_ready)`;
    - if `decode` raises `ValueError` (only possible with an unconstrained or
      buggy custom predictor), logs a warning via `logging` and falls back
      **identically to the `"fcfs"` branch of `solve_snapshot`**:
      `solver = "fcfs"`, `code = fcfs(vehicles)` (on original `vehicles`), and
      `order = decode(code, effective_ready)` so live SUMO control never
      crashes.
  - The safety interlock (step 7) and `ready_vehicles` are **unchanged**:
    Seq2Seq runs with the exact same zero-collision guarantee as FCFS/GA/hybrid.
- **`src/aim/runner.py` and `scripts/run_sumo.py`:**
  - `CONTROLLER_METHODS = ("fcfs", "ga", "hybrid", "seq2seq")`,
    `RUN_METHODS = (*CONTROLLER_METHODS, "traffic_lights")`.
  - `make_run_id` accepts an optional `model_id: str | None = None` (used only
    when `method == "seq2seq"`):
    `f"{prefix}seq2seq-{model_id}-r{arrival_rate}-n{n_cars}-ct{crossing_time:g}-st{switch_time:g}-s{seed}"`,
    leaving all existing `run_id`s unchanged.
  - `run_one(...)` gains `model_path: str | Path | None = None`:
    - required when `method == "seq2seq"`, forbidden (`ValueError` naming
      `model_path`) when `method != "seq2seq"`;
    - lazily imports `load_seq2seq_predictor` from `aim.seq2seq` only when
      `method == "seq2seq"` and loads `predictor = load_seq2seq_predictor(model_path)`;
    - uses `model_id = predictor.model_id` (not `Path(model_path).name`) for
      both `make_run_id(..., model_id=predictor.model_id)` and
      `ControllerConfig(..., seq2seq_predictor=predictor, seq2seq_model_id=predictor.model_id)`,
      so passing either `models/v1` or `models/v1/weights.pt` produces `"v1"`
      in `run_id` and `run.json`.
  - `scripts/run_sumo.py` adds `--model-path` (forwarded to `run_one`).

## 8. Worked example (Stage 2)
Using the 4-car snapshot of [snapshot_dataset.md](snapshot_dataset.md#8-worked-example-stage-2)
at `t = 20.0`, `switch_time = 1.0`:
`R1` (`R straight`, `ready=20.2`), `L2` (`L straight`, `ready=21.0`),
`U1` (`U straight`, `ready=22.0`), `R2` (`R straight`, `ready=22.5`), all
`crossing_time=2.0`.

1. `encode_vehicles(ready, switch_time=1.0)` orders `[R1, L2, U1, R2]`,
   sets `t0 = 20.2`, and produces the `(4, 12)` array:

| Step | Car | Lane one-hot (`L,R,U,D`) | Move one-hot (`S,L,R`) | `rel_arrival` | `gap_prev` | `crossing_time` | `switch_time` | `lane_rank` |
|---|---|---|---|---|---|---|---|---|
| 0 | `R1` | `0, 1, 0, 0` | `1, 0, 0` | `0.0` | `0.0` | `2.0` | `1.0` | `0.0` |
| 1 | `L2` | `1, 0, 0, 0` | `1, 0, 0` | `0.8` | `0.8` | `2.0` | `1.0` | `0.0` |
| 2 | `U1` | `0, 0, 1, 0` | `1, 0, 0` | `1.8` | `1.0` | `2.0` | `1.0` | `0.0` |
| 3 | `R2` | `0, 1, 0, 0` | `1, 0, 0` | `2.3` | `0.5` | `2.0` | `1.0` | `1.0` |

Passing the shifted vehicles `[0.2, 1.0, 2.0, 2.5]` from `snapshot_dataset.md`
gives `t0 = 0.2` and the **exact same** `(4, 12)` matrix.

2. Target `"LRRU"` encodes to `[0, 1, 1, 2]`, with decoder input tokens
   `[4 (<BOS>), 0, 1, 1]` and remaining-count vectors:
   - step 0: `[0.25, 0.50, 0.25, 0.00]`
   - step 1: `[0.00, 0.50, 0.25, 0.00]`
   - step 2: `[0.00, 0.25, 0.25, 0.00]`
   - step 3: `[0.00, 0.00, 0.25, 0.00]`

3. Constrained decoding: at step 1, `remaining = [0, 2, 1, 0]`. Even if raw
   logits favor `L` (`[3.0, 2.0, 1.0, -1.0]`), masking sets `L` and `D` to
   `-inf` (`[-inf, 2.0, 1.0, -inf]`), selecting `"R"` and guaranteeing a valid
   output code.

## 9. Properties (useful for tests)
Without PyTorch (`tests/test_seq2seq_data.py`, `tests/test_controller.py`,
`tests/test_runner.py`):
- `encode_vehicles` is invariant to adding any constant `+C` to all arrival
  times (zero train/serve skew) and never mutates `vehicles`.
- `fit_scaler` handles zero-variance columns without `NaN`/`inf`; `apply_scaler`
  leaves one-hot columns `0..6` strictly unchanged.
- `split_dataset` with `group_col="seed"` has zero group overlap across train,
  val and test, is deterministic for a fixed `seed`, and preserves all rows
  (`len(train) + len(val) + len(test) == len(df)`).
- Importing `aim.controller` or `aim.runner` never attempts to import `torch`
  (verified with a `MetaPathFinder` import blocker, like the existing `traci`
  import blocker in `tests/test_controller.py`).
- `solve_snapshot` and `run_controller` work with `method="seq2seq"` and a fake
  `seq2seq_predictor` callable; an invalid code from a custom predictor falls
  back identically to the `"fcfs"` branch (`code == fcfs(vehicles)`,
  `solver == "fcfs"`, decoded on `ready`) with a warning, and `run.json`
  serializes `seq2seq_model_id` without serializing `seq2seq_predictor`.
- `run_one("seq2seq", ..., model_path=...)` uses `predictor.model_id` for both
  `run_id` and `seq2seq_model_id` (so `models/v1/weights.pt` yields `"v1"`).

With PyTorch (`tests/test_seq2seq.py`, `tests/test_train_seq2seq_script.py`):
- `decode_greedy(..., constrained=True)` returns a valid code
  (`decode(code, vehicles)` succeeds) for every valid Stage-1 and Stage-2
  snapshot, even with randomly initialized weights.
- `decode_greedy` returns `""` on an empty vehicle list and is deterministic.
- `train_seq2seq` on a tiny synthetic dataset (e.g. 24 snapshots, 3 epochs)
  completes on CPU in `< 5 s`, returns a valid `TrainResult`, and
  `save_seq2seq_model` -> `load_seq2seq_predictor` reproduces identical
  predictions bit-for-bit (both from `model_dir` and `model_dir / "weights.pt"`).
- `run_one("seq2seq", ..., model_path=...)` in a `@pytest.mark.sumo` test on a
  small 20-car two-way scenario finishes with `collisions == 0`,
  `teleports == 0`, and `"method": "seq2seq"` + `"seq2seq_model_id"` in
  `run.json`.

## 10. Storage and dependencies
- Checkpoints go to `models/<model_name>/` (`models/` added to `.gitignore`).
- New dependency: `torch` added to `requirements.txt` (CPU build is sufficient;
  no `scikit-learn` required).
- `src/aim/seq2seq_data.py`, `src/aim/controller.py`, and top-level
  `src/aim/runner.py` remain importable without `torch`.

## 11. Suggested tickets
1. **Seq2Seq data encoding & grouped split:** `encode_vehicles`,
   `FeatureScaler`, `fit_scaler`, `apply_scaler`, `encode_code`, `decode_ids`,
   `remaining_count_features`, `split_dataset`, `extract_examples`.
   Files: `src/aim/seq2seq_data.py`, `tests/test_seq2seq_data.py`.
   Spec: `specs/seq2seq.md#1-vocabulary-and-feature-representation`,
   `#2-grouped-train--validation--test-split`.
   Runs without PyTorch or SUMO.
2. **PyTorch Seq2Seq model, decoding & training:** `Seq2SeqConfig`,
   `Seq2SeqModel`, `decode_greedy`, `Seq2SeqPredictor`, `TrainConfig`,
   `TrainResult`, `train_seq2seq`, `save_seq2seq_model`,
   `load_seq2seq_predictor`, plus `torch` in `requirements.txt` and `models/`
   in `.gitignore`.
   Files: `src/aim/seq2seq.py`, `tests/test_seq2seq.py` (plus `requirements.txt`
   and `.gitignore` prep).
   Spec: `specs/seq2seq.md#3-model-architecture-seq2seqmodel` through
   `#5-training-and-checkpoint-persistence-lightweight-mlops`.
   Depends on: ticket 1.
3. **Training CLI:** `scripts/train_seq2seq.py` and unit tests.
   Files: `scripts/train_seq2seq.py`, `tests/test_train_seq2seq_script.py`.
   Spec: `specs/seq2seq.md#6-training-cli-scriptstrain_seq2seqpy`.
   Depends on: ticket 2.
4a. **Live `"seq2seq"` controller integration:** `"seq2seq"` in `METHODS` and
    `SOLVERS`, `Seq2SeqPredictorFn`, `ControllerConfig.seq2seq_predictor`,
    `ControllerConfig.seq2seq_model_id`, `RunResult.seq2seq_model_id`,
    `solve_snapshot` branch + FCFS fallback, `"seq2seq_model_id"` in
    `run.json`, and no-`torch`-import guarantee.
    Files: `src/aim/controller.py`, `tests/test_controller.py`.
    Spec: `specs/seq2seq.md#7-live-controller-and-runner-integration`,
    [controller.md](controller.md).
    Runs without PyTorch or SUMO.
4b. **Live `"seq2seq"` runner & CLI integration:** `"seq2seq"` in
    `CONTROLLER_METHODS` / `RUN_METHODS`, `model_id` in `make_run_id`,
    `model_path` & lazy `load_seq2seq_predictor` in `run_one` (using
    `predictor.model_id`), `--model-path` in `scripts/run_sumo.py`, and unit +
    `@pytest.mark.sumo` tests.
    Files: `src/aim/runner.py`, `scripts/run_sumo.py`, `tests/test_runner.py`.
    Spec: `specs/seq2seq.md#7-live-controller-and-runner-integration`,
    [run.md](run.md).
    Depends on: tickets 2 and 4a.

## 12. Not in this spec
- Offline test-set evaluation (exact match, constrained vs unconstrained valid
  code rate, fitness gap vs GA/brute force, inference latency distribution) and
  SUMO comparison against FCFS/GA/hybrid/traffic lights:
  [seq2seq_eval.md](seq2seq_eval.md).
- Beam search decoding or reinforcement learning fine-tuning: optional future
  extensions if greedy constrained decoding leaves a significant fitness gap.
- Stage-3 multi-intersection Seq2Seq: later phase.
