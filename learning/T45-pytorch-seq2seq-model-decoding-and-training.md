# T45 - PyTorch Seq2Seq model, decoding and training (#84)

## 1. Description

`src/aim/seq2seq.py` is a neural network that reads the waiting cars and writes a passing order, one lane label at a time ("Seq2Seq" means a sequence goes in and a sequence comes out). It learns by copying the codes of a labelled dataset (column `best_code`). The file holds the model, the decoding (`decode_greedy`), the training loop (`train_seq2seq`) and the save and load functions. The project needs it because the Seq2Seq method is mandatory, next to FCFS and the GA. **It has not been trained on the real dataset yet, so we cannot say that it does better than FCFS or the GA.**

## 2. Call flow

Training:

```mermaid
sequenceDiagram
    participant T as train_seq2seq
    participant D as seq2seq_data
    participant E as _run_epoch
    participant M as Seq2SeqModel.forward
    participant G as decode_greedy
    T->>D: split_dataset(df)
    D-->>T: train, val, test
    T->>D: fit_scaler(train cars only)
    D-->>T: scaler
    loop each epoch
        T->>E: train examples, with optimizer
        E->>M: features, lengths, targets, counts
        M-->>E: logits [B, T, 4]
        E-->>T: train_loss (weights changed)
        T->>E: val examples, no optimizer
        E-->>T: val_loss, token accuracy
        T->>G: each val snapshot
        G-->>T: code (for exact match)
        alt val_loss dropped by more than 1e-6
            T->>T: copy the weights as best_state
        else no progress for "patience" epochs
            T->>T: break
        end
    end
    T-->>T: reload best_state, return TrainResult
```

Using the model:

```mermaid
sequenceDiagram
    participant C as caller
    participant G as decode_greedy
    participant D as seq2seq_data
    participant E as model.encode
    participant S as model.decode_step
    C->>G: vehicles, scaler, switch_time
    alt no vehicles
        G-->>C: ""
    else
        G->>D: encode_vehicles, apply_scaler
        D-->>G: features [N, 12]
        G->>E: features (once)
        E-->>G: memory (one summary per car), first state
        loop N steps, one per car
            G->>S: previous lane, cars left, memory, state
            S-->>G: 4 scores, new state
            G->>G: constrained: empty lanes get -inf, take the best
        end
        G-->>C: code, e.g. "LRUR"
    end
```

## 3. Simulation

Four cars whose FCFS code is `LRRU`. The network is tiny (hidden size 16, embedding size 4) so that everything can be printed. The default is 64 and 16. No file from `data/` is needed.

### Script

File: `learning/scratch/issue-84.py` (not committed, the folder is git-ignored). Run it from the repository root:

```
python learning/scratch/issue-84.py
```

```python
"""Walkthrough script for #84: the Seq2Seq model on 4 cars, then a tiny training."""

import dataclasses
import tempfile
from pathlib import Path

import pandas as pd
import torch

from aim.fcfs import fcfs
from aim.generator import generate_batch
from aim.model import Vehicle
from aim.seq2seq import (
    Seq2SeqConfig,
    Seq2SeqModel,
    TrainConfig,
    decode_greedy,
    load_seq2seq_predictor,
    save_seq2seq_model,
    train_seq2seq,
)
from aim.seq2seq_data import (
    FeatureScaler,
    apply_scaler,
    encode_code,
    encode_vehicles,
    remaining_count_features,
)

torch.set_num_threads(2)


def show(values: torch.Tensor) -> str:
    """Numbers with 2 decimals."""
    return " ".join(f"{x:5.2f}" for x in values.tolist())


def car(car_id: str, move: str, arrival: float) -> Vehicle:
    """A car that needs 2 s to cross; its lane is the first letter of its ID."""
    return Vehicle(car_id, car_id[0], move, arrival, 2.0)


cars = [car("L1", "straight", 0), car("R1", "left", 1), car("R2", "right", 2), car("U1", "left", 3)]
scaler = FeatureScaler(mean=(1.5, 1.0, 2.0, 1.0, 0.0), std=(1.0, 1.0, 1.0, 1.0, 1.0))
torch.manual_seed(0)
model = Seq2SeqModel(Seq2SeqConfig(hidden_size=16, embed_dim=4)).eval()
ordered, raw = encode_vehicles(cars, 1.0)
features = torch.from_numpy(apply_scaler(raw, scaler)).unsqueeze(0)
lengths = torch.tensor([4])

print("1. INPUT: one row per car, in FCFS order:", fcfs(cars))
print("   L R U D | straight left right | arrival gap crossing switch rank")
for vehicle, row in zip(ordered, raw.astype(int).tolist(), strict=True):
    print(f"   {row[:4]} {row[4:7]} {row[7:]}  {vehicle.id}")

print("\n2. ENCODER: move U1 from 3 s to 9 s, what changes in the summary of L1?")
late = cars[:3] + [car("U1", "left", 9)]
late_features = torch.from_numpy(apply_scaler(encode_vehicles(late, 1.0)[1], scaler))
with torch.no_grad():
    memory, hidden = model.encode(features, lengths)
    late_memory, _ = model.encode(late_features.unsqueeze(0), lengths)
change = (late_memory[0][0, 0] - memory[0][0, 0]).abs()
print(f"   encoder output: {tuple(memory[0].shape)} (snapshots, cars, 2 x 16)")
print(f"   forward half changes by  {change[:16].max():.3f}")
print(f"   backward half changes by {change[16:].max():.3f}")


def trace(model: Seq2SeqModel, scaler: FeatureScaler) -> str:
    """The loop of decode_greedy on the 4 cars, printing what happens at each step."""
    x = torch.from_numpy(apply_scaler(raw, scaler)).unsqueeze(0)
    remaining, previous, code = [1, 2, 1, 0], 4, ""  # cars left in L R U D; 4 = start
    with torch.no_grad():
        memory, hidden = model.encode(x, lengths)
        for step in range(4):
            counts = torch.tensor([[n / 4 for n in remaining]])
            logits, hidden = model.decode_step(torch.tensor([previous]), counts, memory, hidden)
            # The same attention formula as inside decode_step, to print the weights
            weights = torch.softmax(memory[1][0] @ hidden[-1, 0] / 4.0, dim=0)  # sqrt(16)
            blocked = logits[0].clone()
            blocked[torch.tensor([n == 0 for n in remaining])] = -torch.inf
            previous = int(blocked.argmax())
            print(f"   step {step}: cars left {remaining}")
            print(f"      attention on L1 R1 R2 U1: {show(weights)}")
            print(f"      scores L R U D:           {show(logits[0])}")
            print(f"      after blocking:           {show(blocked)}  -> {'LRUD'[previous]}")
            remaining[previous] -= 1
            code += "LRUD"[previous]
    return code


print("\n3. DECODER, untrained model: one lane per step")
print(f"   traced code                      {trace(model, scaler)}")
free = decode_greedy(model, cars, scaler, 1.0, constrained=False)
print(f"   decode_greedy, constrained       {decode_greedy(model, cars, scaler, 1.0)}")
print(f"   decode_greedy, constrained=False {free}")

print("\n4. TEACHER FORCING: what the decoder is given while learning 'LRRU'")
target = torch.from_numpy(encode_code("LRRU")).unsqueeze(0)
rem = torch.from_numpy(remaining_count_features(cars, encode_code("LRRU"))).unsqueeze(0)
real_step = model.decode_step
seen: list[str] = []


def spy(prev_ids, rem_counts, memory, hidden):
    """Note the inputs of a step, then run the real step."""
    token = ["L", "R", "U", "D", "start"][int(prev_ids)]
    seen.append(f"previous={token:5s} cars left={(rem_counts[0] * 4).int().tolist()}")
    return real_step(prev_ids, rem_counts, memory, hidden)


model.decode_step = spy
for ratio in (1.0, 0.0):
    seen.clear()
    with torch.no_grad():
        out = model(features, lengths, target, rem, teacher_forcing_ratio=ratio)
    print(f"   ratio {ratio}, logits {tuple(out.shape)}")
    for step, line in enumerate(seen):
        print(f"      step {step}: {line}")

print("\n5. TRAINING: 200 random two-way snapshots of 4 cars, labelled with FCFS (not the GA)")
batches = [generate_batch(4, seed=seed, two_way=True) for seed in range(200)]
df = pd.DataFrame(
    {
        "seed": range(200),
        "switch_time": 1.0,
        "vehicles": [[dataclasses.asdict(v) for v in batch] for batch in batches],
        "best_code": [fcfs(batch) for batch in batches],
    }
)
result = train_seq2seq(
    df,
    Seq2SeqConfig(hidden_size=16, embed_dim=4),
    TrainConfig(epochs=60, batch_size=16, lr=0.05, patience=5),
)
print(f"   split sizes {result.split_sizes}")
print("   epoch  train_loss  val_loss  token_acc  exact_match")
for row in result.history:
    print(
        f"   {row['epoch']:5d}  {row['train_loss']:10.4f}  {row['val_loss']:8.4f}"
        f"  {row['val_token_accuracy']:9.2f}  {row['val_exact_match']:11.2f}"
    )
print(f"   epochs run {len(result.history)} of 60, best epoch {result.best_epoch}")

print("\n6. SAME 4 CARS, trained model")
print(f"   traced code {trace(result.model, result.scaler)}")

print("\n7. SAVE and LOAD")
print(f"   scaler mean {[round(x, 2) for x in result.scaler.mean]}")
print(f"   scaler std  {[round(x, 2) for x in result.scaler.std]}")
with tempfile.TemporaryDirectory() as tmp:
    paths = save_seq2seq_model(Path(tmp) / "demo", result)
    print(f"   files {sorted(path.name for path in paths.values())}")
    predictor = load_seq2seq_predictor(Path(tmp) / "demo")
    print(f"   model_id {predictor.model_id}")
    print(
        f"   trained model before saving: {decode_greedy(result.model, cars, result.scaler, 1.0)}"
    )
    print(f"   loaded predictor:            {predictor(cars, 1.0)}")

default = Seq2SeqModel(Seq2SeqConfig())
print(f"\nParameters with the default settings: {sum(p.numel() for p in default.parameters()):,}")
```

### Output

```
1. INPUT: one row per car, in FCFS order: LRRU
   L R U D | straight left right | arrival gap crossing switch rank
   [1, 0, 0, 0] [1, 0, 0] [0, 0, 2, 1, 0]  L1
   [0, 1, 0, 0] [0, 1, 0] [1, 1, 2, 1, 0]  R1
   [0, 1, 0, 0] [0, 0, 1] [2, 1, 2, 1, 1]  R2
   [0, 0, 1, 0] [0, 1, 0] [3, 1, 2, 1, 0]  U1

2. ENCODER: move U1 from 3 s to 9 s, what changes in the summary of L1?
   encoder output: (1, 4, 32) (snapshots, cars, 2 x 16)
   forward half changes by  0.000
   backward half changes by 0.127

3. DECODER, untrained model: one lane per step
   step 0: cars left [1, 2, 1, 0]
      attention on L1 R1 R2 U1:  0.25  0.25  0.25  0.25
      scores L R U D:           -0.14 -0.05  0.17  0.04
      after blocking:           -0.14 -0.05  0.17  -inf  -> U
   step 1: cars left [1, 2, 0, 0]
      attention on L1 R1 R2 U1:  0.25  0.25  0.25  0.25
      scores L R U D:           -0.13 -0.06  0.18  0.04
      after blocking:           -0.13 -0.06  -inf  -inf  -> R
   step 2: cars left [1, 1, 0, 0]
      attention on L1 R1 R2 U1:  0.25  0.25  0.25  0.26
      scores L R U D:           -0.13 -0.05  0.19  0.06
      after blocking:           -0.13 -0.05  -inf  -inf  -> R
   step 3: cars left [1, 0, 0, 0]
      attention on L1 R1 R2 U1:  0.24  0.25  0.25  0.26
      scores L R U D:           -0.13 -0.04  0.19  0.07
      after blocking:           -0.13  -inf  -inf  -inf  -> L
   traced code                      URRL
   decode_greedy, constrained       URRL
   decode_greedy, constrained=False UUUU

4. TEACHER FORCING: what the decoder is given while learning 'LRRU'
   ratio 1.0, logits (1, 4, 4)
      step 0: previous=start cars left=[1, 2, 1, 0]
      step 1: previous=L     cars left=[0, 2, 1, 0]
      step 2: previous=R     cars left=[0, 1, 1, 0]
      step 3: previous=R     cars left=[0, 0, 1, 0]
   ratio 0.0, logits (1, 4, 4)
      step 0: previous=start cars left=[1, 2, 1, 0]
      step 1: previous=U     cars left=[1, 2, 0, 0]
      step 2: previous=U     cars left=[1, 2, 0, 0]
      step 3: previous=U     cars left=[1, 2, 0, 0]

5. TRAINING: 200 random two-way snapshots of 4 cars, labelled with FCFS (not the GA)
   split sizes {'train': 140, 'val': 30, 'test': 30}
   epoch  train_loss  val_loss  token_acc  exact_match
       1      1.3592    1.2667       0.35         0.10
       2      0.9214    0.9104       0.63         0.17
       3      0.5588    0.4787       0.83         0.40
       4      0.3625    0.3118       0.88         0.53
       5      0.2865    0.2986       0.88         0.53
       6      0.1994    0.2528       0.91         0.70
       7      0.2541    0.2271       0.93         0.80
       8      0.1384    0.1579       0.96         0.83
       9      0.1686    0.2234       0.93         0.77
      10      0.1806    0.1609       0.94         0.77
      11      0.1578    0.2423       0.90         0.67
      12      0.1303    0.2135       0.94         0.77
      13      0.1252    0.3124       0.93         0.70
   epochs run 13 of 60, best epoch 8

6. SAME 4 CARS, trained model
   step 0: cars left [1, 2, 1, 0]
      attention on L1 R1 R2 U1:  0.76  0.11  0.10  0.03
      scores L R U D:            5.26 -3.14 -2.98 -1.24
      after blocking:            5.26 -3.14 -2.98  -inf  -> L
   step 1: cars left [0, 2, 1, 0]
      attention on L1 R1 R2 U1:  0.07  0.57  0.30  0.06
      scores L R U D:           -3.60  6.59 -0.22 -1.36
      after blocking:            -inf  6.59 -0.22  -inf  -> R
   step 2: cars left [0, 1, 1, 0]
      attention on L1 R1 R2 U1:  0.21  0.37  0.24  0.19
      scores L R U D:           -1.16  2.73  2.91 -3.90
      after blocking:            -inf  2.73  2.91  -inf  -> U
   step 3: cars left [0, 1, 0, 0]
      attention on L1 R1 R2 U1:  0.06  0.45  0.42  0.08
      scores L R U D:           -2.22  5.50 -1.91 -1.14
      after blocking:            -inf  5.50  -inf  -inf  -> R
   traced code LRUR

7. SAVE and LOAD
   scaler mean [1.89, 1.01, 2.0, 1.0, 0.35]
   scaler std  [2.11, 1.25, 1.0, 1.0, 0.58]
   files ['config.json', 'metrics.json', 'weights.pt']
   model_id demo
   trained model before saving: LRUR
   loaded predictor:            LRUR

Parameters with the default settings: 96,420
```

### Reading the output

**1. What goes in and what comes out**

- In: a table with one row per car, in arrival order, and 12 numbers per row.

| Columns | Meaning |
|---|---|
| 4 | lane: `L R U D`, a single 1 (this is called "one-hot") |
| 3 | movement: straight, left, right, also one-hot |
| 1 | arrival, counted from the first car |
| 1 | gap to the car just before |
| 1 | crossing time |
| 1 | switching time |
| 1 | rank in its lane (0 = front car; `R2` has 1) |

- Out: at each step, 4 scores, one per lane. After 4 steps we have a code of 4 letters, such as `LRUR`.
- The model never outputs a car ID. The k-th `R` of the code is the k-th car of lane `R`, so nobody can overtake.

**2. Why an encoder that reads both ways**

- The encoder is a GRU. A GRU is a network that reads a list one item at a time and keeps a memory of what it has read.
- A "bidirectional" one has two GRUs. One reads from the first car to the last, the other from the last to the first.
- So each car gets a summary of 16 + 16 numbers: what is before it, and what is behind it.
- In the output, we made `U1`, the last car, arrive at 9 s instead of 3 s. The forward half of `L1` did not move at all (0.000). The backward half did (0.127).
- Reading only forward, the first car would know nothing about the cars behind it. But the best order can depend on them.

**3. What attention does**

- At each step, the decoder compares its current state with the summary of each car. This gives one weight per car. The 4 weights add up to 1.
- It then takes the weighted average of the summaries (the "context") and uses it to score the lanes. So it can look again at the cars that matter now, instead of relying on one fixed memory.
- Untrained model (part 3): the weights are all about 0.25. It looks at nothing in particular.
- Trained model (part 6): at step 0 it puts 0.76 on `L1` and answers `L`. At step 1 it puts 0.57 on `R1` and answers `R`.
- Be careful: attention does not pick the car. At step 3, `R1` (already gone) still has 0.45, and `R2` has 0.42. The answer is a lane, not a car.

**4. Why the decoder gets the remaining counts**

- At each step it receives the previous lane, plus the share of cars still waiting in each lane (at step 0: `1/4, 2/4, 1/4, 0`).
- So the network does not have to count by itself which cars it already released.
- It is only a **hint**. It does not force anything: the untrained model with `constrained=False` writes `UUUU` although there is one `U` car.
- It can be switched off with `use_remaining_counts=False`.

**5. Teacher forcing (part 4)**

- Teacher forcing: during training, the decoder is given the **right** previous lane, even if it guessed wrong.
- Ratio 1.0 (the default): it receives `start, L, R, R`, the target `LRRU` shifted by one step. One early mistake does not spoil the other steps.
- Ratio 0.0: it receives its own guesses (`U, U, U`). The counts then follow what was really given: `U` goes from 1 to 0 and stays at 0, it never becomes negative.
- When we use the model there is no right answer, so it always receives its own previous choice.

**6. Why every code is valid**

- Before taking the best score, a lane with no car left gets `-inf` (minus infinity), so it can never win.
- There are 4 cars and 4 steps. While a step remains, at least one lane still has a car, so there is always a lane to choose.
- A lane can never be chosen more often than it has cars. The total is 4, so each lane appears exactly as often as it has cars.
- Example: at step 0 of the untrained model, `D` has no car. At step 3 only `L` is open, so it must answer `L` although `U` has a better score (0.19).
- Valid does not mean good. `URRL` is valid but it is a random choice.

**7. Train, validation, test and early stopping (part 5)**

- The 200 snapshots are split into 140 / 30 / 30. All rows with the same `seed` stay in the same part.
- **Train:** the only part that changes the weights.
- **Validation:** checked after each epoch (one pass over the training data). It chooses which epoch to keep.
- **Test:** `train_seq2seq` does not use it. It is kept for a fair measure later.
- The validation loss is a number that measures the error; lower is better. It is computed with teacher forcing and without dropout (dropout switches off some values at random, only during training).
- `exact_match` is different: the model decodes alone, and we count the snapshots where the whole code is right. It is reported, but it does not decide when to stop.
- **Early stopping:** the best loss is at epoch 8 (0.1579). After 5 epochs without a better one (`patience=5` here, 8 by default), training stops at epoch 13. The weights of epoch 8 are put back.
- The trained model answers `LRUR` for our 4 cars, not the target `LRRU`. At step 2 the scores are close (`R` 2.73, `U` 2.91). The code is valid but it is not what it was taught.

**8. What is saved, and why the scaler too**

| File | Content |
|---|---|
| `weights.pt` | the learned numbers only (no code) |
| `config.json` | `schema_version`, `arch`, model settings, scaler, optional `metadata` |
| `metrics.json` | best epoch, losses and accuracies per epoch, split sizes, training settings, date |

- The **scaler** is the mean and the standard deviation (spread) of the 5 number columns: arrival, gap, crossing, switch, rank. Each value becomes `(value - mean) / std`.
- It is computed on the training part only, so validation and test stay unseen.
- The model learned from scaled numbers. With another scaler, the same cars would give other inputs and the answers would be meaningless. So it must be saved with the weights.
- Crossing and switching time are always the same here, so their std is set to 1.0 to avoid a division by zero.
- Parts 1 to 3 use a scaler written by hand, because nothing is trained yet. Parts 5 to 7 use the fitted one.
- After loading, the predictor gives the same code as before saving (`LRUR`).

### Numbers for the oral

- **96,420 parameters** with the default settings.
- About **10 ms** per prediction with 20 cars on this laptop (not measured by this script).
- `specs/seq2seq.md` announces about 85k parameters and less than 3 ms. If you are asked, quote the real numbers above.
- The model has not been trained on the real dataset. The training in this script copies FCFS on 4-car snapshots, only to show the mechanics.
