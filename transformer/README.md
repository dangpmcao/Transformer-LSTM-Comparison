# Transformer language model

This package contains the causal Transformer, the trainer shared by both architectures,
launchers for tuning and multi-seed campaigns, the Transformer evaluation pipeline, and
all Transformer run records. Shared experiment rules are defined in
[`comparison/protocol.yaml`](../comparison/protocol.yaml).

All commands run from the repository root and assume the CUDA environment described in
[GPU environment](#gpu-environment).

## Architecture

[`model/model.py`](model/model.py) implements a decoder-only Transformer with causal
self-attention, learned absolute position embeddings (512 positions), pre-layer
normalization, GELU feed-forward blocks of width 4d, residual connections, and tied input
and output token embeddings.

| Size | Blocks | Width d | Heads | Token embeddings | Non-embedding | Total |
|---|---:|---:|---:|---:|---:|---:|
| S | 4 | 256 | 4 | 4,194,304 | 3,290,624 | 7,484,928 |
| M | 6 | 384 | 6 | 6,291,456 | 10,844,160 | 17,135,616 |
| L | 8 | 640 | 10 | 10,485,760 | 39,717,120 | 50,202,880 |

Tied token and output weights are counted once; position embeddings count as
non-embedding parameters for the cross-architecture matching check. Matrices are
initialized from N(0, 0.02), normalization scales at 1, and biases at 0.

The model takes `input_ids`, `attention_mask` (a non-empty right-padded prefix), and
`position_ids` (restarting at 0 in every window) and returns logits of shape
`[batch, time, 16384]`.

## Results

Loss (NLL) is the mean negative log probability per target in nats; perplexity (PPL) is
`exp(NLL)`. Validation uses 255,099 targets in 529 windows; test uses all 291,710
targets. `best_validation` is the checkpoint with the lowest validation loss;
`final_budget` is the checkpoint after exactly 250M prediction tokens.

### Primary campaign (`mb16`)

Nine runs (S/M/L × seeds 13, 37, 73), each consuming exactly 250,000,000 prediction
tokens in 8,087–8,088 updates with learning rate 0.001, dropout 0.0, float32, and
microbatch 16 × accumulation 4. Values are for `best_validation`; the report uses this
campaign and view.

| Size | Seed | Validation PPL | Test PPL | BLiMP | Context gain | Penalty, last 128 | Penalty, shuffle | Training summary |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| S | 13 | 41.64 | 41.52 | 59.40% | 0.612 | 0.084 | 0.090 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/s/seed13/summary.json) |
| S | 37 | 40.30 | 40.00 | 60.08% | 0.645 | 0.098 | 0.107 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/s/seed37/summary.json) |
| S | 73 | 39.55 | 39.40 | 59.27% | 0.661 | 0.099 | 0.115 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/s/seed73/summary.json) |
| M | 13 | 30.68 | 30.86 | 60.89% | 0.702 | 0.096 | 0.124 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/m/seed13/summary.json) |
| M | 37 | 30.62 | 30.79 | 62.18% | 0.690 | 0.099 | 0.124 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/m/seed37/summary.json) |
| M | 73 | 30.45 | 30.61 | 61.41% | 0.683 | 0.100 | 0.126 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/m/seed73/summary.json) |
| L | 13 | 24.44 | 24.74 | 64.65% | 0.720 | 0.096 | 0.108 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/l/seed13/summary.json) |
| L | 37 | 24.59 | 24.86 | 64.19% | 0.715 | 0.098 | 0.109 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/l/seed37/summary.json) |
| L | 73 | 24.22 | 24.50 | 63.07% | 0.705 | 0.098 | 0.116 | [summary](runs/transformer_only_250M_3seed_mb16_acc4/l/seed73/summary.json) |

Seed-mean test perplexity is **40.31 (S), 30.75 (M), and 24.70 (L)**. Penalties are the
increase in loss (nats) on 69,376 fixed test targets when history is limited to the last
128 tokens or when tokens beyond the last 128 are shuffled. At `final_budget`, seed-mean
test perplexity is 40.38, 30.78, and 24.71.

| Size | Training time per run (h) | Training throughput (tokens/s) | Peak allocated memory |
|---|---:|---:|---:|
| S | 0.51 | 128k–158k | 2.69 GiB |
| M | 1.00 | 63k–77k | 3.47 GiB |
| L | 2.26 | 28k–33k | 5.36 GiB |

Measured on RTX 3090 GPUs, excluding validation and checkpointing.

### Repetition task

The `mb16` checkpoints are scored on the shared repetition manifest of
[`comparison/copy_task.py`](../comparison/copy_task.py) (seed 2718, 1,000 spans per
source and length), the same samples used for the LSTM and the 5-gram. Inputs are
`[BOS]+A+A` (repeat) and `[BOS]+A+B` (control); the gain is the mean loss of the first span
minus the second.

| Size | Seed | Copy gain, L = 100 (best / final) | Control gain (best / final) | Copy gain, positions 5+ (best / final) |
|---|---:|---|---|---|
| S | 13 | 1.0702 / 1.0461 | −0.3172 / −0.3159 | 1.1113 / 1.0869 |
| S | 37 | 1.4538 / 1.4333 | −0.3151 / −0.3145 | 1.4980 / 1.4788 |
| S | 73 | 1.3995 / 1.4541 | −0.3143 / −0.3141 | 1.4437 / 1.5000 |
| M | 13 | 1.5427 / 1.5161 | −0.3797 / −0.3735 | 1.6000 / 1.5746 |
| M | 37 | 1.5867 / 1.5867 | −0.3850 / −0.3850 | 1.6445 / 1.6445 |
| M | 73 | 1.5503 / 1.5631 | −0.3740 / −0.3751 | 1.6062 / 1.6201 |
| L | 13 | 1.6631 / 1.6431 | −0.4261 / −0.4249 | 1.7324 / 1.7129 |
| L | 37 | 1.6301 / 1.6451 | −0.4127 / −0.4262 | 1.6967 / 1.7148 |
| L | 73 | 1.6004 / 1.6350 | −0.4031 / −0.4184 | 1.6672 / 1.7037 |

Best-validation seed means are **1.308 (S), 1.560 (M), and 1.631 (L)** nats. On random
token sequences of length 100, the means are 3.38, 6.18, and 6.62.

The 18 summaries are stored in [`evaluation/shared_copy/`](evaluation/shared_copy/), with
the manifest hash, checkpoint hashes, and the source dataset revision in
[`index.json`](evaluation/shared_copy/index.json). Per-target losses are published in the
[repetition-score dataset](https://huggingface.co/datasets/centenohugo/context-not-grammar-copy-scores).
The importer recomputes every gain from the per-target losses and checks each checkpoint
against its training record:

```bash
python transformer/evaluation/shared_copy/import_shared_copy.py --check
python transformer/evaluation/shared_copy/import_shared_copy.py --source PATH --revision COMMIT
```

### Batch-size sensitivity (`mb64`)

The same nine runs repeated with microbatch 64 × accumulation 1 reach seed-mean test
perplexity **40.24 (S), 30.75 (M), and 24.72 (L)**, matching `mb16`. This campaign is a
sensitivity check and is never pooled with `mb16`. Records:
`runs/transformer_only_250M_3seed/{s,m,l}/seed{13,37,73}/`.

| Size | Seed | Validation PPL | Test PPL | BLiMP |
|---|---:|---:|---:|---:|
| S | 13 | 41.43 | 41.26 | 59.01% |
| S | 37 | 40.32 | 40.08 | 60.43% |
| S | 73 | 39.56 | 39.39 | 59.28% |
| M | 13 | 30.68 | 30.85 | 62.34% |
| M | 37 | 30.66 | 30.77 | 62.00% |
| M | 73 | 30.42 | 30.62 | 60.98% |
| L | 13 | 24.46 | 24.70 | 63.46% |
| L | 37 | 24.72 | 24.96 | 62.84% |
| L | 73 | 24.24 | 24.50 | 64.73% |

### Hyperparameter search

Size S, seed 101, 50M prediction tokens per trial, microbatch 16 × 4. The same 12-setting
grid is used for the LSTM.

| Trial | Learning rate | Dropout | Validation loss | Validation PPL |
|---|---:|---:|---:|---:|
| 00 | 0.0001 | 0.0 | 5.914 | 370.25 |
| 01 | 0.0001 | 0.1 | 5.953 | 384.87 |
| 02 | 0.0003 | 0.0 | 5.227 | 186.27 |
| 03 | 0.0003 | 0.1 | 5.292 | 198.72 |
| **04** | **0.001** | **0.0** | **4.546** | **94.30** |
| 05 | 0.001 | 0.1 | 4.662 | 105.81 |
| 06 | 0.003 | 0.0 | 4.790 | 120.34 |
| 07 | 0.003 | 0.1 | 4.815 | 123.33 |
| 08 | 0.01 | 0.0 | 5.820 | 337.12 |
| 09 | 0.01 | 0.1 | 6.085 | 439.31 |
| 10 | 0.03 | 0.0 | 6.194 | 489.59 |
| 11 | 0.03 | 0.1 | 6.405 | 604.56 |

Trial 04 is selected and reused for M and L without further tuning. Summaries are in
[`runs/s/tuning_50M_seed101_6lr/`](runs/s/tuning_50M_seed101_6lr/).

### Preliminary runs

Three single-seed runs (seed 101, learning rate 0.0003, dropout 0.1, microbatch 2 × 32)
preceded the tuning study. They are not used in any analysis.

| Size | Best validation PPL | Test PPL | Summary |
|---|---:|---:|---|
| S | 60.95 | 59.93 | [summary](runs/s/exploratory_250M_seed101/summary.json) |
| M | 43.49 | 43.16 | [summary](runs/m/exploratory_250M_seed101/summary.json) |
| L | 31.58 | 31.58 | [summary](runs/l/exploratory_250M_seed101/summary.json) |

## GPU environment

Requirements: Linux, Python 3.12, an NVIDIA GPU, the prepared token arrays in
`../dataset/processed/tokens/`, and the tokenizer in `tokenizer/artifacts/`. Verify the
data against [`dataset/expected_outputs.lock.json`](../dataset/expected_outputs.lock.json)
as described in [dataset/README.md](../dataset/README.md#cross-machine-verification).

```bash
bash transformer/model/setup_gpu.sh
.venv/bin/python -m pytest transformer/model/tests transformer/evaluation/tests -q
```

The setup script installs PyTorch 2.7.1 with CUDA 12.6 and checks that CUDA is available.

| Variable | Default | Purpose |
|---|---|---|
| `TRANSFORMER_PYTHON` | `python3.12` | Interpreter used to create `.venv/` |
| `PYTORCH_CUDA_INDEX` | `https://download.pytorch.org/whl/cu126` | CUDA wheel index |
| `TRANSFORMER_PIP_TIMEOUT` | `600` | pip timeout in seconds |
| `TRANSFORMER_PIP_RETRIES` | `10` | pip retries |

## Training

### Single run

```bash
.venv/bin/python -m transformer.model.train --architecture transformer --size s \
  --budget-tokens 250000000 --microbatch-windows 16 \
  --learning-rate 0.001 --dropout 0.0 --seed 13 \
  --run-dir transformer/runs/s/example_seed13
```

`--size` is `s`, `m`, or `l` (`m_deep` is available for the LSTM). Budgets count
prediction targets including EOS and excluding BOS and padding. The effective batch is
64 windows; `--microbatch-windows` sets how many are processed per forward pass.

### Three-seed campaign

The campaign launcher prepares and submits all nine runs (S/M/L × seeds 13, 37, 73) as
a Slurm array of at most two concurrent single-GPU tasks:

```bash
campaign="$PWD/transformer/runs/transformer_only_250M_3seed_mb16_acc4"
.venv/bin/python -m transformer.model.production prepare-standalone \
  --budget-tokens 250000000 --microbatch-windows 16 --campaign-dir "$campaign"
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/production.sbatch "$campaign"

.venv/bin/python -m transformer.model.production collect --campaign-dir "$campaign"
```

`bash transformer/model/run_production.sh --standalone` performs the same steps with
microbatch 64. Preparation freezes the settings, input hashes, code, runtime, and tuning
selection; each task re-verifies them, locks its output directory, skips completed runs,
and resumes interrupted ones. Each task requests one RTX 3090, four CPU threads, 16 GiB of
host memory, and a 24-hour limit. A campaign from a production snapshot uses
`bash transformer/model/run_production.sh comparison/protocol.production.lock.json`.

### Saved files and resuming

| File | Contents |
|---|---|
| `run.json` | Settings, runtime versions, input and code hashes |
| `metrics.jsonl` | Training and validation events |
| `summary.json` | Completion status, best validation score, parameter counts, timing, memory |
| `best.pt` | Weights at the lowest validation loss |
| `final.pt` | Weights at the end of the token budget |
| `latest.pt` | Full training state for resuming (model, optimizer, RNGs, data cursor, schedule) |

Resume a direct trainer run by repeating its command with `--resume`; resubmit a campaign
or tuning launcher to resume all of its unfinished runs. Resuming requires matching data,
protocol, code, settings, and PyTorch/CUDA versions; any change requires a new run
directory. Checkpoints (`*.pt`) are not tracked by Git and are published in the
[model-weight repository](https://huggingface.co/centenohugo/context-not-grammar).

## Reproducing the supporting studies

<details>
<summary>Hyperparameter search</summary>

```bash
TUNE_ROOT="$PWD/transformer/runs/s/tuning_repeat"
.venv/bin/python -m transformer.model.tuning prepare \
  --study-dir "$TUNE_ROOT" --budget-tokens 50000000 --microbatch-windows 16
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/tune_s.sbatch "$TUNE_ROOT"
.venv/bin/python -m transformer.model.tuning collect --study-dir "$TUNE_ROOT" > "$TUNE_ROOT/selection.json"
```

The array `0-11%2` runs one trial per RTX 3090, ordered by learning rate and then
dropout. Selection uses the lowest best-validation loss, with ties broken by grid order;
failed trials cannot be selected.

</details>

<details>
<summary>Batch-size benchmark</summary>

Each size was run for 2M tokens at microbatch 16, 32, and 64 (RTX 3090, float32,
learning rate 0.001, dropout 0.0):

| Size | Tokens/s, mb 16 | Tokens/s, mb 32 | Tokens/s, mb 64 | Peak memory, mb 64 |
|---|---:|---:|---:|---:|
| S | 162,081 | 164,341 | 161,124 | 10.18 GiB |
| M | 79,456 | 84,594 | 85,852 | 12.82 GiB |
| L | 32,692 | 34,526 | 34,575 | 18.76 GiB |

Rates exclude the first 10 warm-up updates, partial updates, validation, and saving. Full
measurements are in
[`runs/batch_benchmark_20261116/performance.json`](runs/batch_benchmark_20261116/performance.json).

```bash
BENCH="$PWD/transformer/runs/batch_benchmark_repeat"
.venv/bin/python -m transformer.model.batch_benchmark prepare --benchmark-dir "$BENCH" \
  --tuning-study transformer/runs/s/tuning_50M_seed101_6lr
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/batch_benchmark.sbatch "$BENCH"
.venv/bin/python -m transformer.model.batch_benchmark collect --benchmark-dir "$BENCH" > "$BENCH/performance.json"
```

</details>

<details>
<summary>Timing pilot used for the production snapshot</summary>

S, M, and L for 5M tokens each on one RTX 3090 (seed 101, microbatch 16 × 4, Python
3.12.9, PyTorch 2.7.1+cu126, CUDA 12.6):

| Size | Tokens/s | Peak memory | Validation pass | Resume checkpoint |
|---|---:|---:|---:|---:|
| S | 157,637 | 2.71 GiB | 0.59 s | 89.9 MB |
| M | 67,579 | 3.51 GiB | 1.42 s | 205.7 MB |
| L | 24,843 | 5.44 GiB | 3.91 s | 602.6 MB |

Report: [`runs/timing_mb16_job2557/transformer_pilot.json`](runs/timing_mb16_job2557/transformer_pilot.json).

```bash
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/timing_pilot.sbatch
```

</details>

## Evaluation

Final scoring of all checkpoints is described in
[evaluation/README.md](evaluation/README.md).

## Directory layout

| Path | Contents |
|---|---|
| `model/model.py` | Transformer definition |
| `model/train.py` | Shared trainer for both architectures |
| `model/tuning.py`, `model/tune_s.sbatch` | Size-S hyperparameter search |
| `model/production.py`, `model/production.sbatch`, `model/run_production.sh` | Three-seed campaign preparation, submission, and collection |
| `model/batch_benchmark.py`, `model/timing_pilot.py` | Throughput studies |
| `model/setup_gpu.sh` | CUDA environment setup |
| `model/tests/` | CPU tests |
| `evaluation/` | Final evaluation pipeline and repetition-task summaries |
| `runs/transformer_only_250M_3seed_mb16_acc4/` | Primary campaign records |
| `runs/transformer_only_250M_3seed/` | Batch-size sensitivity campaign records |
| `runs/s/tuning_50M_seed101_6lr/` | Hyperparameter search records |
| `runs/{s,m,l}/exploratory_250M_seed101/` | Preliminary runs |
| `runs/batch_benchmark_20261116/`, `runs/timing_mb16_job2557/` | Throughput studies |
| `runs/slurm/` | Scheduler logs |

Run records created before the code was organized into `model/` and `evaluation/`
reference the earlier file paths (for example `transformer/train.py`). Their stored
results are unaffected, but integrity checks that hash the code report a mismatch for
those records; start new campaigns and evaluations in new directories.
