# LSTM language model

[`model.py`](model.py) implements the recurrent side of the comparison: a classic
two-layer LSTM at sizes S, M, and L, plus a four-layer depth control at size M. All
sizes are trained from scratch with the same trainer as the Transformer
(`python -m transformer.model.train --architecture lstm`).

## Architecture

```text
token IDs → Embedding(16384, d) → dropout → LSTM (2 layers, hidden h, inter-layer dropout)
          → linear adapter h→d → dropout → tied output head (Eᵀ) → logits [batch, time, 16384]
```

| Component | Choice | Rationale |
|---|---|---|
| Recurrent cell | `nn.LSTM`, 2 layers | Classic LSTM; conclusions do not extend to modern recurrent variants |
| Embeddings | Input and output embeddings tied | Same as the Transformer (Press & Wolf, 2017; Inan et al., 2017) |
| Output adapter | Linear h→d with bias, no activation | Tying requires a d-dimensional output while h ≠ d; a linear map is the minimal choice |
| Not used | `nn.LSTM(proj_size=…)`; last layer with h = d | The first projects inside the recurrence; the second changes the architecture |
| State | Zero hidden and cell state for every window | Same per-window history as the Transformer |
| Initialization | Matrices N(0, 0.02), biases 0, forget-gate bias 1, padding row 0; **token embedding U(−0.1, 0.1)** | See [Embedding initialization](#embedding-initialization) |
| Dropout | Embeddings, between LSTM layers, adapter output; no recurrent dropout | Shared protocol |

### Sizes

Hidden widths are chosen so that non-embedding parameters (LSTM plus adapter) match the
Transformer's within the protocol tolerance of ±5%; all sizes are within 0.2%. The token
embedding (16,384 × d) is identical to the Transformer's at each size.

| Size | Layers | d | h | LSTM non-embedding | Transformer non-embedding | Difference |
|---|---:|---:|---:|---:|---:|---:|
| S | 2 | 256 | 472 | 3,285,376 | 3,290,624 | −0.16% |
| M | 2 | 384 | 873 | 10,836,060 | 10,844,160 | −0.07% |
| L | 2 | 640 | 1690 | 39,708,880 | 39,717,120 | −0.02% |
| M deep | 4 | 384 | 588 | 10,828,992 | 10,844,160 | −0.14% |

`tests/test_lstm.py` instantiates both architectures and checks these counts.

## Training

### Throughput

Measured on one 24 GB GPU (PyTorch 2.7.1+cu126, float32, effective batch 64 windows).

| Size | Tokens/s, microbatch 2 | Tokens/s, microbatch 16 | Peak memory (mb 16) | Validation pass (mb 16) |
|---|---:|---:|---:|---:|
| S | 21,793 | 161,745 | 2.56 GB | 0.54 s |
| M | 21,546 | 123,271 | 2.90 GB | 0.66 s |
| M deep | – | 107,454 | 3.01 GB | 0.88 s |
| L | 6,109 | 45,919 | 3.80 GB | 2.19 s |

With two windows per forward pass, the 512 sequential LSTM steps are too small to occupy
the GPU. Microbatch 16 × 4 accumulation keeps the effective batch at 64, is 7–7.5×
faster, and gives the same validation loss (S: 7.411 after 2M tokens in both settings).

### Embedding initialization

With the shared N(0, 0.02) initialization applied to the token embedding, every LSTM
tuning trial stayed at the unigram loss (≈7.39 nats) for roughly the first 10M tokens:
the model ignored context. Unlike the Transformer, the LSTM has no input normalization,
so embeddings of scale 0.02 multiplied by recurrent weights of scale 0.02 leave almost no
context signal. Changing one factor at a time (size S, learning rate 1e-3, validation
loss):

| Initialization | 2M | 4M | 6M | 8M | 10M |
|---|---:|---:|---:|---:|---:|
| N(0, 0.02) everywhere | 7.430 | 7.413 | 7.399 | 7.393 | 7.388 |
| Recurrent weights U(±1/√h) only | 7.428 | 7.414 | 7.399 | 7.393 | 7.388 |
| Recurrent U(±1/√h) + embedding U(±0.1) | 7.403 | 7.241 | 6.958 | 6.819 | 6.762 |
| **Embedding U(±0.1) only (adopted)** | 7.400 | 7.265 | 7.002 | 6.856 | 6.794 |

The embedding scale alone causes the stall. Only the LSTM token embedding (and its tied
output head) uses U(−0.1, 0.1), the standard choice for recurrent language models; all
other parameters and the entire Transformer keep the shared initialization. The change
was made before the final hyperparameter search.

### Hyperparameter search

Size S, seed 101, 50M prediction tokens per trial, microbatch 16 × 4. Validation loss
after 50M tokens:

| Learning rate | Dropout 0 | Dropout 0.1 |
|---|---:|---:|
| 1e-4 | 7.159 | 7.108 |
| 3e-4 | 6.324 | 6.331 |
| 1e-3 | 5.717 | 5.656 |
| 3e-3 | 5.113 | 5.079 |
| 1e-2 | 4.543 | 4.556 |
| 3e-2 | 4.899 | **4.530** |

The selected setting is **learning rate 3e-2, dropout 0.1**, reused without retuning for
M, M deep, and L. The grid originally ended at 3e-3; it was extended symmetrically for
both architectures when the LSTM optimum fell on the boundary. The margin over 1e-2 with
dropout 0 is 0.013 nats.

### Production runs

250M prediction tokens per run, microbatch 16 × 4, learning rate 3e-2, dropout 0.1.
Best-checkpoint validation loss:

| Size | Seed 13 | Seed 37 | Seed 73 |
|---|---:|---:|---:|
| S | 4.008 | 4.005 | 4.008 |
| M | 3.758 | 3.765 | 3.776 |
| M deep | 3.890 | diverged | 4.045 |
| L | 3.786 | 3.761 | 3.586 |

**M deep, seed 37** stopped at 4.2M tokens with a non-finite gradient norm, just after
the warm-up reached the peak learning rate. The run is retained and reported as
diverged; replacing it with another seed would select seeds after seeing outcomes. A
pre-declared sensitivity analysis reran M deep for all three seeds with the second-best
tuning setting (learning rate 1e-2, dropout 0), without replacing the production runs:

| M deep | Seed 13 | Seed 37 | Seed 73 | Mean |
|---|---:|---:|---:|---:|
| lr 3e-2, dropout 0.1 | 3.890 | diverged | 4.045 | 3.968 (2 seeds) |
| lr 1e-2, dropout 0 | 3.986 | 3.981 | 3.955 | 3.974 |

All three seeds train at 1e-2 with a five times smaller spread, and the mean is
essentially unchanged. In both settings the four-layer model is about 0.2 nats worse
than the two-layer M (mean 3.766) at the same parameter count.

## Evaluation

[`evaluate.py`](evaluate.py) scores every run in two views: `best_validation`
(`best.pt`, primary) and `final_budget` (`final.pt`, after exactly 250M tokens), using
float32 without autocast or TF32 and a fresh zero state for every input. Before any test
scoring, each view must reproduce its recorded validation loss within 1e-4 nats; all 28
views pass (largest difference 3.6e-5).

Summaries are versioned in [`results/`](results/) as
`<run>/<view>/{test,blimp,same_target,copy}/summary.json`, with an overview in
[`results/campaign_summary.json`](results/campaign_summary.json). Per-target detail files
are referenced by SHA-256 and stored outside Git.

### Test perplexity

| Size | Seed 13 | Seed 37 | Seed 73 | Mean | Context gain |
|---|---:|---:|---:|---:|---:|
| S | 56.68 | 56.31 | 56.75 | 56.58 | 0.400 |
| M | 44.16 | 44.42 | 45.12 | 44.57 | 0.441 |
| M deep | 50.70 | diverged | 59.09 | 54.89 | 0.401 |
| L | 45.32 | 44.89 | 37.42 | 42.55 | 0.436 |
| M deep, lr 1e-2 | 55.52 | 55.28 | 54.32 | 55.04 | 0.409 |

Final-checkpoint means: S 56.83, M 44.82, M deep 55.64, L 42.75, M deep lr 1e-2 55.38.
L seed 73 is the best single run; the L seed spread (7.9 points) is the largest.

### Same-target context intervention

69,376 targets at positions 385–512 of the 542 complete test windows. Values are the
increase in loss (nats) relative to full history.

| Size | Full-history loss | Last 4 | Last 32 | Last 128 | Shuffle beyond 128 |
|---|---:|---:|---:|---:|---:|
| S | 3.985 | +0.708 | +0.099 | +0.014 | +0.014 |
| M | 3.746 | +0.806 | +0.123 | +0.018 | +0.021 |
| M deep | 3.957 | +0.712 | +0.099 | +0.014 | +0.013 |
| L | 3.701 | +0.810 | +0.120 | +0.018 | +0.021 |
| M deep, lr 1e-2 | 3.960 | +0.702 | +0.104 | +0.014 | +0.011 |

Almost all of the LSTM's context benefit comes from the last 32 tokens; history beyond
128 tokens contributes 0.014–0.018 nats, and shuffling it costs about as much as removing
it, consistent with Khandelwal et al. (2018). Per-condition losses for all runs are in
[`results/same_target_condition_nll.json`](results/same_target_condition_nll.json).

### Repetition task

Shared manifest from [`comparison/copy_task.py`](../comparison/copy_task.py). Copy gain on
natural test text, in nats:

| Size | L = 25 | 50 | 100 | 200 | Gain at 100, positions 5+ |
|---|---:|---:|---:|---:|---:|
| S | 0.173 | 0.117 | 0.068 | 0.029 | 0.101 |
| M | 0.234 | 0.157 | 0.096 | 0.044 | 0.132 |
| M deep | 0.132 | 0.098 | 0.061 | 0.026 | 0.097 |
| L | 0.216 | 0.147 | 0.090 | 0.041 | 0.128 |
| M deep, lr 1e-2 | 0.114 | 0.086 | 0.058 | 0.025 | 0.097 |
| 5-gram | −0.089 | −0.044 | −0.024 | −0.012 | 0.000 |

On random token sequences of length 100, gains are 0.17 (S), 0.25 (M), 0.19 (M deep),
0.18 (L), and 0.10 (M deep, lr 1e-2). LSTMs copy only weakly, and the gain decreases with
passage length. The control condition (an unrelated second span) has a negative gain of
about 0.3 nats, so copy-minus-control overstates copying; the copy gain itself is the
primary metric.

### BLiMP

| Size | Overall | Without the 8 `?` paradigms | Equal-length pairs | Length-normalized |
|---|---:|---:|---:|---:|
| S | 62.2% | 64.8% | 62.9% | 60.9% |
| M | 63.0% | 65.4% | 63.8% | 61.5% |
| M deep | 60.7% | 63.1% | 61.7% | 59.9% |
| L | 62.1% | 64.4% | 62.9% | 60.9% |
| M deep, lr 1e-2 | 60.4% | 62.9% | 59.8% | 58.3% |
| 5-gram | 54.0% | 55.2% | 54.3% | 53.1% |

Seed means. Within a size, seeds differ by 1.0–4.3 points, more than the differences
between sizes. BLiMP accuracy does not increase with size or perplexity. Eight paradigms
contain a question-mark token that never occurs in the training data (see
[ngram/README.md](../ngram/README.md#unseen-question-mark-token-in-blimp)); on
`matrix_question_npi_licensor_present`, where only the grammatical sentence contains it,
LSTM accuracy is 0.2–0.4%.

## Usage

```bash
python -m lstm.queue pilot                                          # timing pilot, S/M/L
python -m lstm.queue tuning --tuning-tokens 50000000                # 12-trial grid at size S
python -m lstm.queue production --learning-rate 0.03 --dropout 0.1  # seeds 13/37/73, all sizes
python -m lstm.queue tuning --tuning-tokens 50000000 --dry-run      # show the plan only
python -m comparison.status --roots lstm/runs --watch 60            # progress
```

The queue uses at most two idle GPUs, runs jobs at low priority, skips finished runs,
and resumes interrupted ones. Production runs require
`comparison/protocol.production.lock.json`; tuning runs in exploratory mode.

Final evaluation runs after `python -m comparison.same_target --split test` and
`python -m comparison.copy_task`:

```bash
python -m lstm.evaluate --device cuda:0                                       # all runs, both views
python -m lstm.evaluate --runs lstm/runs/production/s/seed13 --views best_validation
python -m lstm.evaluate --collect                                             # rebuild campaign_summary.json
python -m pytest lstm/tests -q
```

Completed stages are skipped, so an interrupted evaluation resumes where it stopped.

## Run records

`lstm/runs/` contains `run.json`, `metrics.jsonl`, `summary.json`, and a log for every
run. Checkpoints are not tracked by Git; they are published in the
[model-weight repository](https://huggingface.co/centenohugo/context-not-grammar).

| Directory | Contents |
|---|---|
| `production/{s,m,m_deep,l}/seed{13,37,73}` | Production runs (`m_deep/seed37` is the diverged run) |
| `production/snapshot/` | Production snapshot, joint timing report, and the exact `protocol.yaml` it was frozen from |
| `sensitivity_mdeep_lr0.01/` | M deep sensitivity analysis (lr 1e-2, dropout 0) |
| `tuning/` | 12-trial size-S search with the adopted initialization |
| `tuning_superseded_normal_init/` | Earlier 8-trial search with N(0, 0.02) embeddings (superseded) |
| `pilot_mb16_5M/` | Timing pilot used for the production snapshot |
| `pilot/`, `pilot_mb16/` | Earlier timing pilots at microbatch 2 and 16 |
