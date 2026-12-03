# Transformer language model

Causal Transformer for **Context, Not Grammar?** This guide covers results,
training, checkpoint recovery, and reproduction of the tuning and timing studies.
Shared rules are in [`comparison/protocol.yaml`](../comparison/protocol.yaml).
Every run and evaluation result is listed under [All results](#all-results).

Run all commands from the repository root (the folder that contains `transformer/`).
Training and evaluation commands assume Linux, Python 3.12 and `.venv/` from
[GPU setup](#gpu-setup).

## Status

**Updated 2026-12-03 from the saved run and evaluation records.**

| Stage | Status | Outcome |
|---|---|---|
| Initial S/M/L training | Complete | Seed 101, 250M prediction tokens per size; historical only |
| Size-S tuning | All 12 trials complete | Selected learning rate **0.001**, dropout **0.0** |
| Batch benchmark | All 9 tasks complete | Fastest common microbatch **64 × 1**; **16 × 4** was also run as a full campaign |
| Primary three-seed campaign, `mb16` | **9/9 runs complete** | S/M/L × seeds 13/37/73, microbatch 16 × accumulation 4 |
| Batch-sensitivity campaign, `mb64` | **9/9 runs complete** | Same runs with microbatch 64 × accumulation 1; never pooled with `mb16` |
| Final evaluation (`proposal_21`) | **Complete, 42 checkpoint tasks** | Test PPL, context gain, same-target ablation, copy, BLiMP; see [evaluation guide](evaluation/README.md) |
| Copy on the shared manifest | **Complete** | `mb16` re-scored on the LSTM/5-gram copy samples; see [below](#copy-on-the-shared-manifest) |

Both campaigns used the explicit Transformer-only launcher path, so their saved
trainer mode is `exploratory` and `joint_production_ready` is `false`; each records
its three-seed purpose in `execution.json`. Their protocol, budget, seeds and
selection rule are the ones the LSTM campaign also used.

Budgets count valid next-token prediction targets, including EOS and excluding
BOS and padding. A **microbatch** is processed at once on one GPU; **gradient
accumulation** combines microbatches before an optimizer update. For example,
16 windows × 4 microbatches gives an effective batch of 64 windows.

**Go to:** [Results](#completed-training) ·
[Run and monitor](#run-all-three-seeds-on-two-gpus) ·
[GPU setup](#gpu-setup) · [Model](#model-architecture) ·
[Saved files](#saved-files-and-resume) · [Tuning](#tune-size-s-on-two-gpus) ·
[Timing measurements](#batch-benchmark) · [Folder layout](#folder-layout)

## Completed training

NLL is mean negative log probability per prediction target, in natural-log units.
Perplexity (PPL) is `exp(NLL)`; lower is better. Validation uses **255,099 targets
in 529 windows**; test uses all **291,710** test targets. Checkpoints are chosen by
validation NLL only (`best_validation`); `final_budget` is the last checkpoint.

### Primary campaign: `mb16`

Each run consumed exactly **250,000,000 prediction tokens** in 8,087 or 8,088
optimizer updates, with learning rate **0.001**, dropout **0.0**, float32 and
microbatch **16 × accumulation 4** (Slurm array 2642). Values are for the
`best_validation` checkpoint; the report uses this campaign and view.

| Size | Seed | Validation PPL | Test PPL | BLiMP accuracy % | Context gain, nats | Shared-manifest copy gain L=100, nats | Training summary |
|---|---:|---:|---:|---:|---:|---:|---|
| S | 13 | 41.64 | 41.52 | 59.40 | 0.6116 | 1.0702 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/s/seed13/summary.json) |
| S | 37 | 40.30 | 40.00 | 60.08 | 0.6447 | 1.4538 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/s/seed37/summary.json) |
| S | 73 | 39.55 | 39.40 | 59.27 | 0.6607 | 1.3995 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/s/seed73/summary.json) |
| M | 13 | 30.68 | 30.86 | 60.89 | 0.7021 | 1.5427 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/m/seed13/summary.json) |
| M | 37 | 30.62 | 30.79 | 62.18 | 0.6904 | 1.5867 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/m/seed37/summary.json) |
| M | 73 | 30.45 | 30.61 | 61.41 | 0.6828 | 1.5503 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/m/seed73/summary.json) |
| L | 13 | 24.44 | 24.74 | 64.65 | 0.7198 | 1.6631 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/l/seed13/summary.json) |
| L | 37 | 24.59 | 24.86 | 64.19 | 0.7150 | 1.6301 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/l/seed37/summary.json) |
| L | 73 | 24.22 | 24.50 | 63.07 | 0.7051 | 1.6004 | [summary.json](runs/transformer_only_250M_3seed_mb16_acc4/l/seed73/summary.json) |

Seed-mean test perplexity is **40.31 (S), 30.75 (M) and 24.70 (L)**. Final-budget
values, same-target ablations and random-ID copy gains are in [All results](#all-results).

### Batch-sensitivity campaign: `mb64`

The same nine runs with microbatch **64 × accumulation 1** (Slurm array 2615) reach
seed-mean test perplexity **40.24 (S), 30.75 (M) and 24.72 (L)**, close to `mb16`.
It is a sensitivity check only and is never pooled with `mb16` as extra seeds.
Summaries: `runs/transformer_only_250M_3seed/{s,m,l}/seed{13,37,73}/`.

### Copy on the shared manifest

TA follow-up: the original evaluation drew its own copy spans, while the LSTM and
5-gram used the shared manifest of [`comparison/copy_task.py`](../comparison/copy_task.py).
The `mb16` checkpoints were re-scored on that shared manifest, so all model families
now see identical `[BOS]+A+A` / `[BOS]+A+B` inputs and can be compared example by
example. Every seed moved by at most 0.012 nats from its earlier value.

The 18 summaries (best and final views) are stored in
[`evaluation/shared_copy/`](evaluation/shared_copy/), with hashes and the Hugging Face
source revision in [`index.json`](evaluation/shared_copy/index.json). To re-import
from a download of `centenohugo/context-not-grammar-copy-scores`, or to check the
stored files (needs only numpy):

```bash
python transformer/evaluation/shared_copy/import_shared_copy.py --source PATH/TO/DOWNLOAD --revision COMMIT
python transformer/evaluation/shared_copy/import_shared_copy.py --check
```

The importer refuses to write unless every span file matches the manifest, all
Transformer **and** LSTM summaries name the same manifest, every gain recomputes
from the per-target NLLs, and each checkpoint matches its training summary.

### Initial exploratory runs

Completed on **2026-11-11**, with seed **101**, 250M prediction tokens and 8,087
updates per size. These used learning rate **0.0003**, dropout **0.1**, float32,
and microbatch **2 × accumulation 32 = 64 windows per full update**. Epoch-end
and budget-end updates can use smaller batches.

| Size | Final validation NLL | Final validation PPL | Summary |
|---|---:|---:|---|
| S | 4.110006 | **60.95** | [summary.json](runs/s/exploratory_250M_seed101/summary.json) |
| M | 3.773657 | **43.54** | [summary.json](runs/m/exploratory_250M_seed101/summary.json) |
| L | 3.453102 | **31.60** | [summary.json](runs/l/exploratory_250M_seed101/summary.json) |

These are single-seed, final-checkpoint validation results. M/L best-checkpoint
scores differ. Settings changed between these runs and the current campaign,
so the tables do not isolate the effect of any one change.

<details>
<summary>Initial-run timing and memory measurements</summary>

| Size | Prediction tokens/s | Training seconds | Peak CUDA allocation (bytes) | Final validation (s) | Resume checkpoint (bytes) |
|---|---:|---:|---:|---:|---:|
| S | 56,818.05 | 4,400.01 | 529,134,592 | 1.265 | 89,898,315 |
| M | 37,332.10 | 6,696.65 | 779,211,776 | 1.839 | 205,735,691 |
| L | 16,153.18 | 15,476.82 | 1,495,474,688 | 4.959 | 602,571,979 |

Throughput is consumed tokens / accumulated training-step seconds, including
warm-up and excluding validation and saves. Peak memory is PyTorch allocated
memory; its counter resets on process start/resume. It does not measure reserved
memory, total device use, or the peak of an earlier interrupted process.
Checkpoint size is for `latest.pt`, including optimizer and random-generator
state. Runtime was PyTorch **2.7.1+cu126**, CUDA **12.6**; GPU model and UUID were
not recorded for these initial runs.

</details>

## Run all three seeds on two GPUs

### Inspect a campaign

Both completed campaigns can be verified from their saved records (Slurm arrays
**2642** for `mb16` and **2615** for `mb64`):

```bash
.venv/bin/python -m transformer.model.production collect \
  --campaign-dir transformer/runs/transformer_only_250M_3seed_mb16_acc4
.venv/bin/python -m transformer.model.production collect \
  --campaign-dir transformer/runs/transformer_only_250M_3seed
squeue -u "$USER"
```

`collect` verifies the campaign and completed artifacts. Its `running` status
comes from saved attempt records; use Slurm to confirm a job is still active.
Logs are `transformer/runs/slurm/production_JOBID_TASKID.out` and `.err`.

### Start or resume a Transformer-only campaign

The command below prepares and submits all nine runs with microbatch 64 × 1 (the
`mb64` campaign). Use it for recovery only **after the prior array has stopped**:

```bash
bash transformer/model/run_production.sh --standalone
```

The launcher fixes microbatch 64. The primary `mb16` campaign was prepared with the
same subcommand and `--microbatch-windows 16`, then submitted directly:

```bash
campaign="$PWD/transformer/runs/transformer_only_250M_3seed_mb16_acc4"
.venv/bin/python -m transformer.model.production prepare-standalone \
  --budget-tokens 250000000 --microbatch-windows 16 --campaign-dir "$campaign"
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/production.sbatch "$campaign"
```

| Setting | Value |
|---|---|
| Runs | S/M/L × seeds 13, 37, 73 |
| Task order | 0–2: L; 3–5: M; 6–8: S; seeds 13/37/73 within each size |
| Budget | Exactly 250M prediction tokens per run |
| Hyperparameters | Size-S tuning winner: LR 0.001, dropout 0.0 |
| Batch | 64 windows per update; microbatch 64 × accumulation 1 |
| Training | Deterministic float32, AdamW, token-based cosine schedule |
| Parallelism | Array `0-8%2`; one RTX 3090 per task, at most two tasks concurrently |
| Resources per task | 4 CPU threads, 16 GiB host RAM, 24-hour time limit |
| Output | `transformer/runs/transformer_only_250M_3seed/{s,m,l}/seed{13,37,73}/` |

The launcher freezes settings, inputs, code, runtime, and the tuning winner
before submitting. Each task checks them again, locks its output directory,
skips completed runs, and resumes interrupted runs from `latest.pt`.
See [recovery requirements](#saved-files-and-resume).

Two GPUs run independent experiments; they do not split one model's batch.
Microbatch changes retain an effective batch of 64, normalized loss, clipping,
and update count, subject to float32 summation rounding. CPU tests cover padding,
partial epochs, and a truncated final token budget. The launcher uses the existing
trainer without adding AMP, TF32, or changing the model or optimizer.

Slurm assigns the GPUs. Preserve its `CUDA_VISIBLE_DEVICES` mapping. The two-GPU
allowance applies across your jobs; wait for an active array to finish before
submitting another training or benchmark array. Time limits are caps, not runtime
estimates.

### Joint production after the shared pilot

This path requires a joint report with Transformer **and** LSTM S/M/L timing and
memory measurements, current protocol/input hashes, agreed exact production and
tuning budgets, and a common microbatch/accumulation setting. The launcher requires
the tuning budget to match the completed Transformer study: **50M tokens/trial**.
See the [joint report format](../comparison/README.md#why-production-training-is-not-ready-yet).

Once that report is available at `comparison/pilot.production.json`:

```bash
.venv/bin/python -m comparison.experiment_settings \
  --pilot-report comparison/pilot.production.json \
  --snapshot-file comparison/protocol.production.lock.json
bash transformer/model/run_production.sh comparison/protocol.production.lock.json
```

The joint path requires a production-ready lock and takes its exact budget and
batch settings from that lock. Its default output is
`transformer/runs/production_3seed/`; inspect it with
`.venv/bin/python -m transformer.model.production collect`. Preview the proposed
nine-run matrix without submitting via
`.venv/bin/python -m transformer.model.production plan`.

Both launcher paths accept an optional campaign directory as their second
argument. Reuse the same path and snapshot for recovery. Test/context/copy/BLiMP
evaluation is a separate step after checkpoint selection by validation.

## GPU setup

Use Linux, Python 3.12, an NVIDIA GPU, and these shared inputs:

| Input | Path from repository root |
|---|---|
| Token arrays and windows | `../dataset/processed/tokens/` |
| Trained tokenizer | `tokenizer/artifacts/` |

The [dataset guide](../dataset/README.md) explains preparation and
[cross-machine verification](../dataset/README.md#verify-data-across-machines).
Expected hashes are in
[`dataset/expected_outputs.lock.json`](../dataset/expected_outputs.lock.json).
The nine array hashes and tokenizer hash were confirmed on 2026-11-13.

Run setup where an allocated GPU is visible:

```bash
bash transformer/model/setup_gpu.sh
.venv/bin/python -m pytest transformer/model/tests -q
```

The repository's `requirements.txt` pins CPU PyTorch. The GPU setup script
installs **PyTorch 2.7.1 with CUDA 12.6**, resolves dependencies from PyPI, and
checks that CUDA is available. Commands in this guide use `.venv/bin/python`.

| Setup override | Default | Purpose |
|---|---|---|
| `TRANSFORMER_PYTHON` | `python3.12` | Python used to create `.venv/` |
| `PYTORCH_CUDA_INDEX` | `https://download.pytorch.org/whl/cu126` | Official CUDA wheel index |
| `TRANSFORMER_PIP_TIMEOUT` | `600` | pip socket timeout in seconds |
| `TRANSFORMER_PIP_RETRIES` | `10` | pip connection retries |

Downloads are cached in `.venv/pip-cache`; failed pip operations are retried up
to three times using cached downloads.

## Run an exploratory timing/training trial on one GPU

For a short trial inside an existing scheduler GPU allocation:

```bash
.venv/bin/python -m transformer.model.train --mode exploratory --size s \
  --token-dir ../dataset/processed/tokens \
  --budget-tokens 1000000 --microbatch-windows 16 \
  --learning-rate 0.0003 --dropout 0.1 --seed 101 \
  --run-dir transformer/runs/s/exploratory_1M_mb16_seed101
```

Choose size `s`, `m`, or `l`, and a fresh run directory per experiment. This
example uses **1M prediction tokens**, float32, microbatch 16 × accumulation 4,
exact token accounting, and validation-only checkpoint selection. A short trial
does not complete the shared six-model timing pilot. Measured timing and memory
are saved in `summary.json`.

## Model architecture

[`model.py`](model/model.py) implements a decoder-only Transformer: causal attention,
learned absolute positions, pre-layer normalization, GELU feed-forward blocks
with width 4× the model width, residual connections, and tied input/output token
embeddings.

| Size | Blocks | Width | Heads | Token-embedding parameters | Non-embedding parameters | Total parameters |
|---|---:|---:|---:|---:|---:|---:|
| S | 4 | 256 | 4 | 4,194,304 | 3,290,624 | 7,484,928 |
| M | 6 | 384 | 6 | 6,291,456 | 10,844,160 | 17,135,616 |
| L | 8 | 640 | 10 | 10,485,760 | 39,717,120 | 50,202,880 |

Counts use **16,384 vocabulary tokens** and **512 learned positions**. Tied
token/output weights count once; learned positions count as non-embedding
parameters for the protocol's 5% Transformer/LSTM matching check. The proposal's
7.3M/16.9M/49.8M totals are approximate.

Matrix weights start at normal(0, 0.02), normalization scales at one, and biases
at zero. The padding embedding starts at zero and remains trainable through the
tied output head.

Inputs are `input_ids`, `attention_mask`, and `position_ids`; output logits have
shape `[batch, time, 16384]`. Each independent window starts with BOS and resets
positions to zero, with at most 512 input positions. The attention mask describes
a nonempty, right-padded prefix; causal attention blocks future tokens, and the
loss mask excludes padding targets.

## Saved files and resume

Each training run saves:

| File | Contents |
|---|---|
| `run.json` | Settings, runtime versions, and input/code hashes |
| `metrics.jsonl` | Training and validation events |
| `summary.json` | Completion status, best validation score, parameter counts, timing, and memory |
| `best.pt` | Model weights at the lowest validation NLL |
| `final.pt` | Model weights at the final token budget |
| `latest.pt` | Model, optimizer, random generators, epoch, window cursor, token count, and schedule progress |

**For a direct trainer command**, repeat the original command with `--resume`.
**For a campaign or tuning study**, resubmit its launcher after the prior jobs
stop; it adds resume automatically and skips completed runs. Campaign checkpoints
are saved every 100 updates and at epoch/end. Per-run locks prevent duplicate
writers; `attempts/` records commands, Slurm/device mappings, exits, and retries.

Resume requires `latest.pt` and matching data, protocol, model/training code,
settings, and PyTorch/CUDA versions. Changed settings need a new run directory.
Without resume, the trainer rejects a nonempty directory. If a job fails before
its first checkpoint, investigate and use a new study/campaign directory,
retaining the failed evidence. Campaign jobs enable scheduler requeue, which
does not guarantee retries for time limits or training errors.

**Checkpoints (`*.pt`) are ignored by Git**; the logs, metrics, summaries and
attempt records under `transformer/runs/` are tracked. Model weights are published at
[huggingface.co/centenohugo/context-not-grammar](https://huggingface.co/centenohugo/context-not-grammar).
Evaluation outputs under `transformer/evaluation/runs/` are also ignored (see the
[evaluation guide](evaluation/README.md#results)).

## Tune size S on two GPUs

The completed study uses **seed 101**, **50M prediction tokens/trial**, float32,
and **microbatch 16 × accumulation 4**. The grid is:

- Learning rate: `[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]`.
- Dropout: `[0.0, 0.1]`, giving **12 trials**.

The grid was extended symmetrically on 2026-11-16 after the LSTM owner's boundary
optimum. All trials completed; **trial 04** won with LR **0.001**, dropout **0.0**,
best validation NLL **4.546444 / PPL 94.30** at 50M tokens. See its
[summary](runs/s/tuning_50M_seed101_6lr/trial_04/summary.json).
The selected LR/dropout transfers to M/L without extra tuning.

Selection uses lowest best-validation NLL, then grid order for ties. It waits
until all trials have completed or recorded failure; failed trials cannot win.
Investigate infrastructure failures before accepting selection. The production
launcher requires every trial to complete successfully. Test and BLiMP scores
are not used. Compare the LSTM tuning budget before making equal-budget claims.

Inspect the existing study:

```bash
.venv/bin/python -m transformer.model.tuning collect \
  --study-dir transformer/runs/s/tuning_50M_seed101_6lr
```

To reproduce in a new directory:

```bash
TUNE_ROOT="$PWD/transformer/runs/s/tuning_50M_seed101_repeat01"
.venv/bin/python -m transformer.model.tuning prepare \
  --study-dir "$TUNE_ROOT" --budget-tokens 50000000 --microbatch-windows 16
mkdir -p transformer/runs/slurm
tune_job_id=$(env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/tune_s.sbatch "$TUNE_ROOT")
squeue -j "$tune_job_id"
```

The array is `0-11%2`, one RTX 3090 per trial, with a two-hour limit per task.
Grid order is LR ascending, then dropout 0.0/0.1: tasks 0/1 use `1e-4`, tasks
10/11 use `3e-2`. Logs use `tune_s_JOBID_TASKID.out` and `.err` under
`transformer/runs/slurm/`; outputs are `trial_00` through `trial_11`.

Collect results after completion:

```bash
.venv/bin/python -m transformer.model.tuning collect --study-dir "$TUNE_ROOT" \
  > "$TUNE_ROOT/selection.json"
```

Resubmit the same study to recover, or select tasks using
`sbatch --array=4,9%2 transformer/model/tune_s.sbatch "$TUNE_ROOT"` with the same
`env -u` prefix shown above.

Preparation freezes the protocol, inputs, budget, and code. Repeating `prepare`
verifies an existing study; changed settings require a new directory. Tuning
wraps the existing trainer in `exploratory` mode and records its purpose in
`study.json`. It does not create a production-ready lock.

## Batch benchmark

Completed on **2026-11-16**, Slurm array **2606**, with all nine tasks successful.
Each size tested microbatches **16/32/64** for **2M tokens/task**, on RTX 3090,
float32, LR **0.001**, dropout **0.0**.

| Size | Tokens/s, batch 16 | Tokens/s, batch 32 | Tokens/s, batch 64 | Peak allocated GiB, batch 64 |
|---|---:|---:|---:|---:|
| S | 162,081 | 164,341 | 161,124 | 10.18 |
| M | 79,456 | 84,594 | 85,852 | 12.82 |
| L | 32,692 | 34,526 | 34,575 | 18.76 |

The selected common microbatch is **64 × accumulation 1**. Selection minimizes
summed S/M/L subprocess wall seconds per million tokens:
**69.02 (64), 69.12 (32), 71.29 (16)**, requiring at least 10% headroom based on
peak allocated GPU memory. Batches 32 and 64 were nearly tied; S alone was faster
with 32. This short study identifies the fastest observed common setting, without
establishing optimal speed or convergence equivalence.

Training rates exclude the first 10 warm-up updates, partial/final updates,
validation, saves, and logging; at least 20 full measured updates are required.
Subprocess wall time includes setup, input verification, validation, and saves.
Peak allocation is not reserved memory or total device use. GiB = bytes / 2³⁰;
MB = bytes / 10⁶.

See [full results](runs/batch_benchmark_20261116/performance.json) and the
[Transformer pilot contribution](runs/batch_benchmark_20261116/transformer_pilot.json)
for exact measurements, GPU/runtime identity, and input/code/artifact hashes.
The contribution has status `TRANSFORMER_ONLY`; add LSTM evidence at the agreed
setting before creating a joint report. The
[planned matrix](runs/production_3seed.plan.json) records the proposed nine runs.

<details>
<summary>Reproduce the batch benchmark</summary>

Use a new output directory:

```bash
BENCH="$PWD/transformer/runs/batch_benchmark_repeat01"
.venv/bin/python -m transformer.model.batch_benchmark prepare --benchmark-dir "$BENCH" \
  --tuning-study transformer/runs/s/tuning_50M_seed101_6lr
mkdir -p transformer/runs/slurm
env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/batch_benchmark.sbatch "$BENCH"
```

After all tasks finish:

```bash
.venv/bin/python -m transformer.model.batch_benchmark collect --benchmark-dir "$BENCH" \
  > "$BENCH/performance.json"
.venv/bin/python -m transformer.model.production export-pilot --benchmark-dir "$BENCH" \
  > "$BENCH/transformer_pilot.json"
```

</details>

## Completed microbatch-16 pilot

This earlier timing pilot completed on **2026-11-14**, Slurm job **2557**, running
S → M → L on one RTX 3090 in **6 min 29 s** (exit code 0). It used **5M tokens/size**
(162 updates), seed 101, float32, LR 0.0003, dropout 0.1, and **microbatch 16 ×
accumulation 4**. Runtime: Python 3.12.9, PyTorch 2.7.1+cu126, CUDA 12.6, driver
595.91.07, four CPU threads on `vishc-server-1`.

| Size | Prediction tokens/s | Peak allocated GiB | Final validation (s) | Resume checkpoint (MB) | Final validation NLL |
|---|---:|---:|---:|---:|---:|
| S | 157,637.18 | 2.71 | 0.593 | 89.90 | 6.833965 |
| M | 67,579.13 | 3.51 | 1.422 | 205.74 | 6.608971 |
| L | 24,843.05 | 5.44 | 3.909 | 602.57 | 6.501252 |

Rates use **151 full updates / 4,672,306 targets per size**, excluding 10 warm-up
updates and the final budget update, with the trainer's existing timer. Memory
covers the whole run, including validation. All sizes reached the exact budget
and validated on all 255,099 targets. The recorded audit confirmed hashes,
finite saved model/optimizer tensors, and empty Slurm stderr.

The [pilot report](runs/timing_mb16_job2557/transformer_pilot.json) retains exact
bytes, GPU UUID, protocol/input hashes, and source measurements. Supporting logs
and commands are in [the run directory](runs/timing_mb16_job2557/) and Slurm
[stdout](runs/slurm/pilot_2557.out)/[stderr](runs/slurm/pilot_2557.err).
Its status is `TRANSFORMER_ONLY`, with `production_ready: false`. Pilot NLL is
a short-run diagnostic. Different run lengths, settings, and warm-up treatment
prevent a controlled speedup comparison with the initial 250M-token runs.

<details>
<summary>Run the microbatch-16 timing pilot again</summary>

```bash
mkdir -p transformer/runs/slurm
pilot_job_id=$(env -u CUDA_VISIBLE_DEVICES -u GPU_DEVICE_ORDINAL \
  sbatch --parsable transformer/model/timing_pilot.sbatch)
squeue -j "$pilot_job_id"
tail -f "transformer/runs/slurm/pilot_${pilot_job_id}.out"
```

After completion, read
`transformer/runs/timing_mb16_job${pilot_job_id}/transformer_pilot.json`.
Optional Python arguments follow the batch-script filename, such as
`--budget-tokens 10000000`. Inside an existing GPU allocation, use:

```bash
.venv/bin/python -u -m transformer.model.timing_pilot \
  --output-dir transformer/runs/timing_mb16_repeat01
```

Each size runs in a fresh process. The pilot creates a new directory and a
current input-bound `protocol.prepared.lock.json`, retaining older locks and
artifacts. The original shared preparation lock predates the `same_target`
amendment and is not suitable for current joint production. Existing output
directories are rejected. This job has a one-hour limit and no automatic
resume/requeue; keep failed evidence and submit a new job to retry.

Match timing definitions with the LSTM report. If the training loop changes,
remeasure the implementation used for production.

</details>

## All results

Every training run, evaluation, timing study and tuning trial, generated on 2026-11-19 (UTC+8) from the saved records; the shared-manifest copy table was added on 2026-12-03. Links into `evaluation/runs/` point to the git-ignored outputs of the full evaluation.

### Training and evaluation results

The two copy-gain columns below come from the original Transformer evaluation
(`proposal_21`), which drew its **own** copy spans. For comparisons with the LSTM
and 5-gram, use the [shared-manifest copy gains](#copy-gain-on-the-shared-manifest).

| Experiment | Size | Seed | Status | Prediction tokens / budget | Learning rate | Dropout | Microbatch × accumulation | Best validation NLL / PPL | Final validation NLL / PPL | Test NLL (best / final) | Test PPL (best / final) | BLiMP accuracy % (best / final) | Context gain, nats (best / final) | Natural copy gain L=100, nats (best / final) | Random copy gain L=100, nats (best / final) | Same-target gain k=128, nats (best / final) | Distant-shuffle gain, nats (best / final) | Training tokens/s | Timing scope | Training seconds | Wall seconds / million tokens | Peak allocated GPU memory (GiB) | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer-only | L | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.196305 / 24.44 | 3.196400 / 24.44 | 3.208448 / 3.208527 | 24.74 / 24.74 | 64.65 / 64.38 | 0.7198 / 0.7198 | 1.6599 / 1.6400 | 7.5252 / 7.5838 | 0.0960 / 0.0963 | 0.1082 / 0.1077 | 32,602.87 | Whole run | 7,668.04 | — | 5.36 | [training](runs/transformer_only_250M_3seed_mb16_acc4/l/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/l/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/l/seed13/final_budget/summary.json) |
| Transformer-only | L | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.202195 / 24.59 | 3.202726 / 24.60 | 3.213158 / 3.213092 | 24.86 / 24.86 | 64.19 / 64.13 | 0.7150 / 0.7096 | 1.6284 / 1.6427 | 5.4634 / 5.9008 | 0.0983 / 0.0991 | 0.1088 / 0.1102 | 27,825.61 | Whole run | 8,984.53 | — | 5.36 | [training](runs/transformer_only_250M_3seed_mb16_acc4/l/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/l/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/l/seed37/final_budget/summary.json) |
| Transformer-only | L | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.187013 / 24.22 | 3.188410 / 24.25 | 3.198496 / 3.199932 | 24.50 / 24.53 | 63.07 / 62.93 | 0.7051 / 0.7116 | 1.5903 / 1.6266 | 6.8735 / 7.3774 | 0.0980 / 0.1000 | 0.1156 / 0.1133 | 32,444.02 | Whole run | 7,705.58 | — | 5.36 | [training](runs/transformer_only_250M_3seed_mb16_acc4/l/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/l/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/l/seed73/final_budget/summary.json) |
| Transformer-only | M | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.423616 / 30.68 | 3.424759 / 30.72 | 3.429449 / 3.430717 | 30.86 / 30.90 | 60.89 / 61.08 | 0.7021 / 0.7033 | 1.5391 / 1.5105 | 5.7652 / 5.7076 | 0.0963 / 0.0979 | 0.1242 / 0.1232 | 68,220.44 | Whole run | 3,664.59 | — | 3.47 | [training](runs/transformer_only_250M_3seed_mb16_acc4/m/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/m/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/m/seed13/final_budget/summary.json) |
| Transformer-only | M | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.421645 / 30.62 | 3.421645 / 30.62 | 3.427076 / 3.427076 | 30.79 / 30.79 | 62.18 / 62.18 | 0.6904 / 0.6904 | 1.5820 / 1.5820 | 6.4092 / 6.4092 | 0.0992 / 0.0992 | 0.1238 / 0.1238 | 63,306.36 | Whole run | 3,949.05 | — | 3.47 | [training](runs/transformer_only_250M_3seed_mb16_acc4/m/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/m/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/m/seed37/final_budget/summary.json) |
| Transformer-only | M | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.416055 / 30.45 | 3.416770 / 30.47 | 3.421464 / 3.422730 | 30.61 / 30.65 | 61.41 / 61.21 | 0.6828 / 0.6896 | 1.5389 / 1.5529 | 6.3699 / 6.4324 | 0.0996 / 0.0985 | 0.1258 / 0.1220 | 77,362.21 | Whole run | 3,231.55 | — | 3.47 | [training](runs/transformer_only_250M_3seed_mb16_acc4/m/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/m/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/m/seed73/final_budget/summary.json) |
| Transformer-only | S | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.729017 / 41.64 | 3.730930 / 41.72 | 3.726236 / 3.728219 | 41.52 / 41.60 | 59.40 / 59.14 | 0.6116 / 0.6078 | 1.0583 / 1.0356 | 2.1645 / 2.1736 | 0.0839 / 0.0840 | 0.0897 / 0.0907 | 127,910.47 | Whole run | 1,954.49 | — | 2.69 | [training](runs/transformer_only_250M_3seed_mb16_acc4/s/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/s/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/s/seed13/final_budget/summary.json) |
| Transformer-only | S | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.696340 / 40.30 | 3.696491 / 40.31 | 3.688996 / 3.690171 | 40.00 / 40.05 | 60.08 / 60.31 | 0.6447 / 0.6381 | 1.4460 / 1.4265 | 4.8138 / 4.9776 | 0.0979 / 0.0963 | 0.1073 / 0.1081 | 130,611.36 | Whole run | 1,914.08 | — | 2.69 | [training](runs/transformer_only_250M_3seed_mb16_acc4/s/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/s/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/s/seed37/final_budget/summary.json) |
| Transformer-only | S | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 16 × 4 | 3.677596 / 39.55 | 3.678915 / 39.60 | 3.673778 / 3.675665 | 39.40 / 39.47 | 59.27 / 59.37 | 0.6607 / 0.6676 | 1.3895 / 1.4459 | 3.2120 / 3.2906 | 0.0985 / 0.1011 | 0.1149 / 0.1121 | 157,528.28 | Whole run | 1,587.02 | — | 2.69 | [training](runs/transformer_only_250M_3seed_mb16_acc4/s/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb16/s/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb16/s/seed73/final_budget/summary.json) |
| Transformer-only | L | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.197021 / 24.46 | 3.197838 / 24.48 | 3.206656 / 3.209107 | 24.70 / 24.76 | 63.46 / 63.12 | 0.7103 / 0.7179 | 1.6216 / 1.6384 | 7.1797 / 7.5292 | 0.0990 / 0.0989 | 0.1083 / 0.1095 | 30,288.25 | Whole run | 8,254.03 | — | 18.80 | [training](runs/transformer_only_250M_3seed/l/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/l/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/l/seed13/final_budget/summary.json) |
| Transformer-only | L | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.207560 / 24.72 | 3.208693 / 24.75 | 3.217267 / 3.216928 | 24.96 / 24.95 | 62.84 / 62.60 | 0.7144 / 0.7151 | 1.6085 / 1.6227 | 6.1217 / 6.0743 | 0.0969 / 0.0965 | 0.1108 / 0.1093 | 29,822.19 | Whole run | 8,383.02 | — | 18.80 | [training](runs/transformer_only_250M_3seed/l/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/l/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/l/seed37/final_budget/summary.json) |
| Transformer-only | L | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.188073 / 24.24 | 3.189523 / 24.28 | 3.198799 / 3.200785 | 24.50 / 24.55 | 64.73 / 64.75 | 0.7130 / 0.7175 | 1.6109 / 1.6352 | 6.7581 / 7.1801 | 0.0966 / 0.0971 | 0.1078 / 0.1099 | 29,667.82 | Whole run | 8,426.64 | — | 18.80 | [training](runs/transformer_only_250M_3seed/l/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/l/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/l/seed73/final_budget/summary.json) |
| Transformer-only | M | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.423503 / 30.68 | 3.424903 / 30.72 | 3.428979 / 3.430701 | 30.85 / 30.90 | 62.34 / 62.63 | 0.7036 / 0.7023 | 1.5395 / 1.5069 | 5.6483 / 5.5653 | 0.0978 / 0.0992 | 0.1239 / 0.1217 | 72,759.53 | Whole run | 3,435.98 | — | 12.86 | [training](runs/transformer_only_250M_3seed/m/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/m/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/m/seed13/final_budget/summary.json) |
| Transformer-only | M | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.423024 / 30.66 | 3.423024 / 30.66 | 3.426580 / 3.426580 | 30.77 / 30.77 | 62.00 / 62.00 | 0.6940 / 0.6940 | 1.5843 / 1.5843 | 6.4490 / 6.4490 | 0.0989 / 0.0989 | 0.1239 / 0.1239 | 71,961.18 | Whole run | 3,474.10 | — | 12.86 | [training](runs/transformer_only_250M_3seed/m/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/m/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/m/seed37/final_budget/summary.json) |
| Transformer-only | M | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.415118 / 30.42 | 3.416080 / 30.45 | 3.421516 / 3.422125 | 30.62 / 30.63 | 60.98 / 60.55 | 0.6945 / 0.6967 | 1.5628 / 1.5765 | 6.2455 / 6.4241 | 0.0995 / 0.0990 | 0.1222 / 0.1252 | 67,066.16 | Whole run | 3,727.66 | — | 12.86 | [training](runs/transformer_only_250M_3seed/m/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/m/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/m/seed73/final_budget/summary.json) |
| Transformer-only | S | 13 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.723964 / 41.43 | 3.725636 / 41.50 | 3.720000 / 3.722288 | 41.26 / 41.36 | 59.01 / 58.93 | 0.6176 / 0.6139 | 1.1312 / 1.0982 | 2.6355 / 2.6238 | 0.0851 / 0.0870 | 0.0979 / 0.0965 | 143,121.24 | Whole run | 1,746.77 | — | 10.21 | [training](runs/transformer_only_250M_3seed/s/seed13/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/s/seed13/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/s/seed13/final_budget/summary.json) |
| Transformer-only | S | 37 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.696880 / 40.32 | 3.696880 / 40.32 | 3.690832 / 3.690832 | 40.08 / 40.08 | 60.43 / 60.43 | 0.6338 / 0.6338 | 1.4130 / 1.4130 | 4.8775 / 4.8775 | 0.0960 / 0.0960 | 0.1094 / 0.1094 | 143,707.22 | Whole run | 1,739.65 | — | 10.21 | [training](runs/transformer_only_250M_3seed/s/seed37/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/s/seed37/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/s/seed37/final_budget/summary.json) |
| Transformer-only | S | 73 | Complete | 250,000,000 / 250M | 0.001 | 0.0 | 64 × 1 | 3.677939 / 39.56 | 3.679255 / 39.62 | 3.673443 / 3.675493 | 39.39 / 39.47 | 59.28 / 59.40 | 0.6611 / 0.6672 | 1.3855 / 1.4452 | 3.1395 / 3.3408 | 0.0982 / 0.1010 | 0.1142 / 0.1120 | 133,956.07 | Whole run | 1,866.28 | — | 10.21 | [training](runs/transformer_only_250M_3seed/s/seed73/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/mb64/s/seed73/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/mb64/s/seed73/final_budget/summary.json) |
| Initial exploratory | S | 101 | Complete | 250M / 250M | 0.0003 | 0.1 | 2 × 32 | 4.110006 / 60.95 | 4.110006 / 60.95 | 4.093253 / 4.093253 | 59.93 / 59.93 | 57.21 / 57.21 | 0.5428 / 0.5428 | 1.0699 / 1.0699 | 1.5180 / 1.5180 | 0.0761 / 0.0761 | 0.0922 / 0.0922 | 56,818.05 | Whole run | 4,400.01 | — | 0.49 | [training](runs/s/exploratory_250M_seed101/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/initial/s/seed101/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/initial/s/seed101/final_budget/summary.json) |
| Initial exploratory | M | 101 | Complete | 250M / 250M | 0.0003 | 0.1 | 2 × 32 | 3.772511 / 43.49 | 3.773657 / 43.54 | 3.764875 / 3.764584 | 43.16 / 43.15 | 59.03 / 58.81 | 0.6217 / 0.6212 | 1.3125 / 1.3390 | 4.1516 / 4.2072 | 0.0936 / 0.0953 | 0.1033 / 0.1032 | 37,332.10 | Whole run | 6,696.65 | — | 0.73 | [training](runs/m/exploratory_250M_seed101/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/initial/m/seed101/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/initial/m/seed101/final_budget/summary.json) |
| Initial exploratory | L | 101 | Complete | 250M / 250M | 0.0003 | 0.1 | 2 × 32 | 3.452494 / 31.58 | 3.453102 / 31.60 | 3.452375 / 3.453522 | 31.58 / 31.61 | 60.65 / 61.21 | 0.6920 / 0.6930 | 1.5175 / 1.5586 | 6.8491 / 6.7346 | 0.1019 / 0.1023 | 0.1193 / 0.1205 | 16,153.18 | Whole run | 15,476.82 | — | 1.39 | [training](runs/l/exploratory_250M_seed101/summary.json) · [best eval](evaluation/runs/proposal_21/tasks/initial/l/seed101/best_validation/summary.json) · [final eval](evaluation/runs/proposal_21/tasks/initial/l/seed101/final_budget/summary.json) |
| Batch benchmark | S | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 16 × 4 | — | — | — | — | — | — | — | — | — | — | 162,081.43 | After warm-up | 10.37 | 10.72 | 2.69 | [report](runs/batch_benchmark_20261116/s_mb16/attempt_1794806926532507791/transformer_pilot.json) |
| Batch benchmark | S | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 32 × 2 | — | — | — | — | — | — | — | — | — | — | 164,341.41 | After warm-up | 10.23 | 10.66 | 5.21 | [report](runs/batch_benchmark_20261116/s_mb32/attempt_1794806917294340222/transformer_pilot.json) |
| Batch benchmark | S | 101 | Complete; common batch selected | 2M / 2M | 0.001 | 0.0 | 64 × 1 | — | — | — | — | — | — | — | — | — | — | 161,123.71 | After warm-up | 10.43 | 10.83 | 10.18 | [report](runs/batch_benchmark_20261116/s_mb64/attempt_1794806888615514897/transformer_pilot.json) |
| Batch benchmark | M | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 16 × 4 | — | — | — | — | — | — | — | — | — | — | 79,456.30 | After warm-up | 21.15 | 18.56 | 3.47 | [report](runs/batch_benchmark_20261116/m_mb16/attempt_1794806882470941934/transformer_pilot.json) |
| Batch benchmark | M | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 32 × 2 | — | — | — | — | — | — | — | — | — | — | 84,593.95 | After warm-up | 19.87 | 17.77 | 6.62 | [report](runs/batch_benchmark_20261116/m_mb32/attempt_1794806840022283298/transformer_pilot.json) |
| Batch benchmark | M | 101 | Complete; common batch selected | 2M / 2M | 0.001 | 0.0 | 64 × 1 | — | — | — | — | — | — | — | — | — | — | 85,852.31 | After warm-up | 19.58 | 17.69 | 12.82 | [report](runs/batch_benchmark_20261116/m_mb64/attempt_1794806797695560610/transformer_pilot.json) |
| Batch benchmark | L | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 16 × 4 | — | — | — | — | — | — | — | — | — | — | 32,692.28 | After warm-up | 51.41 | 42.01 | 5.36 | [report](runs/batch_benchmark_20261116/l_mb16/attempt_1794806797492295354/transformer_pilot.json) |
| Batch benchmark | L | 101 | Complete | 2M / 2M | 0.001 | 0.0 | 32 × 2 | — | — | — | — | — | — | — | — | — | — | 34,526.26 | After warm-up | 48.68 | 40.70 | 9.90 | [report](runs/batch_benchmark_20261116/l_mb32/attempt_1794806709112607453/transformer_pilot.json) |
| Batch benchmark | L | 101 | Complete; common batch selected | 2M / 2M | 0.001 | 0.0 | 64 × 1 | — | — | — | — | — | — | — | — | — | — | 34,575.05 | After warm-up | 48.61 | 40.51 | 18.76 | [report](runs/batch_benchmark_20261116/l_mb64/attempt_1794806709159186779/transformer_pilot.json) |
| Timing pilot | S | 101 | Complete | 5M / 5M | 0.0003 | 0.1 | 16 × 4 | — | 6.833965 / 928.87 | — | — | — | — | — | — | — | — | 157,637.18 | After warm-up | 29.64 | 8.79 | 2.71 | [report](runs/timing_mb16_job2557/transformer_pilot.json) |
| Timing pilot | M | 101 | Complete | 5M / 5M | 0.0003 | 0.1 | 16 × 4 | — | 6.608971 / 741.72 | — | — | — | — | — | — | — | — | 67,579.13 | After warm-up | 69.14 | 18.74 | 3.51 | [report](runs/timing_mb16_job2557/transformer_pilot.json) |
| Timing pilot | L | 101 | Complete | 5M / 5M | 0.0003 | 0.1 | 16 × 4 | — | 6.501252 / 665.97 | — | — | — | — | — | — | — | — | 24,843.05 | After warm-up | 188.07 | 49.16 | 5.44 | [report](runs/timing_mb16_job2557/transformer_pilot.json) |

### Copy gain on the shared manifest

TA follow-up: all model families are now scored on the **same** repetition samples.
The primary `mb16` Transformers were re-scored on the shared Copy(L) manifest of
[`comparison/copy_task.py`](../comparison/copy_task.py) (seed 2718, WikiText-103 test,
1,000 spans per source and length), the same manifest used by the LSTM and 5-gram.
Inputs are `[BOS]+A+A` (repeat) and `[BOS]+A+B` (control, an independent span `B`).
Copy gain = mean NLL of the first span minus mean NLL of the second span, in nats;
positive means the repeated span is easier.

| Size | Seed | Natural copy gain L=100, nats (best / final) | Control gain (best / final) | First four excluded (best / final) |
| --- | --- | --- | --- | --- |
| L | 13 | 1.6631 / 1.6431 | -0.4261 / -0.4249 | 1.7324 / 1.7129 |
| L | 37 | 1.6301 / 1.6451 | -0.4127 / -0.4262 | 1.6967 / 1.7148 |
| L | 73 | 1.6004 / 1.6350 | -0.4031 / -0.4184 | 1.6672 / 1.7037 |
| M | 13 | 1.5427 / 1.5161 | -0.3797 / -0.3735 | 1.6000 / 1.5746 |
| M | 37 | 1.5867 / 1.5867 | -0.3850 / -0.3850 | 1.6445 / 1.6445 |
| M | 73 | 1.5503 / 1.5631 | -0.3740 / -0.3751 | 1.6062 / 1.6201 |
| S | 13 | 1.0702 / 1.0461 | -0.3172 / -0.3159 | 1.1113 / 1.0869 |
| S | 37 | 1.4538 / 1.4333 | -0.3151 / -0.3145 | 1.4980 / 1.4788 |
| S | 73 | 1.3995 / 1.4541 | -0.3143 / -0.3141 | 1.4437 / 1.5000 |

Best-validation seed means are **1.3078 (S), 1.5599 (M) and 1.6312 (L)**. Every seed
is within 0.012 nats of its earlier value on Transformer-only spans
(1.0583/1.4460/1.3895, 1.5391/1.5820/1.5389, 1.6599/1.6284/1.5903), so the new
spans confirm the earlier result rather than change it.

- Summaries: [`results/shared_copy/mb16/`](evaluation/shared_copy/mb16/), one
  `summary.json` per size/seed/view, in the same schema as
  `lstm/results/*/copy/summary.json`.
- Provenance: [`results/shared_copy/index.json`](evaluation/shared_copy/index.json) records
  the Hugging Face dataset `centenohugo/context-not-grammar-copy-scores` (revision
  `8b0f0b8d`), the manifest hash, checkpoint hashes and per-target NLL hashes.
- Per-target NLLs (`[1000, 2L]` per source/length/condition) stay on Hugging Face.
- Produced by `transformer/evaluation/shared_copy.py` (PR #13); imported and verified
  by [`evaluation/shared_copy/import_shared_copy.py`](evaluation/shared_copy/import_shared_copy.py), which
  recomputes every gain from the per-target NLLs and matches each checkpoint to its
  training summary. Re-check with
  `python transformer/evaluation/shared_copy/import_shared_copy.py --check`.

### Size-S tuning

| Trial | Seed | Status | Prediction tokens | Updates | Learning rate | Dropout | Microbatch × accumulation | Best validation NLL | Best validation PPL | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 00 | 101 | Complete | 50,000,000 | 1,617 | 0.0001 | 0.0 | 16 × 4 | 5.914180 | 370.25 | [summary](runs/s/tuning_50M_seed101_6lr/trial_00/summary.json) |
| 01 | 101 | Complete | 50,000,000 | 1,617 | 0.0001 | 0.1 | 16 × 4 | 5.952900 | 384.87 | [summary](runs/s/tuning_50M_seed101_6lr/trial_01/summary.json) |
| 02 | 101 | Complete | 50,000,000 | 1,617 | 0.0003 | 0.0 | 16 × 4 | 5.227199 | 186.27 | [summary](runs/s/tuning_50M_seed101_6lr/trial_02/summary.json) |
| 03 | 101 | Complete | 50,000,000 | 1,617 | 0.0003 | 0.1 | 16 × 4 | 5.291914 | 198.72 | [summary](runs/s/tuning_50M_seed101_6lr/trial_03/summary.json) |
| 04 | 101 | **Selected** | 50,000,000 | 1,617 | 0.001 | 0.0 | 16 × 4 | 4.546444 | 94.30 | [summary](runs/s/tuning_50M_seed101_6lr/trial_04/summary.json) |
| 05 | 101 | Complete | 50,000,000 | 1,617 | 0.001 | 0.1 | 16 × 4 | 4.661616 | 105.81 | [summary](runs/s/tuning_50M_seed101_6lr/trial_05/summary.json) |
| 06 | 101 | Complete | 50,000,000 | 1,617 | 0.003 | 0.0 | 16 × 4 | 4.790328 | 120.34 | [summary](runs/s/tuning_50M_seed101_6lr/trial_06/summary.json) |
| 07 | 101 | Complete | 50,000,000 | 1,617 | 0.003 | 0.1 | 16 × 4 | 4.814863 | 123.33 | [summary](runs/s/tuning_50M_seed101_6lr/trial_07/summary.json) |
| 08 | 101 | Complete | 50,000,000 | 1,617 | 0.01 | 0.0 | 16 × 4 | 5.820429 | 337.12 | [summary](runs/s/tuning_50M_seed101_6lr/trial_08/summary.json) |
| 09 | 101 | Complete | 50,000,000 | 1,617 | 0.01 | 0.1 | 16 × 4 | 6.085196 | 439.31 | [summary](runs/s/tuning_50M_seed101_6lr/trial_09/summary.json) |
| 10 | 101 | Complete | 50,000,000 | 1,617 | 0.03 | 0.0 | 16 × 4 | 6.193571 | 489.59 | [summary](runs/s/tuning_50M_seed101_6lr/trial_10/summary.json) |
| 11 | 101 | Complete | 50,000,000 | 1,617 | 0.03 | 0.1 | 16 × 4 | 6.404502 | 604.56 | [summary](runs/s/tuning_50M_seed101_6lr/trial_11/summary.json) |

## Folder layout

```text
transformer/
├── README.md     this guide and every result
├── model/        model, shared trainer, tuning/benchmark/campaign launchers, CPU tests
├── evaluation/   final evaluation (proposal_21) and the shared-manifest copy results
└── runs/         training, tuning and timing records (checkpoints are not in git)
```

| Path | Contents |
|---|---|
| `model/model.py` | Transformer definition (sizes S/M/L); `from transformer.model import TransformerLM` |
| `model/train.py` | Shared trainer for both architectures: `python -m transformer.model.train` (`--architecture lstm` for the LSTM) |
| `model/tuning.py`, `model/tune_s.sbatch` | Size-S learning-rate/dropout study |
| `model/batch_benchmark.py`, `model/batch_benchmark.sbatch` | Microbatch 16/32/64 timing study |
| `model/timing_pilot.py`, `model/timing_pilot.sbatch` | Earlier microbatch-16 timing pilot |
| `model/production.py`, `model/production.sbatch`, `model/run_production.sh` | Nine-run campaign preparation, Slurm tasks and collection |
| `model/setup_gpu.sh` | CUDA `.venv/` setup |
| `model/tests/` | CPU tests: `.venv/bin/python -m pytest transformer/model/tests transformer/evaluation/tests -q` |
| `evaluation/evaluate.sh`, `evaluation/evaluate.sbatch`, `evaluation/*.py` | Final evaluation; outputs in the git-ignored `evaluation/runs/` |
| `evaluation/shared_copy/` | Copy on the shared manifest (18 summaries, `index.json`) and its verifying importer |
| `runs/transformer_only_250M_3seed_mb16_acc4/` | Primary `mb16` campaign records |
| `runs/transformer_only_250M_3seed/` | `mb64` batch-sensitivity campaign records |
| `runs/{s,m,l}/exploratory_250M_seed101/` | Initial single-seed runs |
| `runs/s/tuning_50M_seed101_6lr/` | Size-S tuning study |
| `runs/batch_benchmark_20261116/`, `runs/timing_mb16_job2557/` | Timing studies |
| `runs/slurm/` | Slurm stdout/stderr for every array (empty `.err` files record clean exits) |

**Layout change (2026-12-03).** The code moved from `transformer/*.py` into
`transformer/model/` and `transformer/evaluation/`. Saved records in `runs/` and in
the git-ignored `evaluation/runs/` keep the old paths (for example
`transformer/train.py`) and hash the code at its old location, so `collect`, resume
and evaluation `verify` on those finished campaigns report changed code. Their saved
results are unaffected. Start any new campaign or evaluation in a new directory.
Every `evaluation/*.py` file is part of the evaluation code hash; put new tools in a
subfolder such as `evaluation/shared_copy/`.
