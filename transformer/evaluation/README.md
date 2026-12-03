# Transformer evaluation

This package scores every retained Transformer checkpoint on the final evaluation suite.
It reads the shared data, tokenizer, and comparison modules without modifying them and
writes all outputs to a dedicated run directory (default:
`transformer/evaluation/runs/proposal_21/`, not tracked by Git). Results are summarized in
[transformer/README.md](../README.md#results).

## Scope

| Campaign | Runs | Role |
|---|---|---|
| `mb16` | S/M/L × seeds 13, 37, 73 | Primary results |
| `mb64` | S/M/L × seeds 13, 37, 73 | Batch-size sensitivity; never pooled with `mb16` |
| `initial` | S/M/L × seed 101 | Preliminary runs; excluded from inference |

Each run is scored in two views, `best_validation` (`best.pt`) and `final_budget`
(`final.pt`), giving 42 checkpoint tasks. Inference uses float32 with TF32 and dropout
disabled, a fresh BOS-initialized window for every input, and batch size 16.

## Metrics

| Metric | Definition |
|---|---|
| Test loss and perplexity | All 291,710 test targets, including EOS and short windows; summed loss divided by summed targets |
| Context gain | Mean loss at positions 1–32 minus 385–512 over the 542 complete test windows |
| Same-target intervention | The 69,376 targets at positions 385–512 scored with full history, the last 4/32/128 tokens, and full length with tokens beyond the last 128 shuffled |
| Repetition | Copy and control gains at L = 25, 50, 100, 200 on natural text and random token IDs, with and without the first four positions |
| BLiMP | All 67,000 pairs; summed log probability including EOS; overall, 12 groups, 67 paradigms; equal-length and length-normalized variants |
| Uncertainty | Article-cluster bootstrap (WikiText) and pair bootstrap (BLiMP), 10,000 replicates, reported separately from seed-level intervals |
| Resources | Parameter counts, training time, evaluation time, peak GPU memory, and an analytic training FLOPs estimate |

Truncated and shuffled histories apply the output head only to the last valid position,
which is equivalent to the full forward pass up to float32 rounding; smoke tests check
this against full logits on CPU and GPU.

The FLOPs estimate is `3 × windows × [layers × (24Td² + 4T²d) + 2TdV]` with T = 512,
counting a multiply–add as two operations and approximating the backward pass as twice
the forward pass. It covers dense matrix multiplications only.

Repetition gains used for comparisons with the LSTM and the 5-gram come from the shared
manifest; those summaries are stored in [`shared_copy/`](shared_copy/) and described in
[transformer/README.md](../README.md#repetition-task).

## Usage

```bash
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m transformer.evaluation prepare   # verify runs and persist all evaluation inputs
bash transformer/evaluation/evaluate.sh              # submit GPU smoke tests, then the full array
.venv/bin/python -m transformer.evaluation collect   # aggregate completed tasks
```

`prepare` verifies every run, the input, code, and runtime identities, and the checkpoint
hashes, then saves the ordered test targets, repetition spans, and encoded BLiMP pairs
before any scoring. `evaluate.sh` first submits two smoke tasks (sizes S and L); the full
array (`0-41%2`, at most two single-GPU jobs) starts only if both succeed. Each job requests
one 24 GB RTX 3090, four CPUs, 24 GiB of host memory, and a 24-hour limit.

To evaluate into a new directory:

```bash
bash transformer/evaluation/evaluate.sh "$PWD/transformer/evaluation/runs/proposal_21_repeat"
```

A CPU smoke test for one task:

```bash
.venv/bin/python -m transformer.evaluation smoke --device cpu --task-index 0
```

Completed stages are checksum-verified and skipped, same-target scoring is checkpointed
every 2,048 targets, and a per-checkpoint lock prevents concurrent writers, so
resubmitting the same array resumes unfinished work. Smoke-test outputs are written to
`smoke/` and are never treated as final results.

## Outputs

Each task directory `tasks/<campaign>/<size>/seed<seed>/<view>/` contains per-target test
losses, BLiMP pair scores, repetition losses, same-target condition scores, and a final
`summary.json` bound to the checkpoint hash and the training record. `collect` writes
`report.json`, `run_results.json`, `results.csv`, scaling and position-curve figures, and
`comparison_contract.json` to the evaluation directory.

## Cross-architecture comparison

`collect --comparison-bundle PATH` accepts LSTM results in the same schema as a Transformer
task summary and computes the paired hypothesis tests:

```json
{
  "architecture": "lstm",
  "evaluation_protocol_sha256": "<from comparison_contract.json>",
  "tokenizer_sha256": "<from comparison_contract.json>",
  "shared_manifest_hashes": {"test.npz": "...", "blimp.json": "...", "copy_natural_25.npz": "..."},
  "results": [
    {
      "size": "s", "seed": 13, "view": "best_validation",
      "checkpoint_sha256": "<checkpoint hash>", "validation_nll": 4.0,
      "metrics": {"test": {}, "copy": {}, "blimp": {}, "same_target": {}}
    }
  ]
}
```

The bundle must include every shared manifest hash and all three seeds at each size, and
`parameters.non_embedding` for the parameter-matching check. Hypothesis tests are computed
only from complete, seed-paired sets. The report's tables and tests are generated by
[`report/support/build_report_evidence.py`](../../report/support/build_report_evidence.py).

## Code integrity

Every `*.py` file directly in this directory is included in the evaluation code hash.
Changing, adding, or removing one causes verification of existing evaluation directories
to fail; place additional tools in a subdirectory such as `shared_copy/`.
