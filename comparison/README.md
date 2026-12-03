# Experiment protocol and shared evaluation

This package defines how the Transformer and LSTM are compared and implements the
evaluation tasks that every model shares. The protocol is specified in
[`protocol.yaml`](protocol.yaml); a **settings snapshot** binds that protocol to the
exact tokenizer, token arrays, window indexes, and code it was used with.

## Shared training protocol

| Area | Setting |
|---|---|
| Tokenizer | Shared 16,384-ID byte-level BPE |
| Examples | Independent windows of up to 512 targets; never cross an article boundary |
| Sequence markers | BOS at each window; one EOS per article; padding excluded from loss and budget |
| Model state | Positions and LSTM hidden/cell states reset at every window |
| Data order | Identical seeded shuffle for both architectures (NumPy PCG64, `SeedSequence([seed, epoch])`) |
| Seeds | Runs 13, 37, 73; tuning seed 101 |
| Batch | 64 windows per update (microbatch 16 × 4 gradient-accumulation steps) |
| Precision | float32 |
| Optimizer | AdamW, β = (0.9, 0.95), ε = 1e-8, weight decay 0.1 (not on biases or normalization parameters) |
| Schedule | 1% linear warm-up, cosine decay to 10% of peak, driven by consumed prediction tokens |
| Gradient clipping | Global norm 1.0 after loss normalization |
| Initialization | Matrices N(0, 0.02), normalization scales 1, biases 0, LSTM forget-gate bias 1; LSTM token embedding U(−0.1, 0.1) ([rationale](../lstm/README.md#embedding-initialization)) |
| Hyperparameter search | 6 learning rates (1e-4 to 3e-2) × dropout {0, 0.1} = 12 trials per architecture at size S, 50M prediction tokens each |
| Larger sizes | Reuse the size-S selection without further tuning |
| Training budget | Exactly 250M prediction tokens per run |
| Checkpoint selection | Lowest validation loss; ties go to the earlier checkpoint |
| Validation schedule | Start, every 1M prediction targets, and end of training |
| Parameter matching | Tied embeddings, equal embedding width, non-embedding parameters within 5% of the Transformer |

The production values (250M training tokens, 50M tuning tokens, microbatch 16 ×
accumulation 4) are frozen in the production snapshot archived in
[`lstm/runs/production/snapshot/`](../lstm/runs/production/snapshot/), together with the
joint timing report built by [`joint_pilot.py`](joint_pilot.py) and the exact
`protocol.yaml` it was created from.

## Settings snapshots

```bash
python -m comparison.experiment_settings           # create comparison/protocol.lock.json
python -m comparison.experiment_settings --check   # verify an existing snapshot
```

Creation verifies the tokenizer, token arrays, and window indexes, records their
identities and the shared code hashes, and never replaces an existing file. Snapshots are
not tracked by Git; archive each with the runs it describes. A production snapshot also
requires a measured timing report:

```bash
python -m comparison.experiment_settings --pilot-report /path/to/pilot.json \
  --snapshot-file comparison/protocol.production.lock.json
python -m comparison.experiment_settings --check --require-ready
```

The timing report must have `status: "PASS"`, a `hardware` description, matching
`protocol_sha256`, `token_manifest_sha256`, and `window_manifest_sha256`, six
`measurements` (Transformer and LSTM at S/M/L with positive throughput, peak memory,
validation time, and checkpoint size), and a `settings` object whose
`microbatch_windows × gradient_accumulation_steps` equals 64. Data identity across
machines is established by the reference hashes in
[`dataset/expected_outputs.lock.json`](../dataset/expected_outputs.lock.json).

## Loss and token accounting

| Function (`dataset.model_inputs`) | Returns |
|---|---|
| `compute_masked_cross_entropy(logits, targets, loss_mask)` | Summed natural-log loss and the number of valid targets |
| `limit_loss_mask_to_budget(loss_mask, remaining_tokens)` | A mask that keeps only the remaining budget, in batch-major order |

Mean loss is total loss divided by total valid targets, summed over all batches before
dividing; perplexity is its exponential. With gradient accumulation, the loss is
normalized by the valid-target count of the whole update before clipping. EOS counts
toward the budget; BOS and padding do not. The final update stops at the exact budget.

## Evaluation tasks

| Task | Definition | Module |
|---|---|---|
| Test perplexity | Mean loss over all 291,710 test targets | model evaluators |
| Context gain | Mean loss at positions 1–32 minus 385–512, over the 542 complete test windows | model evaluators |
| Same-target intervention | The 69,376 targets at positions 385–512, scored with full history, the last 4/32/128 tokens, or full length with tokens beyond the last 128 shuffled | [`same_target.py`](same_target.py) |
| Repetition (copy) | `[BOS]+A+A` versus control `[BOS]+A+B`; gain = mean loss of the first span minus the second; L ∈ {25, 50, 100, 200}, 1,000 examples per length and source, seed 2718 | [`copy_task.py`](copy_task.py) |
| Grammar | BLiMP summed log probability including EOS; strict comparison, ties incorrect | [`blimp_scorer.py`](blimp_scorer.py) |
| Architecture gap | LSTM − Transformer loss on the same targets under each history condition | [`context_gap.py`](context_gap.py) |

Target manifests and sampled spans are generated once and saved before any model is
scored, so every model is evaluated on identical inputs. Statistical tests treat training
runs as replication units, paired by seed, with Holm correction within the planned test
families and a ±2-point two-one-sided-tests (TOST) margin for grammar equivalence. Test
and BLiMP scores never select hyperparameters or checkpoints.

```bash
python -m comparison.same_target --split test   # persist the same-target manifest
python -m comparison.copy_task                  # persist the repetition-task manifest
python -m comparison.context_gap                # architecture gap from saved summaries
```

### Scoring a model on BLiMP

```python
from comparison.blimp_scorer import evaluate_blimp, neural_window_scorer

model.eval()
score = neural_window_scorer(lambda batch: model(batch["input_ids"]), device="cuda", batch_size=64)
summary = evaluate_blimp(score, "results/blimp/transformer_s_seed13", model_label="transformer_s_seed13")
print(summary["primary"]["overall"]["accuracy"])
```

The adapter receives the same batch fields as the dataset loader, padded to the longest
sentence in the batch, and must return logits `[batch, time, vocab]` (an LSTM must create
fresh zero states on every call). Non-neural models can supply any function that maps
target-ID windows to summed natural-log probabilities. Each output directory is new and
contains:

| File | Contents |
|---|---|
| `summary.json` | Accuracy overall, for 12 groups and 67 paradigms, for equal-length pairs and length-normalized scores; tie and over-length counts; input hashes |
| `pairs.jsonl` | Per-pair scores, token counts, and decisions |

## Utilities

```bash
python -m comparison.status --watch 60     # progress table for all runs under lstm/runs and transformer/runs
```

## Tests

```bash
python -m pytest comparison/tests -q
```

Tests use synthetic corpora and invented timing records in temporary directories.
