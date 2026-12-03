# Transformer-LSTM-Comparison

**Context, Not Grammar?** compares Transformers, LSTMs, and a 5-gram language
model: how much does context help them predict text and recognize English grammar?

**Status (2026-12-03): all training and final evaluation are complete.** The main
experiment has 18 runs: Transformer and LSTM, sizes S/M/L (about 7.5M, 17.1M and
50.2M parameters), and seeds 13/37/73. Each run predicts 250M training tokens.
The 5-gram baseline is also evaluated. The write-up is in
[report/report.tex](report/report.tex), and the compiled PDF is
[report/build/report.pdf](report/build/report.pdf).

Main findings (validation-selected checkpoints, means over three seeds):

- Transformers have lower test perplexity at every size: 40.31 / 30.75 / 24.70,
  against 56.58 / 44.57 / 42.55 for LSTMs.
- Transformers use context more strongly. Removing history beyond 128 tokens
  increases their loss by 0.09–0.10 nats, against 0.01–0.02 for LSTMs. On repeated
  passages they gain 1.31–1.63 nats, against 0.07–0.10 for LSTMs.
- On the same 69,376 test targets, the LSTM − Transformer loss gap is 0.40 / 0.43 /
  0.60 nats with full history and 0.09 / 0.10 / 0.21 with only the last 4 tokens.
  History beyond 32 tokens accounts for a constant ≈0.23 nats at every size, so the
  gap grows because larger Transformers use the nearest tokens better.
- BLiMP gaps (Transformer minus LSTM) are −2.65, −1.48 and +1.85 points. No size
  establishes equivalence within ±2 points. On equal-length pairs they are −4.22,
  −3.29 and +0.52 points.

Model weights: [huggingface.co/centenohugo/context-not-grammar](https://huggingface.co/centenohugo/context-not-grammar)
Shared copy-task sequences and per-token losses:
[huggingface.co/datasets/centenohugo/context-not-grammar-copy-scores](https://huggingface.co/datasets/centenohugo/context-not-grammar-copy-scores)

## Rebuild the report and the TA follow-up analyses

```bash
# Tables, tests and figures from the saved summaries (CPU, minutes)
python report/support/build_report_evidence.py --reuse-transformer-evaluation

# Same-target gap and BLiMP length/`?` controls (TA follow-up; CPU, about 1 hour).
# Needs the nine mb16 best.pt files from the model-weight repository under WEIGHTS.
python report/support/ta_followup.py data
python report/support/ta_followup.py score --weights WEIGHTS
python report/support/ta_followup.py analyze
```

`ta_followup.py` rescores the released Transformer weights with the project's own
tokenizer, test windows and BLiMP scorer, and checks every value already in the
report (test loss, context gain, BLiMP accuracy) before using new ones. Its outputs
are in `report/support/ta_followup/` (`results.json` and one `summary.json` per run).
The LSTM side of the same-target gap is also available from
[`comparison/context_gap.py`](comparison/context_gap.py).

## Current 5-gram results

KenLM 5-gram (interpolated modified Kneser–Ney, no pruning) trained on the same
WikiText-103 train token IDs as the neural models. It sees at most four previous
tokens, so it is the "no long context" reference. Final evaluation is complete.

| Model | n-gram entries | Validation NLL | Validation perplexity | Test perplexity | BLiMP accuracy |
|---|---:|---:|---:|---:|---:|
| 5-gram | 214,894,003 | 4.198703 | 66.60 | 66.45 | 54.0% |

The [5-gram guide](ngram/README.md#results) has the same-target ablation,
Copy(L), BLiMP groups and the findings log.

## Current LSTM results

Production runs: 250,000,000 prediction tokens per run, seeds 13/37/73, lr 3e-2,
dropout 0.1. Values are **seed means of the best-validation checkpoint**
(protocol selection rule); final evaluation is complete. M deep seed 37 diverged
and is reported as diverged; the declared sensitivity rerun of M deep at lr 1e-2
is shown in the last row.

| Model | Parameters | Seeds | Validation NLL | Validation perplexity | Test perplexity | BLiMP accuracy |
|---|---:|---:|---:|---:|---:|---:|
| LSTM S | 7,479,680 | 3 | 4.006771 | 54.97 | 56.58 | 62.2% |
| LSTM M | 17,127,516 | 3 | 3.766043 | 43.21 | 44.57 | 63.0% |
| LSTM M deep (4 layers) | 17,120,448 | 2 | 3.967775 | 53.03 | 54.89 | 60.7% |
| LSTM L | 50,194,640 | 3 | 3.710715 | 41.04 | 42.55 | 62.1% |
| LSTM M deep, lr 1e-2 (sensitivity) | 17,120,448 | 3 | 3.974150 | 53.21 | 55.04 | 60.4% |

Perplexities are means of the per-seed perplexities. Parameter counts are
matched to the Transformer within 0.2% (non-embedding). The
[LSTM guide](lstm/README.md#final-evaluation-test-2026-11-18) has per-seed
values, the same-target ablation, Copy(L), BLiMP with and without the 8
paradigms that contain the unseen bare `?`, and the final-budget view.

## Current Transformer results

Primary campaign (`mb16`): 250,000,000 prediction tokens per run, seeds 13/37/73,
lr 1e-3, dropout 0.0, microbatch 16 × accumulation 4. As for the LSTM, values are
**seed means of the best-validation checkpoint**. Final evaluation is complete.

| Model | Parameters | Seeds | Validation NLL | Validation perplexity | Test perplexity | BLiMP accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Transformer S | 7,484,928 | 3 | 3.700984 | 40.50 | 40.31 | 59.6% |
| Transformer M | 17,135,616 | 3 | 3.420439 | 30.58 | 30.75 | 61.5% |
| Transformer L | 50,202,880 | 3 | 3.195171 | 24.42 | 24.70 | 64.0% |

Lower NLL and perplexity mean better next-token prediction. The
[Transformer guide](transformer/README.md#all-results) has the per-seed values,
the context-intervention and copy results, the `mb64` batch-sensitivity campaign
(never pooled with `mb16`), and the earlier exploratory seed-101 runs. Raw logs
and checkpoints are stored locally under `transformer/runs/`, which Git ignores
and a clone does not include.

## Start here

| What you need | Read |
|---|---|
| Download data, understand saved files, or load batches | [Dataset guide](dataset/README.md) |
| Train, load, or inspect the text tokenizer | [Tokenizer guide](tokenizer/README.md) |
| Understand experiment settings and the timing-trial requirement | [Experiment guide](comparison/README.md) |
| Build and train the Transformer on a GPU | [Transformer guide](transformer/README.md) |
| Train and evaluate the LSTM | [LSTM guide](lstm/README.md) |
| Train and evaluate the 5-gram baseline | [5-gram guide](ngram/README.md) |
| Read the research question and planned experiments | [Project proposal](report/proposal/proposal.pdf) |
| Read the final results and analysis | [Report](report/report.tex) ([PDF](report/build/report.pdf)) |

All commands below run from the repository root, the folder containing this file.

## Set up Python

Use Linux x86_64, **Python 3.12 with `venv` and pip**, Bash, internet access, and
several GB of free disk space. The current preparation steps run on CPU.

```bash
bash dataset/setup_environment.sh
source .venv/bin/activate
python -m pip check
```

The script installs [requirements.txt](requirements.txt), including Tokenizers
0.22.1 and CPU-only PyTorch. It expects `python3.12` on your PATH; otherwise use
`STAGE1_PYTHON=/path/to/python3.12 bash dataset/setup_environment.sh`.
Activate `.venv/` in every new terminal. GPU training uses the separately
validated [CUDA environment](transformer/README.md#run-an-exploratory-timingtraining-trial-on-one-gpu).

## Understand the data

| Dataset | Download source | Purpose |
|---|---|---|
| WikiText-103, `wikitext-103-raw-v1` | [Salesforce on Hugging Face](https://huggingface.co/datasets/Salesforce/wikitext) | Training text, validation text, and final test text |
| BLiMP, 67,000 sentence pairs | [alexwarstadt/blimp on GitHub](https://github.com/alexwarstadt/blimp) | Final grammar evaluation only |

The source versions and file checksums are fixed in
[dataset/sources.lock.json](dataset/sources.lock.json).

```text
parent/
├── Transformer-LSTM-Comparison/   # This repository
│   ├── dataset/                  # Python scripts, not the downloaded corpus
│   ├── tokenizer/artifacts/      # Trained text-to-token converter
│   └── comparison/               # Shared experiment settings
└── dataset/                      # Corpus and generated model inputs
    ├── raw/                      # Original downloads
    └── processed/                # Articles, token IDs, and window indexes
```

Each checkout uses its sibling `dataset/` folder automatically. To use another
location, follow the [custom data-path instructions](dataset/README.md#use-another-data-location).

## Prepare a new checkout

Download the original data, reconstruct articles, and verify them:

```bash
python -m dataset.download
python -m dataset.prepare
python -m dataset.validate
```

The tokenizer converts text to token IDs. The trained byte-level BPE tokenizer
has **16,384 IDs**, including padding/start/end/unknown tokens, and was fitted
only on **28,472 training articles**. Reuse `tokenizer/artifacts/` when supplied.
If that directory is absent, train it:

```bash
python -m tokenizer.train
```

Then convert articles to IDs, split them into model examples, check one article
end-to-end, and save the experiment settings:

```bash
python -m dataset.encode_articles
python -m dataset.build_windows
python -m dataset.check_model_inputs
python -m comparison.experiment_settings
```

A **prediction window** is one model example with up to 512 next-token targets.
It stays within one article, starts with a beginning token, and ignores padding
in the loss. Both neural models will use the same examples and training order.
See the dataset guide for a concrete input/target example and custom paths.

## Current preparation results

| Split | Articles | Prediction targets, including article-end tokens | Windows |
|---|---:|---:|---:|
| Train | 28,472 | 122,022,510 | 252,574 |
| Validation | 60 | 255,099 | 529 |
| Test | 60 | 291,710 | 602 |

The saved tokenizer check reports exact text recovery for all 28,592 articles.
The model-input check passes for batch sizes 1 and 2. These are data-correctness
results; model results are in the sections above.

The original settings snapshot in `comparison/` still records
`production_ready: false`. The joint timing pilot later produced a production
snapshot, archived in [lstm/runs/production/](lstm/runs/production/). It freezes
250M prediction tokens, 50M tuning tokens, microbatch 16 and accumulation 4, and
both main campaigns use these settings. The Transformer campaign ran through the
Transformer-only launcher, so its saved trainer mode is `exploratory`. The
[experiment guide](comparison/README.md#why-production-training-is-not-ready-yet)
has the details.

## Recheck existing work and share it

Creation commands refuse to replace existing tokenizer, token-array, window,
and settings-snapshot outputs. Verify existing outputs instead:

```bash
python -m dataset.encode_articles --check
python -m dataset.build_windows --check
python -m comparison.experiment_settings --check
python -m pytest dataset/tests tokenizer/tests comparison/tests -q
```

Share the source, requirements, source lock, and all eight files in
`tokenizer/artifacts/` to reuse the trained tokenizer. Create a fresh `.venv/` on
the other machine. The external corpus and generated inputs can be recreated;
archive the experiment settings snapshot with any future training runs.
