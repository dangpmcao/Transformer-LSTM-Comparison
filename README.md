# Context, Not Grammar? Transformers vs. LSTMs in Small-Scale Language Modeling

This repository contains the code, experiment protocol, run records, and report for a
controlled comparison of Transformer and LSTM language models, with a KenLM 5-gram
baseline. The study asks whether the Transformer's advantage in next-token prediction
comes from stronger use of context or from better grammatical judgment.

- **Report:** [report/build/report.pdf](report/build/report.pdf) (source: [report/report.tex](report/report.tex))
- **Model weights:** [huggingface.co/centenohugo/context-not-grammar](https://huggingface.co/centenohugo/context-not-grammar)
- **Repetition-task scores:** [huggingface.co/datasets/centenohugo/context-not-grammar-copy-scores](https://huggingface.co/datasets/centenohugo/context-not-grammar-copy-scores)

## Study design

| Component | Setting |
|---|---|
| Training data | WikiText-103 (raw), official train/validation/test splits, rebuilt into complete articles |
| Tokenizer | Shared byte-level BPE, 16,384 token IDs, trained on the training split only |
| Models | Transformer and two-layer LSTM at three sizes (≈7.5M, 17.1M, 50.2M parameters); non-embedding parameters matched within 0.2% |
| Baseline | KenLM interpolated modified Kneser–Ney 5-gram on the same token IDs |
| Training budget | Exactly 250M prediction tokens per run; seeds 13, 37, 73 |
| Evaluations | Test perplexity, position-based context gain, same-target context intervention, repetition (copy) task, BLiMP grammatical minimal pairs |

## Main results

Seed means at the validation-selected checkpoint.

| Model | Parameters | Test perplexity | BLiMP accuracy |
|---|---:|---:|---:|
| Transformer S | 7,484,928 | 40.31 | 59.6% |
| Transformer M | 17,135,616 | 30.75 | 61.5% |
| Transformer L | 50,202,880 | 24.70 | 64.0% |
| LSTM S | 7,479,680 | 56.58 | 62.2% |
| LSTM M | 17,127,516 | 44.57 | 63.0% |
| LSTM L | 50,194,640 | 42.55 | 62.1% |
| LSTM M, 4 layers (depth control) | 17,120,448 | 54.89 | 60.7% |
| KenLM 5-gram | 214,894,003 n-grams | 66.45 | 54.0% |

- **Context use.** On 69,376 fixed test targets, keeping only the last 128 tokens of
  history raises Transformer loss by 0.09–0.10 nats and LSTM loss by 0.01–0.02 nats;
  the 5-gram is exactly unchanged.
- **Repetition.** On identical repeated 100-token passages, Transformers improve by
  1.31–1.63 nats per token and LSTMs by 0.07–0.10.
- **Source of the gap.** On the same targets, the LSTM − Transformer loss gap is
  0.40 / 0.43 / 0.60 nats with full history and 0.09 / 0.10 / 0.21 with four tokens.
  History beyond 32 tokens accounts for a constant ≈0.23 nats at every size; the gap
  widens with size because larger Transformers use nearby tokens better.
- **Grammar.** BLiMP accuracy gaps (Transformer − LSTM) are −2.65, −1.48, and +1.85
  points; no size is shown equivalent within ±2 points. On equal-length pairs the gaps
  are −4.22, −3.29, and +0.52 points.

Detailed per-seed results are in the component guides listed below.

## Repository layout

| Directory | Contents | Guide |
|---|---|---|
| `dataset/` | Download, article reconstruction, encoding, prediction windows, batch loading | [dataset/README.md](dataset/README.md) |
| `tokenizer/` | Shared byte-level BPE tokenizer and its trained files | [tokenizer/README.md](tokenizer/README.md) |
| `comparison/` | Shared experiment protocol, evaluation tasks, BLiMP scorer, cross-model analyses | [comparison/README.md](comparison/README.md) |
| `transformer/` | Transformer model, shared trainer, launchers, evaluation, run records | [transformer/README.md](transformer/README.md) |
| `lstm/` | LSTM model, run queue, evaluation, run records and results | [lstm/README.md](lstm/README.md) |
| `ngram/` | KenLM 5-gram training and evaluation | [ngram/README.md](ngram/README.md) |
| `report/` | Report source, figures, compiled PDF, and the scripts that generate its tables | — |

## Installation

Requirements: Linux x86_64, Python 3.12 with `venv`, Bash, and several GB of free disk
space. Data preparation runs on CPU; training requires an NVIDIA GPU.

```bash
bash dataset/setup_environment.sh      # creates .venv/ with CPU PyTorch and pinned packages
source .venv/bin/activate
python -m pip check
```

If `python3.12` is not on `PATH`, set `STAGE1_PYTHON=/path/to/python3.12`. For GPU
training, use the CUDA environment described in
[transformer/README.md](transformer/README.md#gpu-environment). All commands run from
the repository root.

## Reproducing the results

### 1. Data and tokenizer

```bash
python -m dataset.download             # pinned sources, checksum-verified
python -m dataset.prepare              # reconstruct complete articles
python -m dataset.validate
python -m tokenizer.train              # skip if tokenizer/artifacts/ is present
python -m dataset.encode_articles
python -m dataset.build_windows
python -m dataset.check_model_inputs
```

Data is written to a sibling `../dataset/` directory by default; see
[dataset/README.md](dataset/README.md#custom-data-location) for other locations. Source
revisions and checksums are fixed in [dataset/sources.lock.json](dataset/sources.lock.json).

| Split | Articles | Prediction targets (incl. EOS) | Windows |
|---|---:|---:|---:|
| Train | 28,472 | 122,022,510 | 252,574 |
| Validation | 60 | 255,099 | 529 |
| Test | 60 | 291,710 | 602 |

### 2. Training

Both architectures use the same trainer. A single run with the selected settings:

```bash
python -m transformer.model.train --architecture transformer --size s \
  --budget-tokens 250000000 --microbatch-windows 16 \
  --learning-rate 0.001 --dropout 0.0 --seed 13 --run-dir runs/transformer_s_seed13
python -m transformer.model.train --architecture lstm --size s \
  --budget-tokens 250000000 --microbatch-windows 16 \
  --learning-rate 0.03 --dropout 0.1 --seed 13 --run-dir runs/lstm_s_seed13
```

The full three-seed campaigns are launched with
[transformer/model/run_production.sh](transformer/model/run_production.sh) and
`python -m lstm.queue production`; see the component guides for details. Retraining
all 18 main runs takes about 20 GPU-hours on 24 GB GPUs.

### 3. Report tables, figures, and follow-up analyses

```bash
# All report tables, statistical tests, and figures from the saved summaries (CPU, minutes)
python report/support/build_report_evidence.py --reuse-transformer-evaluation

# Same-target loss gap and BLiMP length / unseen-token controls (CPU, about 1 hour)
python report/support/ta_followup.py data
python report/support/ta_followup.py score --weights WEIGHTS_DIR
python report/support/ta_followup.py analyze
```

`WEIGHTS_DIR` must contain the nine primary Transformer checkpoints
(`transformer/transformer_only_250M_3seed_mb16_acc4/{s,m,l}/seed{13,37,73}/best.pt`) from
the model-weight repository. The follow-up script verifies every recomputed value that
already appears in the report before computing new ones, and writes
`report/support/ta_followup/results.json`.

## Tests

```bash
python -m pytest dataset/tests tokenizer/tests comparison/tests lstm/tests ngram/tests -q
python -m pytest transformer/model/tests transformer/evaluation/tests -q
```

Creation commands never overwrite existing outputs. To verify existing data instead of
rebuilding it:

```bash
python -m dataset.encode_articles --check
python -m dataset.build_windows --check
python -m comparison.experiment_settings --check
```

## Data and licenses

| Dataset | Source | Use | License |
|---|---|---|---|
| WikiText-103 (`wikitext-103-raw-v1`) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) | Training, validation, test | CC BY-SA |
| BLiMP | [alexwarstadt/blimp](https://github.com/alexwarstadt/blimp) | Final grammar evaluation only | CC BY 4.0 |

Attribution records are written to `ATTRIBUTION.json` in the data directory. The
released models are research artifacts for analysis, not for text generation.

## Authors

Cao Pham Minh Dang and Hugo Centeno Sanz. COMP 4221: Intro to NLP, Fall 2026.
