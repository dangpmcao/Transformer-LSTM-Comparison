# Dataset preparation

This package downloads the source corpora, reconstructs WikiText-103 articles, encodes
them with the shared tokenizer, and builds the fixed-length prediction windows used by
both neural models. It contains code only; downloaded and generated data are written to
an external data directory (default: `../dataset/` relative to the repository root).

```text
source files → complete articles → token IDs → prediction windows → batches
```

BLiMP is downloaded and verified by the same commands but is reserved for final grammar
evaluation. It is never used to fit the tokenizer, train a model, or select settings.

## Sources

| Dataset | Source and revision | Files |
|---|---|---|
| WikiText-103 | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3` | Four Parquet shards (train, validation, test) and the source README |
| BLiMP | [alexwarstadt/blimp](https://github.com/alexwarstadt/blimp), commit `3e56b06fcabca9b30822fc66435fca6b1aa40bb1` | 67 JSONL paradigms of 1,000 minimal pairs each, and the source README |

[`sources.lock.json`](sources.lock.json) records every download URL, file size, and
checksum. The raw WikiText variant is used because the `.tokens` variant has already
replaced rare words with unknown-token markers.

## Usage

Run from the repository root with the project environment active.

```bash
python -m dataset.download            # fetch pinned files; resume and verify checksums
python -m dataset.prepare             # reconstruct articles; record duplicates and BLiMP groups
python -m dataset.validate            # independent verification → validation.json (status: PASS)
```

Then train or reuse the tokenizer ([tokenizer/README.md](../tokenizer/README.md)) and build
the model inputs:

```bash
python -m dataset.encode_articles     # token IDs + one EOS per article
python -m dataset.build_windows       # prediction-window indexes
python -m dataset.check_model_inputs  # end-to-end check on one real article
```

## Article reconstruction

Source rows are joined into complete articles. Case, accents, whitespace, Unicode,
section headings, and table or equation fragments are preserved, and the official
splits are kept unchanged.

| Split | Source rows | Articles |
|---|---:|---:|
| Train | 1,801,350 | 28,472 |
| Validation | 3,760 | 60 |
| Test | 4,358 | 60 |

BLiMP's 67 paradigms are mapped to 12 phenomenon groups in `paradigm_groups.json`;
the original pairs and labels are not modified.

## Prediction windows

Encoding stores each article's content token IDs followed by one end-of-sequence token
(EOS). Each article is then split into non-overlapping **prediction windows** of up to
512 targets. A window never crosses an article boundary and always starts from a
beginning-of-sequence token (BOS) with fresh model state.

```text
Stored article IDs:  [A, B, C, EOS]

Model input:         [BOS, A, B, C,   PAD, ...]
Targets:             [A,   B, C, EOS, PAD, ...]
Loss mask:           [1,   1, 1, 1,   0,   ...]
```

Padding contributes neither loss nor budget. An article with exactly 512 content tokens
places its EOS in a separate one-target window.

| Split | Content tokens | Prediction targets (incl. EOS) | Windows |
|---|---:|---:|---:|
| Train | 121,994,038 | 122,022,510 | 252,574 |
| Validation | 255,039 | 255,099 | 529 |
| Test | 291,650 | 291,710 | 602 |

The two token counts differ by exactly the number of articles. The input check runs one
real training article through tokenization, windowing, batching, loss, and gradient
computation for batch sizes 1 and 2, and verifies shifted targets, position resets, and
fresh LSTM states.

## Loading batches

```python
from dataset.common import DEFAULT_DATA_ROOT
from dataset.model_inputs import NextTokenWindowDataset, create_batch_loader

windows = NextTokenWindowDataset(DEFAULT_DATA_ROOT / "processed/tokens", "train")
loader = create_batch_loader(windows, batch_size=2, training=True, seed=13, epoch=0)
batch = next(iter(loader))
assert batch["input_ids"].shape == (2, 512)
```

| Field | Description |
|---|---|
| `input_ids` | Model input tokens |
| `target_ids` | Next-token targets |
| `loss_mask` | Positions counted in the loss and the token budget |
| `attention_mask` | Real positions versus padding (causality is enforced by the model) |
| `position_ids` | Positions 0–511, restarted in every window |
| `window_id` | Stable example identifier, e.g. `train:000000:000000512` |

Training order is a reproducible shuffle keyed by run seed and epoch. Validation and
test windows are always in article order; use `training=False`. Loss normalization and
budget handling are described in [comparison/README.md](../comparison/README.md).

## Output layout

`<split>` is `train`, `validation`, or `test`.

```text
../dataset/
├── raw/
│   ├── wikitext103_raw/                 # original Parquet shards
│   └── blimp/data/                      # original BLiMP JSONL files
├── processed/
│   ├── articles/<split>.jsonl           # complete articles with metadata
│   ├── articles/<split>.manifest.json   # article metadata without text
│   ├── blimp/paradigm_groups.json       # paradigm → phenomenon group
│   ├── duplicates.json                  # duplicate-article report
│   └── tokens/
│       ├── <split>.tokens.npy           # uint16 content IDs + EOS per article
│       ├── <split>.offsets.npy          # uint64 article boundaries (article_count + 1 values)
│       ├── manifest.json                # counts, hashes, source identity
│       ├── checks.json                  # model-input check result
│       └── windows/
│           ├── <split>.windows.npy      # rows of (article_index, target_start, valid_targets)
│           └── manifest.json
├── downloads.json                       # verified downloads
├── manifest.json                        # prepared-data inventory
├── validation.json                      # verification result
└── ATTRIBUTION.json                     # sources and license statements
```

Each article record contains `article_id` (e.g. `train:000000`), `split`, `title`,
`text`, the source-row range `row_start`/`row_end` (end exclusive), `heading_row`, and
`text_sha256`. Offsets `[0, 4, 9]` mean article 0 occupies token positions `[0:4]` and
article 1 occupies `[4:9]`. Arrays are memory-mapped, so the corpus is never loaded into
RAM in full.

## Custom data location

```bash
python -m dataset.download         --data-root /path/to/data
python -m dataset.prepare          --data-root /path/to/data
python -m dataset.validate         --data-root /path/to/data
python -m dataset.encode_articles  --data-root /path/to/data
python -m dataset.build_windows    --token-dir /path/to/data/processed/tokens
python -m dataset.check_model_inputs --data-root /path/to/data \
  --token-dir /path/to/data/processed/tokens
```

`tokenizer.train` also accepts `--data-root`. Encoding and the input check accept
`--tokenizer-dir`; window construction accepts `--output-dir`; the input check accepts
`--window-dir` and `--report-file`.

## Verification

```bash
python -m dataset.encode_articles --check
python -m dataset.build_windows --check
python -m pytest dataset/tests -q
```

Token and window outputs are never overwritten. Downloads verify existing files and
resume partial ones. After regenerating upstream files, recheck downstream outputs and
create a new experiment-settings snapshot.

### Cross-machine verification

[`expected_outputs.lock.json`](expected_outputs.lock.json) records the size and SHA-256
of all nine token, offset, and window arrays and of the tokenizer. From the data
directory's `processed/` folder:

```bash
sha256sum tokens/*.npy tokens/windows/*.npy
```

and from the repository root, `sha256sum tokenizer/artifacts/tokenizer.json`. Manifest
files embed creation timestamps, so their hashes are expected to differ between
otherwise identical preparations.

### Known properties of the source data

- One article appears in both the training and test splits. It is retained to preserve
  the official splits.
- Seven BLiMP pairs have identical grammatical and ungrammatical sentences; they are
  retained and counted as ties.
- WikiText's metadata and description state different license versions; both statements
  are preserved in `ATTRIBUTION.json`.

## Module reference

| File | Purpose |
|---|---|
| `setup_environment.sh` | Create `.venv/` and install pinned packages |
| `sources.lock.json` | Pinned source URLs, revisions, sizes, checksums |
| `expected_outputs.lock.json` | Reference hashes for cross-machine verification |
| `download.py`, `prepare.py`, `validate.py` | Download, article reconstruction, verification |
| `encode_articles.py`, `encode.py` | Token-array creation and checking |
| `build_windows.py`, `windows.py` | Prediction-window indexes and dataset class |
| `check_model_inputs.py`, `check_inputs.py` | End-to-end input and loss check |
| `model_inputs.py` | Public dataset, batch-loader, loss, and LSTM-state API |
| `common.py` | Shared paths, JSON I/O, checksums |
| `environment.py` | Optional environment report (`python -m dataset.environment`) |
| `tests/` | Unit and command-line integration tests on synthetic data |
