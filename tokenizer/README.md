# Tokenizer

A byte-level BPE tokenizer shared by every model in the project (Transformer, LSTM, and
5-gram), so that per-token losses are directly comparable. The trained tokenizer is
stored in [`artifacts/`](artifacts/).

## Specification

Trained from scratch with Hugging Face Tokenizers 0.22.1:

```text
4 reserved tokens + 256 byte symbols + 16,124 learned merges = 16,384 token IDs
```

The vocabulary is learned only from the **28,472 WikiText-103 training articles**
(539,295,549 UTF-8 bytes), read in their saved order. Validation and test articles are
used only for checks after training; BLiMP is never used.

| Setting ([`config.json`](config.json)) | Value | Meaning |
|---|---|---|
| `vocab_size` | 16384 | Total IDs, including reserved tokens |
| `min_frequency` | 2 | Minimum pair frequency for a merge |
| `normalization` | `null` | Case, accents, whitespace, and Unicode are preserved |
| `add_prefix_space` | `false` | No space is inserted at the start of text |
| `use_regex` | `true` | ByteLevel pre-tokenization rules |
| `bpe_dropout` | `null` | Deterministic merges |
| `automatic_special_tokens` | `false` | BOS/EOS are added only when requested |
| `batch_size` | 64 | Articles per training batch (unrelated to model batch size) |
| `parallelism` | `false` | Single-threaded CPU training |

| Reserved token | ID | Use |
|---|---:|---|
| `<pad>` | 0 | Padding in model batches |
| `<bos>` | 1 | Start of every prediction window |
| `<eos>` | 2 | End of every article or scored sentence |
| `<unk>` | 3 | Fallback; never needed for the corpus |

A literal string such as `"<bos>"` in text is encoded as ordinary content, not as the
reserved ID. Padding, truncation, and window boundaries are handled by the
[dataset package](../dataset/README.md).

## Usage

```bash
python -m tokenizer.train      # train and verify (refuses to overwrite artifacts/)
python -m tokenizer.check      # re-verify an existing tokenizer
```

Training verifies the input data, learns merges, saves and reloads the tokenizer, and
checks exact round-trip recovery of every WikiText article together with Unicode,
whitespace, reserved-token, batch, and BOS/EOS test cases. Files are published only
after all checks pass.

To train a variant, copy `config.json`, change `vocab_size`, `min_frequency`, or
`batch_size`, and write to a new directory:

```bash
python -m tokenizer.train --config /path/to/config.json --output /path/to/new-tokenizer
```

Both commands accept `--data-root`; `tokenizer.check` accepts `--artifacts` to check a
copied tokenizer.

### Loading in Python

```python
from tokenizer.core import encode_text, load_tokenizer

tokenizer = load_tokenizer()
text = "Hello, world! Literal <bos> stays text."

ids = encode_text(tokenizer, text)
assert tokenizer.decode(ids, skip_special_tokens=False) == text

with_markers = encode_text(tokenizer, text, add_bos=True, add_eos=True)
assert with_markers == [1, *ids, 2]

batch_ids = [e.ids for e in tokenizer.encode_batch(["First.", "Second."], add_special_tokens=False)]
```

Always load through `load_tokenizer()`: it verifies the saved files against their
`PASS` check record and restores the setting that keeps literal reserved-token strings
as content, which `Tokenizer.from_file()` does not preserve in Tokenizers 0.22.1. A
copied tokenizer can be loaded with `load_tokenizer(Path("/path/to/artifacts"))`;
loading does not require the corpus.

## Verification results

The recorded check reports **PASS**: all 28,592 articles round-trip exactly, all 13 test
strings pass, and no reserved or unknown IDs occur in article content.

| Split | Content tokens | Tokens per word | Median article (tokens) | Longest article (tokens) |
|---|---:|---:|---:|---:|
| Train | 121,994,038 | 1.203 | 3,202 | 31,858 |
| Validation | 255,039 | 1.192 | 3,248.5 | 21,496 |
| Test | 291,650 | 1.209 | 3,176.5 | 16,962 |

A word is a whitespace-separated string. Counts exclude BOS, EOS, and padding.

## Saved files

Keep all eight files in `artifacts/` together.

| File | Contents |
|---|---|
| `tokenizer.json` | Complete tokenizer: pre-tokenization, vocabulary, merges, decoder |
| `vocab.json` | Token string → ID mapping |
| `merges.txt` | Merge rules in priority order |
| `config.json` | Configuration used for training |
| `special_tokens.json` | Reserved token names and IDs |
| `manifest.json` | Training date, source data, configuration, code and file checksums |
| `checks.json` | Verification status and the checksums of the checked files |
| `statistics.csv` | Per-split token counts, tokens per word, bytes per token, article-length percentiles |

In token strings, `Ġ` denotes a space byte in ByteLevel's printable mapping; decoding
restores the space. In `statistics.csv`, `article_tokens_p50` is the median article
length and `p0`/`p100` the minimum and maximum.
