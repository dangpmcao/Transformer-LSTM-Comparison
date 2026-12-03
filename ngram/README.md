# 5-gram baseline (KenLM)

A KenLM 5-gram trained on the same WikiText-103 training token IDs as the neural models.
It conditions on at most four preceding tokens, so it serves as the no-long-context
reference: its predictions must be unaffected by any change to more distant history.

## Design

| Choice | Setting | Rationale |
|---|---|---|
| Training data | WikiText-103 train only (28,472 articles, 121,994,038 content tokens) | Same data as the neural models |
| Symbols | Shared 16,384-ID BPE; each ID is a KenLM word (e.g. `"523"`) | Per-token losses comparable across models |
| Smoothing | Interpolated modified Kneser–Ney (`lmplz -o 5`), no pruning | Standard KenLM estimator |
| Training unit | One line per article; KenLM `</s>` = article EOS | No spurious sentence ends inside articles |
| Evaluation start | Null context at every 512-target window | Matches the neural models' fresh state per window (see [Window start](#window-start-context)) |
| Log base | log10 × ln 10 → natural log | Same units as the neural models |

KenLM commit `4cb443e60b7bf2c0ddf3c745378f76cb59e254e5`; binary trie without
quantization (2.1 GB, 214,894,003 n-grams).

## Usage

```bash
nice -n 19 ionice -c3 python -m ngram.train --memory 16G               # about 7 minutes
nice -n 19 ionice -c3 python -m ngram.evaluate --split validation
nice -n 19 ionice -c3 python -m ngram.evaluate --split test --blimp
nice -n 19 ionice -c3 python -m ngram.same_target --split test        # after comparison.same_target
nice -n 19 ionice -c3 python -m ngram.copy_task                       # after comparison.copy_task
python -m pytest ngram/tests -q
```

Defaults: KenLM binaries in `../.tools/kenlm/build/bin`, the model in
`../models/ngram/kenlm_5gram_train/`, and outputs in `../results/ngram/`. Outputs are
never overwritten. Summaries are versioned in [`results/`](results/) and reference the
per-target detail files by SHA-256.

## Results

### Perplexity and position curve

| Metric | Validation | Test |
|---|---:|---:|
| Perplexity | 66.60 | 66.45 |
| Mean loss (nats/token) | 4.199 | 4.196 |
| Targets / windows | 255,099 / 529 | 291,710 / 602 |
| Out-of-vocabulary targets | 0 | 0 |
| Context gain (positions 1–32 minus 385–512) | 0.098 | 0.183 |
| Complete windows (short windows excluded) | 469 (60) | 542 (60) |

Test loss by position (complete windows): 8.09, 6.06, 4.82, and 4.28 at positions 1–4;
4.15 over 5–32; 4.19 over 33–384; 4.17 over 385–512. The entire context gain comes from
positions 1–4, where fewer than four tokens of history exist; from position 5 onward the
gain is −0.03.

### Same-target context intervention

On the 69,376 test targets of the shared manifest, mean loss is 4.1708 under every
condition (full history, last 4/32/128 tokens, distant shuffle). Per-target invariance
holds with a maximum deviation of exactly 0, confirming that the intervention changes
only history beyond the model's reach. On validation (60,032 targets), the loss is 4.2227
in every condition and equals the late-position mean of the window evaluation, an
independent check of history alignment.

### Repetition task

Shared manifest from [`comparison/copy_task.py`](../comparison/copy_task.py): 1,000
examples per length and source, seed 2718. Each example scores `[BOS]+A+A` (copy) and
`[BOS]+A+B` (control).

| Source | L | Copy gain | Control gain | Copy gain, positions 5+ |
|---|---:|---:|---:|---:|
| Natural text | 25 | −0.089 | −0.079 | 0.000 |
| Natural text | 50 | −0.044 | −0.043 | 0.000 |
| Natural text | 100 | −0.024 | −0.029 | 0.000 |
| Natural text | 200 | −0.012 | −0.011 | 0.000 |
| Random IDs | 25 | −0.055 | −0.057 | 0.000 |
| Random IDs | 50 | −0.028 | −0.020 | 0.000 |
| Random IDs | 100 | −0.014 | −0.004 | 0.000 |
| Random IDs | 200 | −0.007 | −0.004 | 0.000 |

The 5-gram does not copy. From position 5 of the repeated span it sees exactly the same
four tokens as in the first span, so the gain is exactly zero, an end-to-end check of
span alignment. The small negative values come from positions 1–4. Random-ID spans
include IDs never seen in training, which are scored as `<unk>`.

### BLiMP

Overall accuracy **54.0%** on 67,000 pairs (72 ties, including 7 identical pairs,
counted as incorrect). Equal-length pairs: 54.3% (50,019 pairs). Length-normalized:
53.1%. Excluding the eight paradigms with the unseen question-mark token: 55.2% (59,000
pairs).

| Group | Accuracy | Pairs |
|---|---:|---:|
| Anaphor agreement | 46.4% | 2,000 |
| Argument structure | 63.3% | 9,000 |
| Binding | 61.9% | 7,000 |
| Control/raising | 64.0% | 5,000 |
| Determiner–noun agreement | 58.6% | 8,000 |
| Ellipsis | 31.7% | 2,000 |
| Filler–gap dependency | 63.5% | 7,000 |
| Irregular forms | 60.2% | 2,000 |
| Island effects | 49.9% | 8,000 |
| NPI licensing | 30.5% | 7,000 |
| Quantifiers | 41.3% | 4,000 |
| Subject–verb agreement | 54.6% | 6,000 |

Per-paradigm accuracies are in `results/kenlm_5gram_train_blimp/summary.json`.

## Methodological notes

### Window start context

Because the model is trained with one line per article, KenLM's `<s>` symbol only ever
precedes an article heading (` = Title =`). Scoring evaluation windows from `<s>`
therefore penalizes the majority of windows, which begin mid-article:

| Window start | Position-1 loss from `<s>` | Position-1 loss from null context |
|---|---:|---:|
| Article start (60 windows) | 0.00 | 6.65 |
| Mid-article (469 windows) | 17.99 | 8.27 |

Starting from `<s>` would inflate the validation context gain from 0.098 to 0.325, about
three quarters of it from position 1 alone. All windows are therefore scored from the
null context (unigram probability at position 1), which the test
`test_windows_start_from_null_context_not_article_start` enforces.

### Position difficulty

Even without access to long context, the 5-gram's loss is higher at positions 385–512
(4.22 on validation) than at 5–32 (4.11): later positions within an article are
intrinsically harder. Early-versus-late loss differences therefore mix context use with
position difficulty, which motivates the same-target intervention, where the predicted
tokens are held fixed and only their history changes.

### Unseen question-mark token in BLiMP

A coverage check before BLiMP scoring found exactly one token ID absent from training:
the bare `?` (ID 34), which occurs in 15,000 BLiMP sentences. BLiMP attaches the mark to
the preceding word (`grin?`), whereas WikiText always separates punctuation (` ?`, ID
2885). Eight paradigms are affected: seven island and question paradigms, where both
sentences of a pair end in `?`, and `matrix_question_npi_licensor_present`, where only the
grammatical sentence does (5-gram accuracy 3.9%). The treatment was fixed before any
accuracy was computed: the original text is kept for every model, the token is scored as
`<unk>` by KenLM, and all models are reported with and without these eight paradigms. The
neural models are equally affected, since the corresponding embedding and output rows are
never trained.
