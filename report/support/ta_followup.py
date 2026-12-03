"""TA follow-up analyses (points 4 and 5), recomputed from the released Transformer weights.

Point 4 needs each Transformer's full-context loss on the 69,376 same-target tokens
(positions 385-512 of the 542 complete test windows). Point 5 needs per-paradigm and
equal-length BLiMP results for the Transformers. The original per-task files stayed on
the training server, so this script rescores the nine primary (`mb16`) best-validation
checkpoints from https://huggingface.co/centenohugo/context-not-grammar on CPU.

It reuses the project's own article reconstruction, tokenizer, window index and BLiMP
scorer, and checks every recomputed quantity that the report already contains (test
NLL, context gain, BLiMP overall/equal-length accuracy) before using new ones.

Run from the repository root (Linux, project venv):
    python report/support/ta_followup.py data
    python report/support/ta_followup.py score --weights /path/to/weights
    python report/support/ta_followup.py analyze
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from comparison.blimp_scorer import load_pairs, neural_window_scorer, score_pairs, summarize  # noqa: E402
from dataset.common import DEFAULT_DATA_ROOT, SOURCE_LOCK, read_json  # noqa: E402
from dataset.download import download_one  # noqa: E402
from dataset.prepare import iter_articles, iter_parquet_rows, validate_blimp  # noqa: E402
from dataset.windows import WINDOW_TARGETS, make_index  # noqa: E402
from tokenizer.core import SPECIAL_IDS, load_tokenizer  # noqa: E402
from transformer.model.model import TransformerConfig, TransformerLM  # noqa: E402

OUT = PROJECT / "report/support/ta_followup"
SIZES, SEEDS = ("s", "m", "l"), (13, 37, 73)
CAMPAIGN = "transformer/transformer_only_250M_3seed_mb16_acc4"
QUESTION_ID = 34  # bare "?" token, never a positive training target


def cmd_data(_: argparse.Namespace) -> None:
    root = DEFAULT_DATA_ROOT
    lock = read_json(SOURCE_LOCK)
    wanted = [s for s in lock["files"]
              if s["source"] == "blimp" or s["path"].endswith("test-00000-of-00001.parquet")]
    for spec in wanted:
        download_one(root, spec)  # verifies the pinned size and checksum
    validate_blimp(root, lock["blimp"], save_mapping=True)

    rows = list(iter_parquet_rows([root / "raw/wikitext103_raw/test-00000-of-00001.parquet"]))
    assert len(rows) == lock["wikitext"]["expected_rows"]["test"], len(rows)
    articles = list(iter_articles(iter(rows), "test"))
    assert len(articles) == 60, len(articles)
    tokenizer = load_tokenizer()
    tokens, offsets = [], [0]
    for enc in tokenizer.encode_batch([a["text"] for a in articles], add_special_tokens=False):
        tokens.extend(enc.ids + [SPECIAL_IDS["<eos>"]])
        offsets.append(len(tokens))
    tokens, offsets = np.asarray(tokens, dtype=np.int64), np.asarray(offsets, dtype=np.int64)
    index = make_index(offsets)
    full = int((index[:, 2] == WINDOW_TARGETS).sum())
    assert len(tokens) == 291_710 and len(index) == 602 and full == 542, (len(tokens), len(index), full)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "test_windows.npz", tokens=tokens, offsets=offsets, index=index)
    print(f"test: {len(tokens):,} targets, {len(index)} windows ({full} complete)")


def load_model(path: Path) -> TransformerLM:
    # Safe loading; the checkpoint records torch.__version__, a TorchVersion string.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    model = TransformerLM(TransformerConfig(**saved["identity"]["model"]))
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()


def window_nll(model: TransformerLM, data: dict, batch: int = 16) -> np.ndarray:
    """Per-target NLL [602, 512] for the standard test windows; NaN on padding."""
    tokens, offsets, index = data["tokens"], data["offsets"], data["index"]
    out = np.full((len(index), WINDOW_TARGETS), np.nan)
    with torch.inference_mode():
        for start in range(0, len(index), batch):
            rows = index[start:start + batch]
            tgt = torch.full((len(rows), WINDOW_TARGETS), SPECIAL_IDS["<pad>"], dtype=torch.long)
            for r, (article, local, valid) in enumerate(rows):
                s = offsets[article] + local
                tgt[r, :valid] = torch.from_numpy(tokens[s:s + valid])
            inp = torch.full_like(tgt, SPECIAL_IDS["<pad>"])
            inp[:, 0] = SPECIAL_IDS["<bos>"]
            inp[:, 1:] = tgt[:, :-1]
            mask = torch.arange(WINDOW_TARGETS) < torch.as_tensor(rows[:, 2])[:, None]
            inp[~mask] = SPECIAL_IDS["<pad>"]
            logits = model(inp, attention_mask=mask)
            nll = F.cross_entropy(logits.flatten(0, 1).float(), tgt.flatten(), reduction="none")
            nll = nll.view(len(rows), WINDOW_TARGETS).double()
            nll[~mask] = float("nan")
            out[start:start + len(rows)] = nll.numpy()
    return out


def cmd_score(args: argparse.Namespace) -> None:
    torch.set_num_threads(args.threads)
    data = dict(np.load(OUT / "test_windows.npz"))
    pairs = load_pairs()
    tokenizer = load_tokenizer()
    for size in SIZES:
        for seed in SEEDS:
            dest = OUT / "transformer" / f"{size}_seed{seed}"
            if (dest / "summary.json").exists():
                print("skip", dest.name)
                continue
            dest.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            model = load_model(Path(args.weights) / CAMPAIGN / size / f"seed{seed}" / "best.pt")
            nll = window_nll(model, data)
            complete = data["index"][:, 2] == WINDOW_TARGETS
            late = nll[complete, 384:512]
            test = {
                "test_nll": float(np.nansum(nll) / np.isfinite(nll).sum()),
                "test_targets": int(np.isfinite(nll).sum()),
                "context_gain": float((nll[complete, :32].mean(1) - late.mean(1)).mean()),
                "same_target_full_nll": float(late.mean()),
                "same_target_targets": int(late.size),
            }
            print(dest.name, test, f"{time.time() - t0:.0f}s", flush=True)
            scorer = neural_window_scorer(lambda b: model(b["input_ids"]), batch_size=256)
            results = score_pairs(pairs, tokenizer, scorer)
            with (dest / "pairs.jsonl").open("w") as stream:
                for row in results:
                    stream.write(json.dumps(row) + "\n")
            blimp = summarize(results)
            (dest / "summary.json").write_text(json.dumps({"test": test, "blimp": blimp}, indent=1))
            print(dest.name, "BLiMP", round(100 * blimp["primary"]["overall"]["accuracy"], 2),
                  f"{time.time() - t0:.0f}s", flush=True)


def question_paradigms() -> list[str]:
    tokenizer = load_tokenizer()
    found = set()
    for pair in load_pairs():
        if pair["paradigm"] in found:
            continue
        for sentence in (pair["sentence_good"], pair["sentence_bad"]):
            if QUESTION_ID in tokenizer.encode(sentence, add_special_tokens=False).ids:
                found.add(pair["paradigm"])
    return sorted(found)


def accuracy(block: dict, keep) -> float:
    names = [p for p in block["paradigms"] if keep(p)]
    correct = sum(block["paradigms"][p]["correct"] for p in names)
    total = sum(block["paradigms"][p]["pairs"] for p in names)
    return 100 * correct / total


def cmd_analyze(_: argparse.Namespace) -> None:
    reported = json.loads((PROJECT / "report/support/comparison_results.json").read_text())
    rows = {(r["architecture"], r["size"], r["seed"]): r for r in reported["rows"]}
    qp = question_paradigms()
    print("paradigms containing bare '?':", len(qp), qp)
    result = {"question_paradigms": qp, "runs": {}, "check": {}}
    worst = {"test_nll": 0, "context_gain": 0, "blimp": 0, "equal_length": 0}
    for size in SIZES:
        for seed in SEEDS:
            t = json.loads((OUT / "transformer" / f"{size}_seed{seed}" / "summary.json").read_text())
            l_same = read_json(PROJECT / f"lstm/results/lstm_production_{size}_seed{seed}/best_validation/same_target/summary.json")
            l_blimp = read_json(PROJECT / f"lstm/results/lstm_production_{size}_seed{seed}/best_validation/blimp/summary.json")
            ref = rows[("transformer", size, seed)]
            tb = t["blimp"]
            worst["test_nll"] = max(worst["test_nll"], abs(t["test"]["test_nll"] - ref["test_nll"]))
            worst["context_gain"] = max(worst["context_gain"], abs(t["test"]["context_gain"] - ref["context_gain"]))
            worst["blimp"] = max(worst["blimp"], abs(100 * tb["primary"]["overall"]["accuracy"] - ref["blimp_accuracy_pp"]))
            worst["equal_length"] = max(worst["equal_length"], abs(
                100 * tb["sensitivities"]["equal_bpe_length_pairs"]["overall"]["accuracy"] - ref["equal_length_accuracy_pp"]))
            # Point 4: absolute loss on identical targets, by retained history.
            t_full = t["test"]["same_target_full_nll"]
            t_cond = {"full": t_full, **{k: t_full + ref["same_target"][k] for k in ("k128", "k32", "k4")},
                      "shuffle128": t_full + ref["same_target"]["shuffle128"]}
            l_cond = {"full": l_same["condition_nll"]["full"], "k128": l_same["condition_nll"]["k128"],
                      "k32": l_same["condition_nll"]["k32"], "k4": l_same["condition_nll"]["k4"],
                      "shuffle128": l_same["condition_nll"]["distant_shuffle_128"]}
            # Point 5: BLiMP views per group.
            views = {}
            for arch, b in (("transformer", tb), ("lstm", l_blimp)):
                views[arch] = {
                    "overall": 100 * b["primary"]["overall"]["accuracy"],
                    "without_question": accuracy(b["primary"], lambda p: p not in qp),
                    "equal_length": 100 * b["sensitivities"]["equal_bpe_length_pairs"]["overall"]["accuracy"],
                    "equal_length_without_question": accuracy(b["sensitivities"]["equal_bpe_length_pairs"], lambda p: p not in qp),
                    "groups": {g: 100 * v["accuracy"] for g, v in b["primary"]["groups"].items()},
                    "groups_equal_length": {g: (None if v["accuracy"] is None else 100 * v["accuracy"])
                                            for g, v in b["sensitivities"]["equal_bpe_length_pairs"]["groups"].items()},
                    "groups_without_question": {
                        g: accuracy(b["primary"], lambda p, g=g: p not in qp and p in group_paradigms(g)) for g in b["primary"]["groups"]
                        if any(p not in qp for p in group_paradigms(g))},
                    "equal_length_pairs_per_group": {g: v["pairs"] for g, v in b["sensitivities"]["equal_bpe_length_pairs"]["groups"].items()},
                }
            result["runs"][f"{size}_seed{seed}"] = {"transformer_nll": t_cond, "lstm_nll": l_cond, "blimp": views}
    result["check"] = {k: float(v) for k, v in worst.items()}
    print("max |recomputed - reported|:", result["check"])
    (OUT / "results.json").write_text(json.dumps(result, indent=1))


_GROUPS: dict[str, set[str]] | None = None


def group_paradigms(group: str) -> set[str]:
    global _GROUPS
    if _GROUPS is None:
        _GROUPS = {}
        for entry in read_json(DEFAULT_DATA_ROOT / "processed/blimp/paradigm_groups.json"):
            _GROUPS.setdefault(entry["group"], set()).add(entry["paradigm"])
    return _GROUPS[group]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data").set_defaults(run=cmd_data)
    score = sub.add_parser("score")
    score.add_argument("--weights", required=True)
    score.add_argument("--threads", type=int, default=os.cpu_count())
    score.set_defaults(run=cmd_score)
    sub.add_parser("analyze").set_defaults(run=cmd_analyze)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
