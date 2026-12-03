"""Import the Transformer Copy(L) scores on the shared manifest into transformer/evaluation/shared_copy/.

TA follow-up 1: score every model family on the SAME repetition samples. The original
Transformer evaluation (proposal_21) drew its own copy spans; the LSTM and 5-gram used
the shared manifest of comparison/copy_task.py (protocol evaluation.copy, seed 2718).
The mb16 Transformer checkpoints were re-scored on that shared manifest by
transformer/evaluation/shared_copy.py (PR #13) and published, with the LSTM scores, as
the Hugging Face dataset centenohugo/context-not-grammar-copy-scores.

This script verifies a local download of that dataset and stores the 18 Transformer
copy summaries (S/M/L x seeds 13/37/73 x best_validation/final_budget) in git:

    transformer/evaluation/shared_copy/mb16/<size>/seed<N>/<view>/summary.json
    transformer/evaluation/shared_copy/index.json      provenance, hashes, headline values

Each summary is copied byte for byte; the per-target NLL arrays (12 MB each) stay on
Hugging Face and are pinned by their SHA-256 in the summary and in index.json.

Checks before anything is written:
  * every manifest span file matches manifest.json, and every Transformer AND LSTM
    summary in the download names that same manifest (identical samples);
  * each per_target_nll.npz matches its recorded hash, has [1000, 2L] finite arrays,
    and reproduces every recorded gain (all positions, first four excluded, mean NLL);
  * each checkpoint is the run's own selected/final model: its consumed tokens (and,
    for best_validation, its validation NLL) equal the training summary under
    transformer/runs/transformer_only_250M_3seed_mb16_acc4/.

Needs only Python 3 and numpy (no torch), so run it by path from the repository root:

    python transformer/evaluation/shared_copy/import_shared_copy.py --source D:/NLP/checkpoints \\
        --revision 8b0f0b8dfb8b59b4e4f3bf88d481395ca3c8f1ed
    python transformer/evaluation/shared_copy/import_shared_copy.py --check     # verify stored files
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

TRANSFORMER = Path(__file__).resolve().parents[2]
TRAINING_RUNS = TRANSFORMER / "runs/transformer_only_250M_3seed_mb16_acc4"
OUTPUT = Path(__file__).resolve().parent
DATASET = "centenohugo/context-not-grammar-copy-scores"
CAMPAIGN = "mb16"
SOURCE_LABEL = "transformer_transformer_only_250M_3seed_mb16_acc4_{size}_seed{seed}"
SIZES = ("s", "m", "l")
SEEDS = (13, 37, 73)
VIEWS = ("best_validation", "final_budget")
SOURCES = ("test_natural_text", "uniform_nonspecial_token_ids")
LENGTHS = (25, 50, 100, 200)
EXAMPLES = 1000
SKIP_POSITIONS = 4          # protocol evaluation.copy.controls: exclude_first_four_positions
TOLERANCE = 1e-9            # recomputed float64 means vs. recorded values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 23), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def span_gain(nll: np.ndarray, skip: int = 0) -> float:
    """Same definition as comparison.copy_task.span_gain: first-span minus second-span mean NLL."""
    length = nll.shape[1] // 2
    return float(nll[:, skip:length].mean() - nll[:, length + skip:].mean())


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(a: float, b: float, what: str) -> None:
    expect(abs(a - b) <= TOLERANCE, f"{what}: recomputed {a!r} != recorded {b!r}")


def check_manifest(source: Path) -> str:
    """Return the manifest hash after checking every span file it lists."""
    manifest_path = source / "manifest_test/manifest.json"
    manifest = read_json(manifest_path)
    for key, record in manifest["files"].items():
        path = manifest_path.parent / record["path"]
        expect(path.is_file() and sha256(path) == record["sha256"], f"manifest span file mismatch: {key}")
    expect(manifest.get("primary_length") == 100, "manifest primary length is not 100")
    return sha256(manifest_path)


def check_scores(summary: dict, npz_path: Path, where: str) -> None:
    """Recompute every recorded gain from the saved per-target NLL arrays."""
    record = summary["scores_file"]
    expect(npz_path.is_file(), f"{where}: missing per_target_nll.npz")
    expect(npz_path.stat().st_size == record["bytes"] and sha256(npz_path) == record["sha256"],
           f"{where}: per_target_nll.npz does not match its recorded hash")
    with np.load(npz_path) as arrays:
        for source in SOURCES:
            for length in LENGTHS:
                nll = {c: arrays[f"{source}_L{length}_{c}"].astype(np.float64) for c in ("repeat", "control")}
                label = f"{where} {source} L={length}"
                for values in nll.values():
                    expect(values.shape == (EXAMPLES, 2 * length), f"{label}: shape {values.shape}")
                    expect(bool(np.isfinite(values).all()), f"{label}: nonfinite NLL")
                saved = summary["results"][source][str(length)]
                expect(saved["examples"] == EXAMPLES, f"{label}: example count")
                for view, skip in (("all_positions", 0), ("exclude_first_four", SKIP_POSITIONS)):
                    close(span_gain(nll["repeat"], skip), saved[view]["copy_gain"], f"{label} {view} copy")
                    close(span_gain(nll["control"], skip), saved[view]["control_gain"], f"{label} {view} control")
                close(float(nll["repeat"][:, :length].mean()), saved["mean_nll"]["first_span"], f"{label} first span")
                close(float(nll["repeat"][:, length:].mean()), saved["mean_nll"]["repeated_span"], f"{label} repeat")
                close(float(nll["control"][:, length:].mean()), saved["mean_nll"]["control_second_span"],
                      f"{label} control span")
    close(summary["natural_copy_100"], summary["results"]["test_natural_text"]["100"]["all_positions"]["copy_gain"],
          f"{where} natural_copy_100")


def check_checkpoint(summary: dict, size: str, seed: int, view: str, where: str) -> None:
    """The scored checkpoint must be this run's validation-selected or final-budget model."""
    training = read_json(TRAINING_RUNS / size / f"seed{seed}" / "summary.json")
    checkpoint = summary["checkpoint"]
    expect(training["status"] == "complete" and checkpoint["view"] == view, f"{where}: view/status")
    if view == "best_validation":
        expect(checkpoint["consumed_tokens"] == training["best_checkpoint_tokens"], f"{where}: not the best checkpoint")
        expect(checkpoint["validation_nll"] == training["best_validation_nll"], f"{where}: validation NLL differs")
    else:
        expect(checkpoint["consumed_tokens"] == training["consumed_tokens"], f"{where}: not the final checkpoint")


def import_scores(source: Path, revision: str) -> dict:
    manifest_sha = check_manifest(source)
    others = sorted(source.glob("lstm/*/*/copy/summary.json"))
    expect(all(read_json(p)["manifest_sha256"] == manifest_sha for p in others),
           "an LSTM summary in the download uses a different manifest")
    entries, staged = [], []
    for size in SIZES:
        for seed in SEEDS:
            for view in VIEWS:
                where = f"{size}/seed{seed}/{view}"
                folder = source / "transformer" / SOURCE_LABEL.format(size=size, seed=seed) / view / "copy"
                summary_path = folder / "summary.json"
                summary = read_json(summary_path)
                expect(summary["status"] == "PASS", f"{where}: status {summary['status']}")
                expect(summary["manifest_sha256"] == manifest_sha, f"{where}: different copy manifest")
                check_scores(summary, folder / "per_target_nll.npz", where)
                check_checkpoint(summary, size, seed, view, where)
                natural = summary["results"]["test_natural_text"]["100"]
                relative = f"{CAMPAIGN}/{size}/seed{seed}/{view}/summary.json"
                staged.append((summary_path, OUTPUT / relative))
                entries.append({
                    "size": size, "seed": seed, "view": view, "summary": relative,
                    "summary_sha256": sha256(summary_path),
                    "source_path": f"transformer/{SOURCE_LABEL.format(size=size, seed=seed)}/{view}/copy",
                    "per_target_nll_sha256": summary["scores_file"]["sha256"],
                    "per_target_nll_bytes": summary["scores_file"]["bytes"],
                    "checkpoint_sha256": summary["checkpoint"]["sha256"],
                    "checkpoint_consumed_tokens": summary["checkpoint"]["consumed_tokens"],
                    "natural_copy_100": summary["natural_copy_100"],
                    "natural_copy_100_control_gain": natural["all_positions"]["control_gain"],
                    "natural_copy_100_interior_gain": natural["exclude_first_four"]["copy_gain"],
                })
    for origin, target in staged:
        if target.exists():
            expect(sha256(target) == sha256(origin), f"refusing to overwrite a different {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, target)
    index = {
        "schema_version": 1,
        "description": "Transformer (mb16 campaign) Copy(L) on the shared manifest of comparison/copy_task.py; "
                       "LSTM and 5-gram copy results use the same manifest, so comparisons are paired by example.",
        "source": {"huggingface_dataset": DATASET, "revision": revision,
                   "scorer": "transformer/evaluation/shared_copy.py (PR #13)"},
        "manifest_sha256": manifest_sha,
        "lstm_summaries_checked_same_manifest": len(others),
        "importer_sha256": sha256(Path(__file__)),
        "runs": entries,
    }
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    return index


def check_stored() -> dict:
    index = read_json(OUTPUT / "index.json")
    expect(len(index["runs"]) == len(SIZES) * len(SEEDS) * len(VIEWS), "index does not list 18 summaries")
    for entry in index["runs"]:
        path = OUTPUT / entry["summary"]
        expect(path.is_file() and sha256(path) == entry["summary_sha256"], f"stored summary changed: {path}")
        summary = read_json(path)
        expect(summary["manifest_sha256"] == index["manifest_sha256"], f"{path}: different manifest")
        check_checkpoint(summary, entry["size"], entry["seed"], entry["view"], entry["summary"])
    return index


def table(index: dict) -> str:
    """Markdown table of natural-text L=100 copy gains, for results.md."""
    rows = ["| Size | Seed | Natural copy gain L=100, nats (best / final) | Control gain (best / final) "
            "| First four excluded (best / final) |", "| --- | --- | --- | --- | --- |"]
    by_key = {(e["size"], e["seed"], e["view"]): e for e in index["runs"]}
    for size in ("l", "m", "s"):
        for seed in SEEDS:
            best, final = by_key[size, seed, "best_validation"], by_key[size, seed, "final_budget"]
            cells = [f"{best[k]:.4f} / {final[k]:.4f}" for k in
                     ("natural_copy_100", "natural_copy_100_control_gain", "natural_copy_100_interior_gain")]
            rows.append(f"| {size.upper()} | {seed} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--source", type=Path, help="local download of the Hugging Face dataset")
    action.add_argument("--check", action="store_true", help="verify the stored summaries against index.json")
    parser.add_argument("--revision", default="unrecorded", help="dataset commit the download came from")
    args = parser.parse_args()
    index = check_stored() if args.check else import_scores(args.source, args.revision)
    print(table(index))
    print(f"\n{'verified' if args.check else 'imported'} {len(index['runs'])} summaries; "
          f"manifest {index['manifest_sha256'][:12]}; LSTM summaries on the same manifest: "
          f"{index['lstm_summaries_checked_same_manifest']}")


if __name__ == "__main__":
    main()
