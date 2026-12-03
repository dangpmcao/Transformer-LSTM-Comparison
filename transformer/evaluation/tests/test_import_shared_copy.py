"""The shared-copy importer accepts a consistent download and rejects tampered ones (numpy only)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "shared_copy" / "import_shared_copy.py"
LENGTH = 25


@pytest.fixture
def importer(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("import_shared_copy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name, value in {"SIZES": ("s",), "SEEDS": (13,), "LENGTHS": (LENGTH,), "EXAMPLES": 4,
                        "TRAINING_RUNS": tmp_path / "runs", "OUTPUT": tmp_path / "results"}.items():
        monkeypatch.setattr(module, name, value)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def download(importer, tmp_path):
    """A one-run download (S seed 13, both views) in the Hugging Face layout."""
    source = tmp_path / "hf"
    spans = source / "manifest_test"
    spans.mkdir(parents=True)
    np.savez(spans / "span.npz", a=np.arange(4))
    write_json(spans / "manifest.json", {"primary_length": 100, "files": {
        "x": {"path": "span.npz", "sha256": digest(spans / "span.npz")}}})
    manifest_sha = digest(spans / "manifest.json")
    write_json(source / "lstm/lstm_x/best_validation/copy/summary.json", {"manifest_sha256": manifest_sha})
    write_json(tmp_path / "runs/s/seed13/summary.json", {
        "status": "complete", "best_checkpoint_tokens": 90, "best_validation_nll": 3.5, "consumed_tokens": 100})
    rng = np.random.default_rng(0)
    for view, tokens in (("best_validation", 90), ("final_budget", 100)):
        folder = source / f"transformer/transformer_transformer_only_250M_3seed_mb16_acc4_s_seed13/{view}/copy"
        folder.mkdir(parents=True)
        arrays, results = {}, {}
        for src in importer.SOURCES:
            nll = {c: rng.uniform(0.5, 6.0, (4, 2 * LENGTH)) for c in ("repeat", "control")}
            arrays.update({f"{src}_L{LENGTH}_{c}": v for c, v in nll.items()})
            gains = {label: {"copy_gain": importer.span_gain(nll["repeat"], skip),
                             "control_gain": importer.span_gain(nll["control"], skip)}
                     for label, skip in (("all_positions", 0), ("exclude_first_four", 4))}
            results[src] = {str(LENGTH): {**gains, "examples": 4, "mean_nll": {
                "first_span": float(nll["repeat"][:, :LENGTH].mean()),
                "repeated_span": float(nll["repeat"][:, LENGTH:].mean()),
                "control_second_span": float(nll["control"][:, LENGTH:].mean())}}}
        np.savez(folder / "per_target_nll.npz", **arrays)
        results["test_natural_text"]["100"] = results["test_natural_text"][str(LENGTH)]
        write_json(folder / "summary.json", {
            "status": "PASS", "manifest_sha256": manifest_sha, "results": results,
            "natural_copy_100": results["test_natural_text"]["100"]["all_positions"]["copy_gain"],
            "checkpoint": {"view": view, "consumed_tokens": tokens, "sha256": "c" * 64,
                           "validation_nll": 3.5 if view == "best_validation" else None},
            "scores_file": {"path": "per_target_nll.npz", "bytes": (folder / "per_target_nll.npz").stat().st_size,
                            "sha256": digest(folder / "per_target_nll.npz")}})
    return source


def test_imports_verified_summaries_byte_for_byte(importer, download, tmp_path):
    index = importer.import_scores(download, "rev")
    assert [(e["view"], e["summary"]) for e in index["runs"]] == [
        ("best_validation", "mb16/s/seed13/best_validation/summary.json"),
        ("final_budget", "mb16/s/seed13/final_budget/summary.json")]
    stored = tmp_path / "results/mb16/s/seed13/best_validation/summary.json"
    assert stored.read_bytes() == next(download.glob("transformer/*/best_validation/copy/summary.json")).read_bytes()
    assert index["lstm_summaries_checked_same_manifest"] == 1
    assert importer.check_stored()["runs"] == index["runs"]
    importer.import_scores(download, "rev")  # identical re-import is allowed


def test_rejects_scores_that_do_not_reproduce_the_summary(importer, download):
    npz = next(download.glob("transformer/*/final_budget/copy/per_target_nll.npz"))
    summary_path = npz.with_name("summary.json")
    summary = json.loads(summary_path.read_text())
    summary["results"]["uniform_nonspecial_token_ids"][str(LENGTH)]["all_positions"]["copy_gain"] += 1e-6
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="recomputed"):
        importer.import_scores(download, "rev")


def test_rejects_a_different_manifest_or_checkpoint(importer, download, tmp_path):
    lstm = download / "lstm/lstm_x/best_validation/copy/summary.json"
    lstm.write_text(json.dumps({"manifest_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="different manifest"):
        importer.import_scores(download, "rev")
    lstm.write_text(json.dumps({"manifest_sha256": digest(download / "manifest_test/manifest.json")}))
    write_json(tmp_path / "runs/s/seed13/summary.json", {
        "status": "complete", "best_checkpoint_tokens": 80, "best_validation_nll": 3.5, "consumed_tokens": 100})
    with pytest.raises(ValueError, match="not the best checkpoint"):
        importer.import_scores(download, "rev")


def test_check_detects_an_edited_stored_summary(importer, download, tmp_path):
    importer.import_scores(download, "rev")
    stored = tmp_path / "results/mb16/s/seed13/final_budget/summary.json"
    stored.write_text(stored.read_text() + " ")
    with pytest.raises(ValueError, match="stored summary changed"):
        importer.check_stored()
