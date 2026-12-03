"""Architecture loss gap on identical targets under each same-target history condition.

TA follow-up: does the LSTM-minus-Transformer loss gap shrink when both models see only
4, 32 or 128 preceding tokens?  Derived from saved summaries only; no model is run.

    gap_c(size, seed) = NLL_LSTM(c) - NLL_Transformer(c)   on the same 69,376 targets
    retained_c        = gap_c / gap_full                   (share of the full-context gap left)
    beyond_c          = gap_full - gap_c = pen_T(c) - pen_L(c)
                        (part of the gap that disappears once history beyond c is removed)

Seeds are paired by label, as in report/support/build_report_evidence.py.

    python -m comparison.context_gap [--transformer-root DIR] [--view best_validation]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
SIZES = ("s", "m", "l")
SEEDS = (13, 37, 73)
CONDITIONS = ("full", "k128", "k32", "k4", "shuffle128")
EXPECTED_TARGETS = 69376
LSTM_ROOT = PROJECT / "lstm/results"
TRANSFORMER_ROOT = PROJECT / "transformer/evaluation/runs/proposal_21/tasks/mb16"
OUTPUT = PROJECT / "comparison/results/context_gap.json"


def describe(values) -> dict:
    x = np.asarray(values, dtype=float)
    sd = float(np.std(x, ddof=1))
    radius = float(stats.t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return {"values": x.tolist(), "mean": float(x.mean()), "sample_sd": sd,
            "ci95": [float(x.mean() - radius), float(x.mean() + radius)]}


def lstm_condition_nll(root: Path, size: str, seed: int, view: str) -> tuple[dict, int]:
    d = json.loads((root / f"lstm_production_{size}_seed{seed}/{view}/same_target/summary.json").read_text())
    assert d["status"] == "PASS", d["status"]
    c = d["condition_nll"]
    return ({"full": c["full"], "k128": c["k128"], "k32": c["k32"], "k4": c["k4"],
             "shuffle128": c["distant_shuffle_128"]}, d["coverage"]["included_targets"])


def transformer_condition_nll(root: Path, size: str, seed: int, view: str) -> tuple[dict, int]:
    d = json.loads((root / f"{size}/seed{seed}/{view}/summary.json").read_text())
    assert d["status"] == "complete", d["status"]
    st = d["metrics"]["same_target"]
    return {c: st["condition_mean_nll"][c] for c in CONDITIONS}, st["targets"]


def gap_table(lstm: dict, transformer: dict) -> dict:
    """lstm/transformer: {size: {seed: {condition: mean NLL}}} -> per-size gap statistics."""
    out = {}
    for size in lstm:
        seeds = sorted(lstm[size])
        gap = {c: np.array([lstm[size][s][c] - transformer[size][s][c] for s in seeds]) for c in CONDITIONS}
        out[size] = {
            "seeds": seeds,
            "gap": {c: describe(gap[c]) for c in CONDITIONS},
            "retained_fraction": {c: describe(gap[c] / gap["full"]) for c in CONDITIONS if c != "full"},
            "beyond_history": {c: describe(gap["full"] - gap[c]) for c in CONDITIONS if c != "full"},
            "nll": {arch: {c: describe([table[size][s][c] for s in seeds]) for c in CONDITIONS}
                    for arch, table in (("lstm", lstm), ("transformer", transformer))},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transformer-root", type=Path, default=TRANSFORMER_ROOT)
    parser.add_argument("--lstm-root", type=Path, default=LSTM_ROOT)
    parser.add_argument("--view", default="best_validation")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    lstm, transformer = {}, {}
    for size in SIZES:
        lstm[size], transformer[size] = {}, {}
        for seed in SEEDS:
            lstm[size][seed], n_l = lstm_condition_nll(args.lstm_root, size, seed, args.view)
            transformer[size][seed], n_t = transformer_condition_nll(args.transformer_root, size, seed, args.view)
            if not n_l == n_t == EXPECTED_TARGETS:
                raise SystemExit(f"target count mismatch for {size}/seed{seed}: lstm={n_l} transformer={n_t}")
    result = {"view": args.view, "targets": EXPECTED_TARGETS,
              "definition": "gap = NLL_LSTM - NLL_Transformer (nats/target) on identical same-target targets; "
                            "seed-paired; 95% Student-t intervals with 2 df.",
              "sizes": gap_table(lstm, transformer)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'size':4} " + " ".join(f"{c:>18}" for c in CONDITIONS))
    for size, row in result["sizes"].items():
        cells = []
        for c in CONDITIONS:
            g = row["gap"][c]["mean"]
            cells.append(f"{g:8.3f}" + ("" if c == "full" else f" ({100 * row['retained_fraction'][c]['mean']:4.0f}%)"))
        print(f"{size:4} " + " ".join(f"{cell:>18}" for cell in cells))
    print(f"wrote {args.output.relative_to(PROJECT) if args.output.is_relative_to(PROJECT) else args.output}")


if __name__ == "__main__":
    main()
