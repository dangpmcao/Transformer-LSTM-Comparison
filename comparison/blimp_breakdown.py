"""BLiMP accuracy by grammar group under four views, from saved summaries only.

TA follow-up: break the grammar result down by category and check how it changes with
equal-length pairs or without the paradigms affected by the train-unseen bare '?' (ID 34).

Views (each re-summed from per-paradigm correct/pairs, so groups stay exact):
    primary               all 67,000 pairs, summed log-probability
    equal_length          only pairs whose sentences have equal BPE token counts
    no_qmark              primary without the 8 declared '?' paradigms
    equal_length_no_qmark both restrictions

    python -m comparison.blimp_breakdown [--transformer-root DIR]

Without --transformer-root (or if it is missing) only LSTM and 5-gram are reported.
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
VIEWS = ("primary", "equal_length", "no_qmark", "equal_length_no_qmark")
LSTM_ROOT = PROJECT / "lstm/results"
NGRAM_SUMMARY = PROJECT / "ngram/results/kenlm_5gram_train_blimp/summary.json"
QMARK_COVERAGE = PROJECT / "ngram/results/kenlm_5gram_train_blimp_coverage.json"
TRANSFORMER_ROOT = PROJECT / "transformer/evaluation/runs/proposal_21/tasks/mb16"
OUTPUT = PROJECT / "comparison/results/blimp_breakdown.json"

# Standard BLiMP 12-group mapping (Warstadt et al., 2020). Checked against every summary's
# own group totals in breakdown(), so a wrong entry fails loudly.
GROUPS = {
    "anaphor_agreement": ["anaphor_gender_agreement", "anaphor_number_agreement"],
    "argument_structure": ["animate_subject_passive", "animate_subject_trans", "causative", "drop_argument",
                           "inchoative", "intransitive", "passive_1", "passive_2", "transitive"],
    "binding": ["principle_A_c_command", "principle_A_case_1", "principle_A_case_2", "principle_A_domain_1",
                "principle_A_domain_2", "principle_A_domain_3", "principle_A_reconstruction"],
    "control_raising": ["existential_there_object_raising", "existential_there_subject_raising",
                        "expletive_it_object_raising", "tough_vs_raising_1", "tough_vs_raising_2"],
    "determiner_noun_agreement": ["determiner_noun_agreement_1", "determiner_noun_agreement_2",
                                  "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
                                  "determiner_noun_agreement_with_adj_2",
                                  "determiner_noun_agreement_with_adj_irregular_1",
                                  "determiner_noun_agreement_with_adj_irregular_2",
                                  "determiner_noun_agreement_with_adjective_1"],
    "ellipsis": ["ellipsis_n_bar_1", "ellipsis_n_bar_2"],
    "filler_gap_dependency": ["wh_questions_object_gap", "wh_questions_subject_gap",
                              "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap",
                              "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap",
                              "wh_vs_that_with_gap_long_distance"],
    "irregular_forms": ["irregular_past_participle_adjectives", "irregular_past_participle_verbs"],
    "island_effects": ["adjunct_island", "complex_NP_island", "coordinate_structure_constraint_complex_left_branch",
                       "coordinate_structure_constraint_object_extraction", "left_branch_island_echo_question",
                       "left_branch_island_simple_question", "sentential_subject_island", "wh_island"],
    "npi_licensing": ["matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2",
                      "only_npi_licensor_present", "only_npi_scope", "sentential_negation_npi_licensor_present",
                      "sentential_negation_npi_scope"],
    "quantifiers": ["existential_there_quantifiers_1", "existential_there_quantifiers_2",
                    "superlative_quantifiers_1", "superlative_quantifiers_2"],
    "subject_verb_agreement": ["distractor_agreement_relational_noun", "distractor_agreement_relative_clause",
                               "irregular_plural_subject_verb_agreement_1",
                               "irregular_plural_subject_verb_agreement_2",
                               "regular_plural_subject_verb_agreement_1", "regular_plural_subject_verb_agreement_2"],
}


def qmark_paradigms(path: Path = QMARK_COVERAGE) -> frozenset[str]:
    return frozenset(json.loads(path.read_text())["affected_paradigms"])


def _sum(paradigms: dict, names) -> dict:
    correct = sum(paradigms[n]["correct"] for n in names if n in paradigms)
    pairs = sum(paradigms[n]["pairs"] for n in names if n in paradigms)
    return {"correct": correct, "pairs": pairs, "accuracy_pp": 100 * correct / pairs if pairs else None}


def breakdown(blimp: dict, excluded: frozenset[str]) -> dict:
    """blimp: a BLiMP summary with primary/sensitivities -> {view: {"overall"|group: counts}}."""
    sources = {"primary": blimp["primary"], "equal_length": blimp["sensitivities"]["equal_bpe_length_pairs"]}
    for name, source in sources.items():  # The hand-written mapping must reproduce the scorer's groups.
        for group, members in GROUPS.items():
            got, want = _sum(source["paradigms"], members), source["groups"].get(group, {"correct": 0, "pairs": 0})
            if (got["correct"], got["pairs"]) != (want["correct"], want["pairs"]):
                raise ValueError(f"group mapping mismatch in {name}/{group}: {got} vs {want}")
    out = {}
    for view in VIEWS:
        paradigms = sources["equal_length" if view.startswith("equal_length") else "primary"]["paradigms"]
        drop = excluded if view.endswith("no_qmark") else frozenset()
        keep = {g: [p for p in members if p not in drop] for g, members in GROUPS.items()}
        out[view] = {"overall": _sum(paradigms, [p for members in keep.values() for p in members]),
                     **{g: _sum(paradigms, members) for g, members in keep.items()}}
    return out


def describe(values) -> dict:
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if len(x) < 2:
        return {"values": x.tolist(), "mean": float(x.mean()) if len(x) else None}
    sd = float(np.std(x, ddof=1))
    radius = float(stats.t.ppf(.975, len(x) - 1) * sd / np.sqrt(len(x)))
    return {"values": x.tolist(), "mean": float(x.mean()), "sample_sd": sd,
            "ci95": [float(x.mean() - radius), float(x.mean() + radius)]}


def aggregate(runs: dict[int, dict]) -> dict:
    """{seed: breakdown} -> {view: {cell: describe(accuracy over seeds)}}."""
    first = next(iter(runs.values()))
    return {view: {cell: {"pairs": first[view][cell]["pairs"],
                          **describe([runs[s][view][cell]["accuracy_pp"] for s in sorted(runs)])}
                   for cell in first[view]} for view in VIEWS}


def paired_difference(a: dict[int, dict], b: dict[int, dict]) -> dict:
    """a minus b, paired by seed label."""
    seeds = sorted(set(a) & set(b))
    return {view: {cell: describe([a[s][view][cell]["accuracy_pp"] - b[s][view][cell]["accuracy_pp"]
                                   for s in seeds if a[s][view][cell]["pairs"]])
                   for cell in a[seeds[0]][view]} for view in VIEWS}


def load_lstm(root: Path, size: str, seed: int, view: str) -> dict:
    d = json.loads((root / f"lstm_production_{size}_seed{seed}/{view}/blimp/summary.json").read_text())
    assert d["primary"]["overall"]["pairs"] == 67000
    return d


def load_transformer(root: Path, size: str, seed: int, view: str) -> dict:
    d = json.loads((root / f"{size}/seed{seed}/{view}/summary.json").read_text())
    assert d["status"] == "complete"
    return d["metrics"]["blimp"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transformer-root", type=Path, default=TRANSFORMER_ROOT)
    parser.add_argument("--lstm-root", type=Path, default=LSTM_ROOT)
    parser.add_argument("--view", default="best_validation")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    excluded = qmark_paradigms()
    lstm = {size: {seed: breakdown(load_lstm(args.lstm_root, size, seed, args.view), excluded) for seed in SEEDS}
            for size in SIZES}
    ngram = breakdown(json.loads(NGRAM_SUMMARY.read_text()), excluded)
    has_t = args.transformer_root.is_dir()
    transformer = ({size: {seed: breakdown(load_transformer(args.transformer_root, size, seed, args.view), excluded)
                           for seed in SEEDS} for size in SIZES} if has_t else None)
    result = {
        "view": args.view, "excluded_qmark_paradigms": sorted(excluded),
        "definition": "accuracy_pp = 100*correct/pairs re-summed from per-paradigm counts; ties count as incorrect, "
                      "as in the scorer. Seed aggregates: mean, sample SD, 95% t-interval (2 df).",
        "kenlm_5gram": ngram,
        "lstm": {size: {"runs": lstm[size], "aggregate": aggregate(lstm[size])} for size in SIZES},
    }
    if has_t:
        result["transformer"] = {size: {"runs": transformer[size], "aggregate": aggregate(transformer[size])}
                                 for size in SIZES}
        result["transformer_minus_lstm_pp"] = {size: paired_difference(transformer[size], lstm[size])
                                               for size in SIZES}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")

    for arch, table in [("LSTM", result["lstm"])] + ([("Transformer", result["transformer"])] if has_t else []):
        print(f"\n{arch}: mean accuracy (pp) over seeds")
        print(f"{'cell':28}" + "".join(f"{size + ':' + v[:12]:>16}" for size in SIZES for v in ("primary", "eq_len_noq")))
        for cell in ["overall", *GROUPS]:
            row = [table[size]["aggregate"][v][cell]["mean"] for size in SIZES for v in ("primary", "equal_length_no_qmark")]
            print(f"{cell:28}" + "".join(f"{x:16.2f}" if x is not None else f"{'-':>16}" for x in row))
    if has_t:
        print("\nTransformer - LSTM overall (pp):")
        for size in SIZES:
            print(size, {v: round(result["transformer_minus_lstm_pp"][size][v]["overall"]["mean"], 2) for v in VIEWS})
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
