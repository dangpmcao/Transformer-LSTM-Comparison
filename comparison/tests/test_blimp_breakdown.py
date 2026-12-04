"""BLiMP breakdown: groups re-summed from paradigms, '?' exclusion, mapping self-check."""

import pytest

from comparison.blimp_breakdown import GROUPS, breakdown


def summary(correct_of=lambda name: 60):
    paradigms = {p: {"correct": correct_of(p), "pairs": 100} for members in GROUPS.values() for p in members}
    groups = {g: {"correct": sum(paradigms[p]["correct"] for p in m), "pairs": 100 * len(m)}
              for g, m in GROUPS.items()}
    block = {"paradigms": paradigms, "groups": groups}
    return {"primary": block, "sensitivities": {"equal_bpe_length_pairs": block}}


def test_mapping_covers_67_distinct_paradigms():
    names = [p for members in GROUPS.values() for p in members]
    assert len(names) == len(set(names)) == 67


def test_qmark_exclusion_changes_only_affected_cells():
    out = breakdown(summary(lambda p: 0 if p == "wh_island" else 60), frozenset({"wh_island"}))
    assert out["primary"]["island_effects"]["pairs"] == 800
    assert out["no_qmark"]["island_effects"] == {"correct": 420, "pairs": 700, "accuracy_pp": 60.0}
    assert out["no_qmark"]["binding"] == out["primary"]["binding"]
    assert out["no_qmark"]["overall"]["pairs"] == 6600


def test_wrong_group_mapping_fails_loudly():
    bad = summary()
    bad["primary"]["groups"]["binding"]["correct"] += 1
    with pytest.raises(ValueError, match="binding"):
        breakdown(bad, frozenset())
