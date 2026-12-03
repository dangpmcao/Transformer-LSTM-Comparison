"""Gap arithmetic: gap_c = NLL_L(c) - NLL_T(c); beyond_c equals the penalty difference."""

import pytest

from comparison.context_gap import CONDITIONS, gap_table


def tables():
    lstm = {"m": {s: {"full": 4.0 + d, "k128": 4.02 + d, "k32": 4.1 + d, "k4": 4.8 + d, "shuffle128": 4.03 + d}
                  for s, d in ((13, 0.0), (37, 0.01), (73, -0.01))}}
    transformer = {"m": {s: {"full": 3.5, "k128": 3.6, "k32": 3.8, "k4": 4.5, "shuffle128": 3.6}
                         for s in (13, 37, 73)}}
    return lstm, transformer


def test_gap_and_decomposition():
    row = gap_table(*tables())["m"]
    assert row["gap"]["full"]["mean"] == pytest.approx(0.5)
    assert row["gap"]["k4"]["mean"] == pytest.approx(0.3)
    # gap_full - gap_k == pen_T(k) - pen_L(k) == (4.5-3.5) - (4.8-4.0)
    assert row["beyond_history"]["k4"]["mean"] == pytest.approx(0.2)
    assert row["retained_fraction"]["k4"]["mean"] == pytest.approx(0.6, abs=1e-3)
    assert set(row["gap"]) == set(CONDITIONS)


def test_seeds_are_paired_not_pooled():
    lstm, transformer = tables()
    transformer["m"][37] = {c: v + 0.01 for c, v in transformer["m"][37].items()}
    row = gap_table(lstm, transformer)["m"]
    assert row["gap"]["full"]["values"] == pytest.approx([0.5, 0.5, 0.49])
