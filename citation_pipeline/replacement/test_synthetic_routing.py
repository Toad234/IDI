#!/usr/bin/env python3
"""Synthetic graph tests with known expected routing and MeSH-weighted values."""

from __future__ import annotations

import math
from typing import Dict, Set

from analysis2_mesh_routing import idf_jaccard, jaccard
from routing_indexes import (
    CorpusIndexes,
    RoutingCounts,
    ancestry_direct,
    classify_routing,
    followup_years,
)


def build_synthetic_indexes() -> CorpusIndexes:
    """
    Tiny field:

      Years: A=2000, B=2000, F=2001, L1=2002, L2=2002, L3=2002, L4=2003

      Edges (citing → cited):
        F → A, F → B          (focal cites ancestors)
        L1 → F                (focal-only)
        L2 → F, L2 → A        (both)
        L3 → A                (ancestor-only)
        L4 → B                (ancestor-only in year 2003; outside 3yr if Y_max=2003? 
                               follow-up for F: 2002,2003,2004 — need Y_max>=2004)

    Set Y_max via a dummy paper D=2004 with no edges so 3yr window for F=2001 is complete.
    """
    years = {
        "A": 2000,
        "B": 2000,
        "F": 2001,
        "L1": 2002,
        "L2": 2002,
        "L3": 2002,
        "L4": 2003,
        "D": 2004,  # extends corpus max year
    }
    by_year: Dict[int, list] = {}
    for p, y in years.items():
        by_year.setdefault(y, []).append(p)

    fwd = {
        "F": {"A", "B"},
        "L1": {"F"},
        "L2": {"F", "A"},
        "L3": {"A"},
        "L4": {"B"},
    }
    rev: Dict[str, Set[str]] = {}
    for citing, citeds in fwd.items():
        for c in citeds:
            rev.setdefault(c, set()).add(citing)

    return CorpusIndexes(
        pmid_to_year=years,
        papers_by_year=by_year,
        fwd=fwd,
        rev=rev,
        y_max=2004,
        y_min=2000,
        n_edges=sum(len(v) for v in fwd.values()),
    )


def test_raw_routing() -> None:
    idx = build_synthetic_indexes()
    anc = ancestry_direct("F", idx.fwd)
    assert anc == {"A", "B"}

    years = followup_years(2001, 3, idx.y_max)
    assert years == {2002, 2003, 2004}

    rc = classify_routing("F", anc, years, idx.pmid_to_year, idx.rev, idx.fwd)
    # L1 focal-only, L2 both, L3 ancestor-only, L4 ancestor-only
    assert rc.later_f == {"L1"}
    assert rc.later_b == {"L2"}
    assert rc.later_a == {"L3", "L4"}
    assert rc.n_f == 1 and rc.n_b == 1 and rc.n_a == 2
    assert rc.n_t == 4
    pf, pb, pa, d, r_raw = rc.proportions()
    assert abs(pf - 0.25) < 1e-12
    assert abs(pb - 0.25) < 1e-12
    assert abs(pa - 0.5) < 1e-12
    assert abs(d - (1 - 1) / 4) < 1e-12
    assert abs(r_raw - 25.0) < 1e-12
    assert abs(pf + pb + pa - 1.0) < 1e-12


def test_nt_zero_nan() -> None:
    rc = RoutingCounts()
    pf, pb, pa, d, r = rc.proportions()
    assert pf != pf and pb != pb and pa != pa and d != d and r != r


def test_mesh_similarity() -> None:
    terms = {
        "F": {"surgery", "global health"},
        "L1": {"surgery", "trauma"},
        "A": {"anesthesia"},  # disjoint so surgery is not universal
    }
    docs = {k: v for k, v in terms.items() if v}
    n = len(docs)
    df: Dict[str, int] = {}
    for s in docs.values():
        for t in s:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log(n / c) for t, c in df.items()}

    sj = jaccard(terms["F"], terms["L1"])
    assert sj is not None and abs(sj - 1 / 3) < 1e-12

    si = idf_jaccard(terms["F"], terms["L1"], idf)
    assert si is not None and 0 < si < 1

    # Weighted semantic example: equal F/A weights → P_F^sem = 0.5
    w_f, w_a = 0.5, 0.5
    w_t = w_f + w_a
    p_fs = w_f / w_t
    assert abs(p_fs - 0.5) < 1e-12


def run_all_tests() -> None:
    test_raw_routing()
    test_nt_zero_nan()
    test_mesh_similarity()
    print("✓ Synthetic routing tests passed")


if __name__ == "__main__":
    run_all_tests()
