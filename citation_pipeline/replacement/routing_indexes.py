#!/usr/bin/env python3
"""Shared citation-graph indexes, ancestry, and F/B/A routing classification."""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

# Parent citation_pipeline/ on path for corpus_utils (read-only reuse)
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from corpus_utils import (  # noqa: E402
    OUTPUT_DIR as PARENT_OUTPUT_DIR,
    PAPERS_CORPUS_PATH,
    PROJECT_ROOT,
)

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(THIS_DIR, "output")

EDGES_PATH = os.path.join(PARENT_OUTPUT_DIR, "citation_edges.csv")
PAPERS_META_PATH = os.path.join(PARENT_OUTPUT_DIR, "old", "papers_238k.csv")
TERM_PATH = os.path.join(PROJECT_ROOT, "ESI", "Current", "standardized_pmid_term.csv")
CONTENT_NOV_PATH = os.path.join(PROJECT_ROOT, "ESI", "Current", "content_novelty_evans_shi.csv")
CONTEXT_NOV_PATH = os.path.join(PROJECT_ROOT, "ESI", "Current", "context_novelty_evans_shi.csv")

MAX_ANCESTRY_SIZE = 5000
PRIMARY_WINDOW = 3
SENSITIVITY_WINDOW = 5
RNG_SEED = 42


@dataclass
class CorpusIndexes:
    """In-corpus citation indexes and paper metadata."""

    pmid_to_year: Dict[str, int]
    papers_by_year: Dict[int, List[str]]
    fwd: Dict[str, Set[str]]
    rev: Dict[str, Set[str]]
    y_max: int
    y_min: int
    country: Dict[str, str] = field(default_factory=dict)
    journal: Dict[str, str] = field(default_factory=dict)
    title: Dict[str, str] = field(default_factory=dict)
    content_pct: Dict[str, float] = field(default_factory=dict)
    context_pct: Dict[str, float] = field(default_factory=dict)
    n_edges: int = 0

    @property
    def n_papers(self) -> int:
        return len(self.pmid_to_year)


def load_corpus_indexes(
    papers_path: str = PAPERS_CORPUS_PATH,
    edges_path: str = EDGES_PATH,
    meta_path: str = PAPERS_META_PATH,
    load_novelty: bool = True,
) -> CorpusIndexes:
    """Build year maps, forward/reverse adjacency, and optional metadata."""
    pmid_to_year: Dict[str, int] = {}
    papers_by_year: Dict[int, List[str]] = defaultdict(list)

    with open(papers_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pmid = str(row["pmid"]).strip()
            yraw = row.get("publication_year") or ""
            if not pmid or not yraw:
                continue
            try:
                year = int(float(yraw))
            except ValueError:
                continue
            pmid_to_year[pmid] = year
            papers_by_year[year].append(pmid)

    if not pmid_to_year:
        raise SystemExit(f"No papers with years loaded from {papers_path}")

    y_min = min(pmid_to_year.values())
    y_max = max(pmid_to_year.values())

    fwd: Dict[str, Set[str]] = defaultdict(set)
    rev: Dict[str, Set[str]] = defaultdict(set)
    n_edges = 0
    with open(edges_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            citing = str(row["citing_pmid"]).strip()
            cited = str(row["cited_pmid"]).strip()
            if not citing or not cited or citing == cited:
                continue
            if citing not in pmid_to_year or cited not in pmid_to_year:
                continue
            fwd[citing].add(cited)
            rev[cited].add(citing)
            n_edges += 1

    country: Dict[str, str] = {}
    journal: Dict[str, str] = {}
    title: Dict[str, str] = {}
    if os.path.isfile(meta_path):
        with open(meta_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pmid = str(row["pmid"]).strip()
                if pmid not in pmid_to_year:
                    continue
                country[pmid] = (row.get("country") or "").strip()
                journal[pmid] = (row.get("journal") or "").strip()
                title[pmid] = (row.get("article_title") or "").strip()

    content_pct: Dict[str, float] = {}
    context_pct: Dict[str, float] = {}
    if load_novelty:
        content_pct = _load_novelty_pct(CONTENT_NOV_PATH, "content_novelty_faithful_pct")
        context_pct = _load_novelty_pct(CONTEXT_NOV_PATH, "context_novelty_faithful_pct")

    return CorpusIndexes(
        pmid_to_year=pmid_to_year,
        papers_by_year=dict(papers_by_year),
        fwd=dict(fwd),
        rev=dict(rev),
        y_max=y_max,
        y_min=y_min,
        country=country,
        journal=journal,
        title=title,
        content_pct=content_pct,
        context_pct=context_pct,
        n_edges=n_edges,
    )


def _load_novelty_pct(path: str, col: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not os.path.isfile(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pmid = str(row.get("pmid", "")).strip()
            raw = row.get(col) or ""
            if not pmid or not raw:
                continue
            try:
                out[pmid] = float(raw)
            except ValueError:
                continue
    return out


def ancestry_direct(focal: str, fwd: Dict[str, Set[str]]) -> Set[str]:
    """Primary ancestor set: papers directly cited by focal."""
    return set(fwd.get(focal, ()))


def ancestry_cumulative(
    focal: str,
    fwd: Dict[str, Set[str]],
    max_depth: int = 3,
    cap: int = MAX_ANCESTRY_SIZE,
) -> Dict[int, Set[str]]:
    """Cumulative BFS ancestry at depths 1..max_depth (sensitivity)."""
    result: Dict[int, Set[str]] = {}
    all_anc: Set[str] = set()
    frontier = {focal}
    for d in range(1, max_depth + 1):
        new_frontier: Set[str] = set()
        for p in frontier:
            new_frontier.update(fwd.get(p, ()))
        new_frontier.discard(focal)
        new_frontier -= all_anc
        all_anc.update(new_frontier)
        if len(all_anc) > cap:
            all_anc = set(list(all_anc)[:cap])
        result[d] = set(all_anc)
        frontier = new_frontier
        if not frontier:
            for dd in range(d + 1, max_depth + 1):
                result[dd] = set(result[d])
            break
    return result


@dataclass
class RoutingCounts:
    n_f: int = 0
    n_b: int = 0
    n_a: int = 0
    later_f: Set[str] = field(default_factory=set)
    later_b: Set[str] = field(default_factory=set)
    later_a: Set[str] = field(default_factory=set)

    @property
    def n_t(self) -> int:
        return self.n_f + self.n_b + self.n_a

    def proportions(self) -> Tuple[float, float, float, float, float]:
        """Return P_F, P_B, P_A, D, R_raw; NaN when N_T == 0."""
        nt = self.n_t
        if nt == 0:
            nan = float("nan")
            return nan, nan, nan, nan, nan
        pf = self.n_f / nt
        pb = self.n_b / nt
        pa = self.n_a / nt
        d = (self.n_f - self.n_b) / nt
        r_raw = 100.0 * pf
        return pf, pb, pa, d, r_raw


def classify_routing(
    focal: str,
    ancestors: Set[str],
    followup_years: Set[int],
    pmid_to_year: Dict[str, int],
    rev: Dict[str, Set[str]],
    fwd: Dict[str, Set[str]],
) -> RoutingCounts:
    """
    Classify each relevant later paper once into F / B / A*.

    Relevant = cites focal and/or at least one ancestor, published in followup_years.
    Unit = later paper (not citation edges).
    """
    if not ancestors or not followup_years:
        return RoutingCounts()

    # Candidates that cite the focal
    cite_focal: Set[str] = set()
    for j in rev.get(focal, ()):
        yj = pmid_to_year.get(j)
        if yj is not None and yj in followup_years and j != focal:
            cite_focal.add(j)

    # Candidates that cite any ancestor
    cite_anc: Set[str] = set()
    for a in ancestors:
        for j in rev.get(a, ()):
            yj = pmid_to_year.get(j)
            if yj is not None and yj in followup_years and j != focal:
                cite_anc.add(j)

    relevant = cite_focal | cite_anc
    later_f: Set[str] = set()
    later_b: Set[str] = set()
    later_a: Set[str] = set()

    for j in relevant:
        cites = fwd.get(j, set())
        cites_focal = focal in cites
        cites_anc = bool(cites & ancestors)
        if cites_focal and not cites_anc:
            later_f.add(j)
        elif cites_focal and cites_anc:
            later_b.add(j)
        elif (not cites_focal) and cites_anc:
            later_a.add(j)
        # else: should not occur given how relevant was built

    rc = RoutingCounts(
        n_f=len(later_f),
        n_b=len(later_b),
        n_a=len(later_a),
        later_f=later_f,
        later_b=later_b,
        later_a=later_a,
    )
    assert rc.n_f + rc.n_b + rc.n_a == rc.n_t
    assert later_f.isdisjoint(later_b) and later_f.isdisjoint(later_a) and later_b.isdisjoint(later_a)
    return rc


def followup_years(t_i: int, window: int, y_max: int) -> Optional[Set[int]]:
    """Return {t_i+1, ..., t_i+window} if complete within dataset, else None."""
    end = t_i + window
    if end > y_max:
        return None
    return set(range(t_i + 1, end + 1))


def eligibility_reason(
    pmid: str,
    idx: CorpusIndexes,
    window: int = PRIMARY_WINDOW,
) -> Optional[str]:
    """
    Return exclusion reason string, or None if eligible for primary analysis.

    Eligible when: known year, complete follow-up window, >=1 direct in-corpus ref.
    """
    if pmid not in idx.pmid_to_year:
        return "unknown_year"
    t_i = idx.pmid_to_year[pmid]
    if followup_years(t_i, window, idx.y_max) is None:
        return "incomplete_followup"
    if not ancestry_direct(pmid, idx.fwd):
        return "no_direct_in_corpus_refs"
    return None


def nan_safe_mean(vals: Iterable[float]) -> float:
    arr = [v for v in vals if v == v]  # drop NaN
    if not arr:
        return float("nan")
    return float(np.mean(arr))
