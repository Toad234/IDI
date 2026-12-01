#!/usr/bin/env python3
"""
Step 4: Compute citation replacement using ancestry at depths 1, 2, 3.

Reads:
  merged_pmid_to_cited_pmid.csv  – bibliography (XML + EPMC; replaces old ~210k XML-only ref coverage)
  output/citation_edges.csv      – in-corpus links for replacement ancestry
  output/papers_corpus.csv
  standardized_pmid_journal.csv  – 317k analysis cohort (all have merged refs after EPMC backfill)

Replacement graphs use in-corpus edges only (cited PMID must be a corpus row).
Papers with outgoing refs that cite only outside the corpus cannot get a score.

Outputs:
  output/replacement_annual.csv   – per (paper, depth, year) replacement metrics
  output/replacement_summary.csv  – one row per corpus paper (scores NaN when undefined)
"""

import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from corpus_utils import (
    PAPERS_CORPUS_PATH,
    load_analysis_cohort_pmids,
    load_papers_corpus,
    merged_reference_stats,
    outgoing_ref_counts_for_subset,
    resolve_analysis_cohort_path,
    resolve_merged_path,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

MAX_ANCESTRY_SIZE = 5000  # cap to avoid outlier blow-up

K_SMOOTH = 5

SCORE_SUFFIXES = ("3yr", "5yr", "full")
SCORE_COLS = [
    f"replacement_score_{suffix}_depth{d}"
    for d in (1, 2, 3)
    for suffix in SCORE_SUFFIXES
]


def build_graphs(edges_df):
    """Forward: citing → cited (in-corpus). Reverse: cited → {year: count}."""
    fwd = defaultdict(set)
    rev = defaultdict(lambda: defaultdict(int))
    for citing, cited, cyear in zip(
        edges_df["citing_pmid"], edges_df["cited_pmid"], edges_df["citing_year"]
    ):
        citing, cited = str(citing), str(cited)
        fwd[citing].add(cited)
        if pd.notna(cyear):
            rev[cited][int(cyear)] += 1
    return dict(fwd), dict(rev)


def get_ancestry_cumulative(focal, fwd, max_depth=3):
    result = {}
    all_anc = set()
    frontier = {focal}
    for d in range(1, max_depth + 1):
        new_frontier = set()
        for p in frontier:
            new_frontier.update(fwd.get(p, set()))
        new_frontier.discard(focal)
        new_frontier -= all_anc
        all_anc.update(new_frontier)
        if len(all_anc) > MAX_ANCESTRY_SIZE:
            all_anc = set(list(all_anc)[:MAX_ANCESTRY_SIZE])
        result[d] = frozenset(all_anc)
        frontier = new_frontier
        if not frontier:
            for dd in range(d + 1, max_depth + 1):
                result[dd] = result[d]
            break
    return result


def replacement_score(focal_cit, anc_cit, k=K_SMOOTH):
    return 100.0 * focal_cit / (focal_cit + anc_cit + k)


def empty_score_summary() -> dict[str, float]:
    return {c: np.nan for c in SCORE_COLS}


def main():
    print("Step 4: Computing citation replacement\n")
    start = time.time()

    merged_path = resolve_merged_path(None)
    mstats = merged_reference_stats(merged_path)

    if os.path.isfile(PAPERS_CORPUS_PATH):
        papers = pd.read_csv(PAPERS_CORPUS_PATH, dtype=str)
    else:
        papers = load_papers_corpus()
    papers["pmid"] = papers["pmid"].astype(str)
    papers["publication_year"] = pd.to_numeric(
        papers["publication_year"], errors="coerce"
    )

    edges = pd.read_csv(os.path.join(OUTPUT_DIR, "citation_edges.csv"), dtype=str)
    edges["citing_year"] = pd.to_numeric(edges["citing_year"], errors="coerce")

    print(f"Merged outgoing refs: {merged_path}")
    print(f"  Field corpus rows:                   {mstats['corpus_rows']:,}")
    print(
        f"  Field papers with bibliography:      {mstats['with_outgoing_refs']:,}  "
        f"(was ~210k XML-only before EPMC backfill)"
    )
    print(
        f"  Field papers with in-corpus links:    {mstats['with_in_corpus_outgoing']:,}  "
        f"(network edges, not bibliography size)"
    )

    analysis_pmids = load_analysis_cohort_pmids()
    corpus_pmids = set(papers["pmid"])
    std_any, std_in = outgoing_ref_counts_for_subset(
        merged_path, analysis_pmids, corpus_pmids
    )
    print(
        f"\n  Standardized analysis cohort:        {len(analysis_pmids):,}  "
        f"({resolve_analysis_cohort_path(None)})"
    )
    print(f"    With bibliography in merged:       {std_any:,}")
    print(f"    With in-corpus outgoing links:     {std_in:,}\n")

    print("Building in-corpus graphs from citation_edges.csv ...")
    fwd, rev = build_graphs(edges)
    max_year = int(edges["citing_year"].dropna().max())
    n_in_corpus_citers = len(fwd)
    n_in_corpus_cited = len(rev)
    print(f"  In-corpus citers (unique):           {n_in_corpus_citers:,}")
    print(f"  In-corpus cited (unique):            {n_in_corpus_cited:,}")
    print(f"  Citation edges:                      {len(edges):,}")
    print(f"  Max citing year:                     {max_year}\n")

    if n_in_corpus_citers != mstats["with_in_corpus_outgoing"]:
        # Row count vs unique citers (deduped citing PMIDs; self-cites removed in edges)
        print(
            "  Note: citers < rows with in-corpus refs when edges dedupe "
            f"({mstats['with_in_corpus_outgoing']:,} rows vs {n_in_corpus_citers:,} unique citers).\n"
        )

    pmid_meta = {}
    for _, r in papers.iterrows():
        pmid_meta[str(r["pmid"])] = {
            "publication_year": r["publication_year"],
            "country": r["country"] if pd.notna(r["country"]) else "",
            "article_title": r["article_title"] if pd.notna(r["article_title"]) else "",
            "journal": r["journal"] if pd.notna(r["journal"]) else "",
        }

    focal_pmids = sorted(p for p in fwd if p in pmid_meta)
    print(
        f"Computing replacement scores for {len(focal_pmids):,} field papers "
        f"with in-corpus bibliography links "
        f"({sum(1 for p in focal_pmids if p in analysis_pmids):,} in 317k cohort) ...\n"
    )

    computed: dict[str, dict] = {}
    rows_annual = []
    n_done = 0

    for focal in focal_pmids:
        meta = pmid_meta[focal]
        pub_year = meta["publication_year"]
        if pd.isna(pub_year):
            continue
        pub_year = int(pub_year)

        ancestry = get_ancestry_cumulative(focal, fwd, max_depth=3)
        focal_rev = rev.get(focal, {})

        summary = {
            "pmid": focal,
            "publication_year": pub_year,
            "country": meta["country"],
            "article_title": meta["article_title"],
            "journal": meta["journal"],
        }

        for depth in (1, 2, 3):
            anc_set = ancestry[depth]
            if not anc_set:
                for suffix in SCORE_SUFFIXES:
                    summary[f"replacement_score_{suffix}_depth{depth}"] = np.nan
                continue

            anc_year_counts = defaultdict(int)
            for a in anc_set:
                for y, c in rev.get(a, {}).items():
                    anc_year_counts[y] += c

            focal_total = 0
            anc_total = 0
            focal_3, anc_3 = 0, 0
            focal_5, anc_5 = 0, 0

            start_year = pub_year if focal_rev.get(pub_year, 0) > 0 else pub_year + 1

            for y in range(start_year, max_year + 1):
                fc = focal_rev.get(y, 0)
                ac = anc_year_counts.get(y, 0)
                ratio = fc / ac if ac > 0 else np.nan
                score = replacement_score(fc, ac)

                rows_annual.append(
                    (
                        focal,
                        pub_year,
                        meta["country"],
                        meta["article_title"],
                        meta["journal"],
                        depth,
                        y,
                        y - pub_year,
                        fc,
                        ac,
                        ratio,
                        score,
                    )
                )

                focal_total += fc
                anc_total += ac
                if y >= max_year - 2:
                    focal_3 += fc
                    anc_3 += ac
                if y >= max_year - 4:
                    focal_5 += fc
                    anc_5 += ac

            summary[f"replacement_score_3yr_depth{depth}"] = replacement_score(
                focal_3, anc_3
            )
            summary[f"replacement_score_5yr_depth{depth}"] = replacement_score(
                focal_5, anc_5
            )
            summary[f"replacement_score_full_depth{depth}"] = replacement_score(
                focal_total, anc_total
            )

        computed[focal] = summary
        n_done += 1
        if n_done % 5000 == 0:
            elapsed = time.time() - start
            print(f"  ...{n_done:,}/{len(focal_pmids):,} papers ({elapsed:.1f}s)")

    ann_cols = [
        "pmid",
        "publication_year",
        "country",
        "article_title",
        "journal",
        "ancestry_depth",
        "followup_year",
        "years_since_publication",
        "focal_citations",
        "ancestry_citations",
        "focal_to_ancestry_ratio",
        "replacement_score_0_100",
    ]
    ann_df = pd.DataFrame(rows_annual, columns=ann_cols)
    ann_path = os.path.join(OUTPUT_DIR, "replacement_annual.csv")
    ann_df.to_csv(ann_path, index=False)
    print(f"\nWrote {ann_path}  ({len(ann_df):,} rows)")

    sum_cols = [
        "pmid",
        "publication_year",
        "country",
        "article_title",
        "journal",
        *SCORE_COLS,
    ]
    summary_rows = []
    for pmid, meta in pmid_meta.items():
        pub_year = meta["publication_year"]
        row = {
            "pmid": pmid,
            "publication_year": pub_year,
            "country": meta["country"],
            "article_title": meta["article_title"],
            "journal": meta["journal"],
        }
        if pmid in computed:
            row.update({k: computed[pmid][k] for k in SCORE_COLS if k in computed[pmid]})
        else:
            row.update(empty_score_summary())
        summary_rows.append(row)

    sum_df = pd.DataFrame(summary_rows)
    for c in sum_cols:
        if c not in sum_df.columns:
            sum_df[c] = np.nan
    sum_df = sum_df[sum_cols]
    sum_path = os.path.join(OUTPUT_DIR, "replacement_summary.csv")
    sum_df.to_csv(sum_path, index=False)
    print(f"Wrote {sum_path}  ({len(sum_df):,} rows)")

    elapsed = time.time() - start
    d1_valid = sum_df["replacement_score_full_depth1"].notna().sum()
    d2_valid = sum_df["replacement_score_full_depth2"].notna().sum()
    d3_valid = sum_df["replacement_score_full_depth3"].notna().sum()
    print(f"\n{'=' * 60}")
    print("REPLACEMENT SUMMARY")
    print(f"{'=' * 60}")
    print(f"Corpus papers (summary rows):  {len(sum_df):,}")
    print(f"Standardized cohort (317k):    {len(analysis_pmids):,}")
    print(f"  With bibliography (merged):  {std_any:,}")
    print(f"  With in-corpus links:        {std_in:,}")
    print(f"Field with bibliography:       {mstats['with_outgoing_refs']:,}")
    print(f"With valid depth-1 replacement: {d1_valid:,}")
    print(f"With valid depth-2 replacement: {d2_valid:,}")
    print(f"With valid depth-3 replacement: {d3_valid:,}")
    print(f"Annual rows written:            {len(ann_df):,}")
    print(f"Time: {elapsed:.1f}s")
    print("\nStep 4 complete.")


if __name__ == "__main__":
    main()
