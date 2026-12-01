#!/usr/bin/env python3
"""
Step 3: Compute citation relevance for every paper in the corpus.

Reads:
  merged_pmid_to_cited_pmid.csv  – outgoing bibliography (cited_pmid columns)
  output/papers_corpus.csv
  output/citation_edges.csv      – in-field incoming links (both PMIDs in corpus)
  ../ESI/Current/standardized_pmid_journal.csv

Outputs:
  output/citation_relevance.csv
  output/annual_citations.csv

Metrics:
  n_outgoing_refs / has_outgoing_refs  – from merged (XML + EPMC backfill)
  total_citations_in_corpus            – incoming times cited by another corpus paper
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
    merged_outgoing_by_pmid,
    merged_reference_stats,
    resolve_analysis_cohort_path,
    resolve_merged_path,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis-cohort",
        default=None,
        help="PMID list for 317k-style analysis flag (default: standardized_pmid_*.csv)",
    )
    args = ap.parse_args()

    print("Step 3: Computing citation relevance\n")
    start = time.time()

    merged_path = resolve_merged_path(None)
    mstats = merged_reference_stats(merged_path)
    print(f"Merged refs: {merged_path}")
    print(f"  Papers with outgoing cited PMIDs: {mstats['with_outgoing_refs']:,}")
    print(
        f"  Papers citing ≥1 other corpus PMID: {mstats['with_in_corpus_outgoing']:,}"
    )
    print("Loading per-PMID outgoing ref counts from merged ...")
    outgoing = merged_outgoing_by_pmid(merged_path)

    if os.path.isfile(PAPERS_CORPUS_PATH):
        papers = pd.read_csv(PAPERS_CORPUS_PATH, dtype=str)
    else:
        papers = load_papers_corpus()
    papers["pmid"] = papers["pmid"].astype(str)
    papers["publication_year"] = pd.to_numeric(
        papers["publication_year"], errors="coerce"
    )

    edges = pd.read_csv(
        os.path.join(OUTPUT_DIR, "citation_edges.csv"), dtype=str
    )
    edges["citing_year"] = pd.to_numeric(edges["citing_year"], errors="coerce")
    edges["cited_year"] = pd.to_numeric(edges["cited_year"], errors="coerce")

    cohort_path = resolve_analysis_cohort_path(args.analysis_cohort)
    analysis_pmids = load_analysis_cohort_pmids(cohort_path)
    print(f"  Corpus papers:     {len(papers):,}")
    print(f"  Citation edges:    {len(edges):,}")
    print(f"  Analysis cohort:   {len(analysis_pmids):,}  ({cohort_path})")

    max_year = int(edges["citing_year"].dropna().max())
    print(f"  Max citing year:   {max_year}\n")

    cite_years = defaultdict(list)
    for cited, cyear in zip(edges["cited_pmid"], edges["citing_year"]):
        if pd.notna(cyear):
            cite_years[str(cited)].append(int(cyear))

    rows_rel = []
    rows_ann = []

    for _, p in papers.iterrows():
        pmid = str(p["pmid"])
        pub_year = p["publication_year"]
        country = p["country"] if pd.notna(p["country"]) else ""
        title = p["article_title"] if pd.notna(p["article_title"]) else ""
        journal = p["journal"] if pd.notna(p["journal"]) else ""

        n_out = outgoing.get(pmid, 0)
        has_out = n_out > 0

        years_list = cite_years.get(pmid, [])
        total_cit = len(years_list)

        if total_cit == 0:
            rows_rel.append(
                (
                    pmid,
                    pub_year,
                    country,
                    title,
                    journal,
                    n_out,
                    has_out,
                    0,
                    np.nan,
                    np.nan,
                    0,
                    np.nan,
                    np.nan,
                    0,
                    0,
                    np.nan,
                    False,
                    False,
                    pmid in analysis_pmids,
                )
            )
            continue

        first_y = min(years_list)
        last_y = max(years_list)
        span = last_y - first_y + 1
        yrs_since_last = max_year - last_y

        year_counts = defaultdict(int)
        for y in years_list:
            year_counts[y] += 1

        years_with_cit = len(year_counts)
        cit_last_3 = sum(
            year_counts.get(y, 0) for y in range(max_year - 2, max_year + 1)
        )
        cit_last_5 = sum(
            year_counts.get(y, 0) for y in range(max_year - 4, max_year + 1)
        )

        eligible_years = max_year - int(pub_year) if pd.notna(pub_year) else np.nan
        if pd.notna(eligible_years) and eligible_years > 0:
            persistence = years_with_cit / eligible_years
        else:
            persistence = np.nan

        rows_rel.append(
            (
                pmid,
                pub_year,
                country,
                title,
                journal,
                n_out,
                has_out,
                total_cit,
                first_y,
                last_y,
                years_with_cit,
                span,
                yrs_since_last,
                cit_last_3,
                cit_last_5,
                persistence,
                cit_last_3 > 0,
                cit_last_5 > 0,
                pmid in analysis_pmids,
            )
        )

        if pd.notna(pub_year):
            for y in sorted(year_counts):
                rows_ann.append(
                    (
                        pmid,
                        int(pub_year),
                        y,
                        y - int(pub_year),
                        year_counts[y],
                    )
                )

    rel_cols = [
        "pmid",
        "publication_year",
        "country",
        "article_title",
        "journal",
        "n_outgoing_refs",
        "has_outgoing_refs",
        "total_citations_in_corpus",
        "first_cited_year",
        "last_cited_year",
        "years_cited_count",
        "citation_span_years",
        "years_since_last_citation",
        "citations_last_3_years",
        "citations_last_5_years",
        "persistence_fraction",
        "has_recent_citation_3yr",
        "has_recent_citation_5yr",
        "in_standardized_corpus",
    ]
    rel_df = pd.DataFrame(rows_rel, columns=rel_cols)
    rel_path = os.path.join(OUTPUT_DIR, "citation_relevance.csv")
    rel_df.to_csv(rel_path, index=False)
    print(f"Wrote {rel_path}  ({len(rel_df):,} rows)")

    ann_cols = [
        "pmid",
        "publication_year",
        "followup_year",
        "years_since_publication",
        "annual_citations",
    ]
    ann_df = pd.DataFrame(rows_ann, columns=ann_cols)
    ann_path = os.path.join(OUTPUT_DIR, "annual_citations.csv")
    ann_df.to_csv(ann_path, index=False)
    print(f"Wrote {ann_path}  ({len(ann_df):,} rows)")

    out_mask = rel_df["has_outgoing_refs"]
    in_mask = rel_df["total_citations_in_corpus"] > 0
    cohort_mask = rel_df["in_standardized_corpus"]
    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print("CITATION RELEVANCE SUMMARY")
    print(f"{'=' * 60}")
    print(f"Papers in corpus:                      {len(rel_df):,}")
    print(
        f"With outgoing refs (merged bibliography): {out_mask.sum():,}  "
        f"({100 * out_mask.mean():.1f}%)"
    )
    print(
        f"With ≥1 incoming in-corpus citation:     {in_mask.sum():,}  "
        f"({100 * in_mask.mean():.1f}%)"
    )
    print(f"Papers with recent 3yr incoming cit:    {rel_df['has_recent_citation_3yr'].sum():,}")
    print(f"Papers with recent 5yr incoming cit:    {rel_df['has_recent_citation_5yr'].sum():,}")
    print(f"Papers in analysis cohort:              {cohort_mask.sum():,}")
    print(f"Time: {elapsed:.1f}s")
    print("\nStep 3 complete.")


if __name__ == "__main__":
    main()
