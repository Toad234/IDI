#!/usr/bin/env python3
"""
Step 5: Join relevance and replacement results to the Evans & Shi ~160k set
        and produce a coverage report.

Reads:
  output/citation_relevance.csv
  output/replacement_summary.csv
  output/papers_corpus.csv
  merged_pmid_to_cited_pmid.csv  (papers with outgoing refs)
  output/citation_edges.csv
  ../ESI/Current/standardized_pmid_journal.csv

Outputs:
  output/citation_relevance_evans_shi.csv   – analysis cohort subset
  output/replacement_summary_evans_shi.csv
  output/coverage_report.txt
"""

import csv
import os
import time

import pandas as pd

from corpus_utils import (
    PAPERS_CORPUS_PATH,
    load_analysis_cohort_pmids,
    load_papers_corpus,
    resolve_analysis_cohort_path,
    resolve_merged_path,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")


def count_merged_rows_with_refs(merged_path: str) -> int:
    n = 0
    with open(merged_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for row in reader:
            if not row:
                continue
            if any(i < len(row) and row[i].strip() for i in cited_idx):
                n += 1
    return n


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-cohort", default=None)
    args = ap.parse_args()

    print("Step 5: Joining to analysis cohort and generating coverage report\n")
    start = time.time()

    if os.path.isfile(PAPERS_CORPUS_PATH):
        papers = pd.read_csv(PAPERS_CORPUS_PATH, dtype=str)
    else:
        papers = load_papers_corpus()

    merged_path = resolve_merged_path(None)
    n_papers_with_refs = count_merged_rows_with_refs(merged_path)

    edges = pd.read_csv(os.path.join(OUTPUT_DIR, "citation_edges.csv"), dtype=str)
    relevance = pd.read_csv(os.path.join(OUTPUT_DIR, "citation_relevance.csv"))
    replacement = pd.read_csv(os.path.join(OUTPUT_DIR, "replacement_summary.csv"))

    cit_col = "total_citations_in_corpus"
    if cit_col not in relevance.columns and "total_citations_in_238k" in relevance.columns:
        cit_col = "total_citations_in_238k"

    cohort_path = resolve_analysis_cohort_path(args.analysis_cohort)
    analysis_pmids = load_analysis_cohort_pmids(cohort_path)

    total_refs_matched = len(edges)

    relevance["pmid"] = relevance["pmid"].astype(str)
    replacement["pmid"] = replacement["pmid"].astype(str)

    rel_esi = relevance[relevance["pmid"].isin(analysis_pmids)].copy()
    rep_esi = replacement[replacement["pmid"].isin(analysis_pmids)].copy()

    rel_esi_path = os.path.join(OUTPUT_DIR, "citation_relevance_evans_shi.csv")
    rep_esi_path = os.path.join(OUTPUT_DIR, "replacement_summary_evans_shi.csv")
    rel_esi.to_csv(rel_esi_path, index=False)
    rep_esi.to_csv(rep_esi_path, index=False)
    print(f"Wrote {rel_esi_path}  ({len(rel_esi):,} rows)")
    print(f"Wrote {rep_esi_path}  ({len(rep_esi):,} rows)")

    n_total = len(papers)
    n_with_refs = n_papers_with_refs
    n_edges = len(edges)
    n_match_pmid = (edges["match_method"] == "pmid").sum()
    n_match_title = (edges["match_method"] == "title").sum()

    cited_at_least_once = (relevance[cit_col] > 0).sum()
    pct_cited = 100 * cited_at_least_once / n_total

    valid_rel = relevance[cit_col].notna().sum()
    pct_rel = 100 * valid_rel / n_total

    valid_d1 = replacement["replacement_score_full_depth1"].notna().sum()
    valid_d2 = replacement["replacement_score_full_depth2"].notna().sum()
    valid_d3 = replacement["replacement_score_full_depth3"].notna().sum()
    pct_d1 = 100 * valid_d1 / n_total
    pct_d2 = 100 * valid_d2 / n_total
    pct_d3 = 100 * valid_d3 / n_total

    n_esi_joined = len(rel_esi)

    report_lines = [
        "=" * 70,
        "CITATION PIPELINE – COVERAGE REPORT",
        "=" * 70,
        "",
        f"Total papers in corpus (merged PMIDs):           {n_total:>10,}",
        f"Papers with outgoing cited PMIDs in merged:      {n_with_refs:>10,}  "
        f"({100 * n_with_refs / n_total:.1f}%)",
        f"Citation edges (both papers in corpus):            {n_edges:>10,}",
        f"  matched by PMID:                                {n_match_pmid:>10,}",
        f"  matched by title:                               {n_match_title:>10,}",
        "",
        f"Papers with ≥1 later citation in corpus:          {cited_at_least_once:>10,}  "
        f"({pct_cited:.1f}%)",
        f"Papers with valid relevance metrics:               {valid_rel:>10,}  "
        f"({pct_rel:.1f}%)",
        f"Papers with valid depth-1 replacement:             {valid_d1:>10,}  "
        f"({pct_d1:.1f}%)",
        f"Papers with valid depth-2 replacement:             {valid_d2:>10,}  "
        f"({pct_d2:.1f}%)",
        f"Papers with valid depth-3 replacement:             {valid_d3:>10,}  "
        f"({pct_d3:.1f}%)",
        "",
        f"Evans & Shi papers after joining:                  {n_esi_joined:>10,}",
        f"Evans & Shi with replacement (depth 1):            "
        f"{rep_esi['replacement_score_full_depth1'].notna().sum():>10,}",
        "",
        "=" * 70,
    ]

    report = "\n".join(report_lines)
    print(f"\n{report}")

    report_path = os.path.join(OUTPUT_DIR, "coverage_report.txt")
    with open(report_path, "w") as f:
        f.write(report + "\n")
    print(f"\nWrote {report_path}")

    elapsed = time.time() - start
    print(f"Time: {elapsed:.1f}s")
    print("\nStep 5 complete. Full pipeline finished.")


if __name__ == "__main__":
    main()
