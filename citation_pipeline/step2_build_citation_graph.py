#!/usr/bin/env python3
"""
Step 2: Build the in-corpus citation graph (who in the field cites whom).

Corpus = every PMID row in merged_pmid_to_cited_pmid.csv.

Reads:
  citation_pipeline/merged_pmid_to_cited_pmid.csv  – corpus + outgoing cited PMIDs
  optional papers_metadata.csv (Step 1)              – country / title / journal enrich

Outputs:
  output/papers_corpus.csv   – one row per corpus paper
  output/citation_edges.csv  – citing_pmid | citing_year | citing_country |
                                cited_pmid  | cited_year  | match_method

Only edges where both citing and cited PMIDs are corpus rows are kept.
match_method is always "pmid".
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from collections import defaultdict

import pandas as pd

from corpus_utils import (
    enrich_with_metadata,
    load_corpus_from_merged,
    merged_reference_stats,
    resolve_merged_path,
    resolve_metadata_path,
    write_papers_corpus,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

csv.field_size_limit(2**30)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build citation graph from merged wide PMIDs")
    ap.add_argument(
        "--merged-cited",
        default=None,
        help="Corpus + outgoing refs (default: merged_pmid_to_cited_pmid.csv)",
    )
    ap.add_argument(
        "--metadata",
        default=None,
        help="Optional pmid metadata CSV (country, title, journal)",
    )
    ap.add_argument(
        "--limit-rows",
        type=int,
        default=None,
        help="Process only first N rows of merged file (testing)",
    )
    args = ap.parse_args()

    merged_path = resolve_merged_path(args.merged_cited)
    metadata_path = resolve_metadata_path(args.metadata)

    print("Step 2: Building citation graph\n")
    start = time.time()

    corpus_df = load_corpus_from_merged(merged_path)
    corpus_df = enrich_with_metadata(corpus_df, metadata_path)
    corpus_pmids = set(corpus_df["pmid"])
    pmid_to_year = dict(
        zip(corpus_df["pmid"], corpus_df["publication_year"].fillna(""))
    )
    pmid_to_country = dict(zip(corpus_df["pmid"], corpus_df["country"].fillna("")))

    print(f"Corpus: {merged_path}")
    print(f"  Corpus size: {len(corpus_pmids):,} PMIDs")
    if metadata_path:
        print(f"  Metadata enrich: {metadata_path}")
    print(f"Streaming outgoing refs ...\n")

    edges: list[tuple[str, str, str, str, str, str]] = []
    counts: dict[str, int] = defaultdict(int)
    total_refs = 0
    n_rows = 0

    with open(merged_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        if not cited_idx:
            raise SystemExit("No cited_pmid_* columns in merged file")

        for row in reader:
            if not row:
                continue
            n_rows += 1
            citing_pmid = row[0].strip()
            citing_year = row[1].strip() if len(row) > 1 else ""
            if not citing_year:
                citing_year = pmid_to_year.get(citing_pmid, "")
            citing_country = pmid_to_country.get(citing_pmid, "")

            if citing_pmid not in corpus_pmids:
                counts["citing_not_in_corpus"] += 1
                if args.limit_rows and n_rows >= args.limit_rows:
                    break
                continue

            for i in cited_idx:
                if i >= len(row):
                    break
                cited_pmid = row[i].strip()
                if not cited_pmid:
                    continue
                total_refs += 1

                if cited_pmid not in corpus_pmids:
                    counts["out_of_corpus"] += 1
                    continue

                edges.append(
                    (
                        citing_pmid,
                        citing_year,
                        citing_country,
                        cited_pmid,
                        pmid_to_year.get(cited_pmid, ""),
                        "pmid",
                    )
                )
                counts["in_corpus"] += 1

            if n_rows % 25_000 == 0:
                elapsed = time.time() - start
                print(
                    f"  ...{n_rows:,} papers  refs={total_refs:,}  "
                    f"in_corpus={counts['in_corpus']:,}  ({elapsed:.1f}s)"
                )

            if args.limit_rows and n_rows >= args.limit_rows:
                break

    print("\nDeduplicating edges ...")
    edges_df = pd.DataFrame(
        edges,
        columns=[
            "citing_pmid",
            "citing_year",
            "citing_country",
            "cited_pmid",
            "cited_year",
            "match_method",
        ],
    )
    n_raw = len(edges_df)
    edges_df = edges_df[edges_df["citing_pmid"] != edges_df["cited_pmid"]]
    n_self = n_raw - len(edges_df)
    edges_df = edges_df.drop_duplicates(subset=["citing_pmid", "cited_pmid"])
    n_dups = n_raw - n_self - len(edges_df)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not args.limit_rows:
        papers_path = write_papers_corpus(corpus_df)
        print(f"Wrote {papers_path}  ({len(corpus_df):,} rows)")

    edges_path = os.path.join(OUTPUT_DIR, "citation_edges.csv")
    edges_df.to_csv(edges_path, index=False)

    elapsed = time.time() - start
    n_citing = edges_df["citing_pmid"].nunique() if len(edges_df) else 0
    n_cited = edges_df["cited_pmid"].nunique() if len(edges_df) else 0

    print(f"\n{'=' * 60}")
    print("CITATION GRAPH STATISTICS")
    print(f"{'=' * 60}")
    print(f"Merged rows processed:        {n_rows:,}")
    mstats = merged_reference_stats(merged_path)
    print(f"Papers with outgoing refs:    {mstats['with_outgoing_refs']:,}")
    print(f"Papers with in-corpus cites:  {mstats['with_in_corpus_outgoing']:,}")
    print(f"Outgoing cited PMIDs seen:    {total_refs:,}")
    print(f"  → in-corpus edges (raw):    {counts['in_corpus']:,}  "
          f"({100 * counts['in_corpus'] / max(total_refs, 1):.1f}%)")
    print(f"  → cited PMID out of corpus: {counts['out_of_corpus']:,}  "
          f"({100 * counts['out_of_corpus'] / max(total_refs, 1):.1f}%)")
    if counts["citing_not_in_corpus"]:
        print(f"Rows citing PMID not in corpus: {counts['citing_not_in_corpus']:,}")
    print(f"Self-citations removed:       {n_self:,}")
    print(f"Duplicate edges removed:      {n_dups:,}")
    print(f"Final citation edges:         {len(edges_df):,}")
    print(f"Unique citing papers:         {n_citing:,}")
    print(f"Unique cited papers:          {n_cited:,}")
    print(f"Time: {elapsed:.1f}s")
    print(f"\nWrote {edges_path}")
    print("Step 2 complete.")


if __name__ == "__main__":
    main()
