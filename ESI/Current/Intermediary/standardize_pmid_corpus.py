#!/usr/bin/env python3
"""
Inner-join pmid_terms_ge_2.csv and merged_pmid_to_journal.csv on pmid.

Outputs (same PMID set on both):
  standardized_pmid_journal.csv
  standardized_pmid_term.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TERMS_IN = os.path.join(SCRIPT_DIR, "pmid_terms_ge_2.csv")
JOURNAL_IN = os.path.join(SCRIPT_DIR, "merged_pmid_to_journal.csv")
TERMS_OUT = os.path.join(SCRIPT_DIR, "standardized_pmid_term.csv")
JOURNAL_OUT = os.path.join(SCRIPT_DIR, "standardized_pmid_journal.csv")


def load_pmids(path: str) -> set[str]:
    pmids: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row and row[0].strip():
                pmids.add(row[0].strip())
    return pmids


def filter_csv(src: str, dst: str, keep: set[str]) -> int:
    n = 0
    with open(src, "r", encoding="utf-8") as fin, open(
        dst, "w", newline="", encoding="utf-8"
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            if pmid in keep:
                writer.writerow(row)
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", default=TERMS_IN)
    ap.add_argument("--journal", default=JOURNAL_IN)
    ap.add_argument("--terms-out", default=TERMS_OUT)
    ap.add_argument("--journal-out", default=JOURNAL_OUT)
    args = ap.parse_args()

    for p in (args.terms, args.journal):
        if not os.path.isfile(p):
            raise SystemExit(f"Missing: {p}")

    t0 = time.time()
    t_pm = load_pmids(args.terms)
    j_pm = load_pmids(args.journal)
    overlap = t_pm & j_pm

    print(f"Terms (>={2}):     {len(t_pm):,} PMIDs")
    print(f"Journals (>={2}):  {len(j_pm):,} PMIDs")
    print(f"Intersection:      {len(overlap):,} PMIDs")
    print(f"  terms only:      {len(t_pm - j_pm):,}")
    print(f"  journal only:    {len(j_pm - t_pm):,}")

    if not overlap:
        raise SystemExit("No overlapping PMIDs.")

    nt = filter_csv(args.terms, args.terms_out, overlap)
    nj = filter_csv(args.journal, args.journal_out, overlap)

    if nt != nj or nt != len(overlap):
        raise SystemExit(
            f"Row count mismatch: terms={nt}, journal={nj}, overlap={len(overlap)}"
        )

    print(f"\nWrote {nt:,} rows -> {args.terms_out}")
    print(f"Wrote {nj:,} rows -> {args.journal_out}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
