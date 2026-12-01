#!/usr/bin/env python3
"""
Merge XML/legacy cleaned journal refs with EPMC-backfill cleaned refs.

Inputs:
  pmid_journal_ref_cleaned_standardized.csv  (ref_*)
  pmid_epmc_journal_cleaned.csv              (ref_*)

Output:
  merged_pmid_to_journal.csv

Same PMID in both files: union refs, dedupe (case-insensitive), preserve order
(standardized first, then EPMC extras).

Only papers with >=2 unique journals are kept (Evans & Shi context hyperedges).
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Dict, List, Tuple

from clean_pmid_epmc_journal import clean_row_journals, is_invalid_journal

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STD = os.path.join(SCRIPT_DIR, "pmid_journal_ref_cleaned_standardized.csv")
EPMC = os.path.join(SCRIPT_DIR, "pmid_epmc_journal_cleaned.csv")
OUT = os.path.join(SCRIPT_DIR, "merged_pmid_to_journal.csv")


def read_refs(path: str) -> Dict[str, Tuple[str, List[str]]]:
    by_pmid: Dict[str, Tuple[str, List[str]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        ref_idx = [i for i, c in enumerate(header) if c.startswith("ref_")]
        if not ref_idx:
            ref_idx = [
                i for i, c in enumerate(header) if c.startswith("cited_journal_")
            ]
        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            year = row[1].strip() if len(row) > 1 else ""
            raw = [row[i] if i < len(row) and row[i] else "" for i in ref_idx]
            refs = clean_row_journals(raw)
            if pmid in by_pmid:
                y0, r0 = by_pmid[pmid]
                by_pmid[pmid] = (y0 or year, clean_row_journals(r0 + refs))
            else:
                by_pmid[pmid] = (year, refs)
    return by_pmid


def merge_maps(
    a: Dict[str, Tuple[str, List[str]]], b: Dict[str, Tuple[str, List[str]]]
) -> Dict[str, Tuple[str, List[str]]]:
    out = dict(a)
    for pmid, (year, refs) in b.items():
        if pmid not in out:
            out[pmid] = (year, refs)
            continue
        y0, r0 = out[pmid]
        out[pmid] = (y0 or year, clean_row_journals(r0 + refs))
    return out


def write_merged(data: Dict[str, Tuple[str, List[str]]], path: str) -> None:
    max_refs = max((len(r) for _, r in data.values()), default=0)
    header = ["pmid", "year"] + [f"ref_{i}" for i in range(1, max_refs + 1)]
    rows = sorted(data.items(), key=lambda x: x[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pmid, (year, refs) in rows:
            w.writerow([pmid, year] + refs + [""] * (max_refs - len(refs)))


def summarize(data: Dict[str, Tuple[str, List[str]]]) -> None:
    n = len(data)
    ge1 = sum(1 for _, r in data.values() if len(r) >= 1)
    ge2 = sum(1 for _, r in data.values() if len(r) >= 2)
    max_refs = max((len(r) for _, r in data.values()), default=0)
    print(f"Papers: {n:,}")
    print(f"  >=1 unique journal: {ge1:,}")
    print(f"  >=2 unique journals: {ge2:,}")
    print(f"  Max refs in any row: {max_refs}")
    print(f"  Wide columns (ref_*): {max_refs}  (+ pmid, year)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--standardized", default=STD)
    ap.add_argument("--epmc", default=EPMC)
    ap.add_argument("--output", default=OUT)
    args = ap.parse_args()

    for p in (args.standardized, args.epmc):
        if not os.path.isfile(p):
            raise SystemExit(f"Missing: {p}")

    t0 = time.time()
    std = read_refs(args.standardized)
    epmc = read_refs(args.epmc)
    overlap = set(std) & set(epmc)
    merged = merge_maps(std, epmc)
    before = len(merged)
    merged = {
        pmid: (year, refs)
        for pmid, (year, refs) in merged.items()
        if len(refs) >= 2
    }
    dropped = before - len(merged)
    write_merged(merged, args.output)

    print(f"Loaded standardized: {len(std):,}  EPMC cleaned: {len(epmc):,}")
    print(f"PMID overlap: {len(overlap):,}")
    print(f"Dropped papers with <2 unique journals: {dropped:,}")
    print(f"Wrote -> {args.output}")
    summarize(merged)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
