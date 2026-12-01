#!/usr/bin/env python3
"""
Clean pmid_epmc_journal.csv for Evans & Shi–style hypergraph use.

Per paper:
  - Drop empty cells
  - Drop invalid journal placeholders (Not Found, Not found in PubMed, etc.)
  - Deduplicate journals (case-insensitive), preserving first occurrence order
  - Left-pack into ref_1, ref_2, ...

Input:  pmid_epmc_journal.csv (cited_journal_* columns)
Output: pmid_epmc_journal_cleaned.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(SCRIPT_DIR, "pmid_epmc_journal.csv")
OUTPUT = os.path.join(SCRIPT_DIR, "pmid_epmc_journal_cleaned.csv")

INVALID_EXACT = {
    "not found",
    "not found in pubmed",
    "not found in pub med",
    "unknown",
    "n/a",
    "na",
    "none",
    "missing",
}


def is_invalid_journal(value: str) -> bool:
    v = value.strip()
    if not v:
        return True
    low = v.lower()
    if low in INVALID_EXACT:
        return True
    if re.match(r"^not\s+found", low):
        return True
    return False


def clean_row_journals(cells: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in cells:
        if is_invalid_journal(raw):
            continue
        j = raw.strip()
        key = j.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(j)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT)
    ap.add_argument("--output", default=OUTPUT)
    ap.add_argument("--in-place", action="store_true", help="Replace input CSV")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        raise SystemExit(f"Missing input: {args.input}")

    t0 = time.time()
    rows_out: list[tuple[str, str, list[str]]] = []
    max_refs = 0
    removed_invalid = 0
    removed_dupes = 0
    total_in_cells = 0

    with open(args.input, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        jidx = [i for i, c in enumerate(header) if c.startswith("cited_journal_")]
        if not jidx:
            jidx = [i for i, c in enumerate(header) if c.startswith("ref_")]
        if not jidx:
            raise SystemExit("No cited_journal_* or ref_* columns found")

        for row in reader:
            pmid = row[0] if row else ""
            year = row[1] if len(row) > 1 else ""
            raw = [row[i] if i < len(row) and row[i] else "" for i in jidx]
            total_in_cells += sum(1 for v in raw if v.strip())
            n_invalid = sum(1 for v in raw if v.strip() and is_invalid_journal(v))
            cleaned = clean_row_journals(raw)
            removed_invalid += n_invalid
            removed_dupes += (
                sum(1 for v in raw if v.strip() and not is_invalid_journal(v))
                - len(cleaned)
            )
            max_refs = max(max_refs, len(cleaned))
            rows_out.append((pmid, year, cleaned))

    out_path = args.input if args.in_place else args.output
    out_header = ["pmid", "year"] + [f"ref_{i}" for i in range(1, max_refs + 1)]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(out_header)
        for pmid, year, refs in rows_out:
            w.writerow([pmid, year] + refs + [""] * (max_refs - len(refs)))

    papers_with_2plus = sum(1 for _, _, r in rows_out if len(r) >= 2)
    print(f"Wrote {len(rows_out):,} rows -> {out_path}")
    print(f"  ref_ columns: {max_refs}")
    print(f"  Papers with >=2 unique journals: {papers_with_2plus:,}")
    print(f"  Removed invalid placeholders: {removed_invalid:,}")
    print(f"  Removed duplicate journals: {removed_dupes:,}")
    print(f"  Non-empty cells in (before): {total_in_cells:,}")
    print(f"  Non-empty cells out (after): {sum(len(r) for _, _, r in rows_out):,}")
    print(f"  Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
