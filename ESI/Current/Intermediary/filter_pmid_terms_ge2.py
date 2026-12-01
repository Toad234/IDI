#!/usr/bin/env python3
"""Keep papers with >=2 non-empty term_* cells from pmid_terms_wide_from_xml.csv."""

from __future__ import annotations

import argparse
import csv
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(SCRIPT_DIR, "pmid_terms_wide_from_xml.csv")
OUTPUT = os.path.join(SCRIPT_DIR, "pmid_terms_ge_2.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT)
    ap.add_argument("--output", default=OUTPUT)
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        raise SystemExit(f"Missing: {args.input}")

    t0 = time.time()
    kept = dropped = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(
        args.output, "w", newline="", encoding="utf-8"
    ) as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)
        header = next(reader)
        writer.writerow(header)
        tidx = [i for i, c in enumerate(header) if c.startswith("term_")]

        for row in reader:
            if not row:
                continue
            n = sum(1 for i in tidx if i < len(row) and row[i].strip())
            if n >= 2:
                writer.writerow(row)
                kept += 1
            else:
                dropped += 1

    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Kept (>={2} terms): {kept:,}")
    print(f"Dropped (<2 terms):  {dropped:,}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
