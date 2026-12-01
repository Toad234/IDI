#!/usr/bin/env python3
"""
Merge focal pmid -> cited_pmid wide tables.

Base: pmid_cited_pmids_wide_from_xml.csv (full corpus)
Fill:  pmid_cited_pmids_wide_epmc_openalex.csv where XML row has no cited PMIDs

Output: merged_pmid_to_cited_pmid.csv
  pmid, year, cited_pmid_1, ...
"""

from __future__ import annotations

import argparse
import csv
import os
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INTER = os.path.join(SCRIPT_DIR, "Intermediary")
XML_WIDE = os.path.join(INTER, "pmid_cited_pmids_wide_from_xml.csv")
EPMC_WIDE = os.path.join(INTER, "pmid_cited_pmids_wide_epmc_openalex.csv")
OUTPUT = os.path.join(SCRIPT_DIR, "merged_pmid_to_cited_pmid.csv")


def cited_list(row: list[str], idx: list[int]) -> list[str]:
    out: list[str] = []
    for i in idx:
        if i < len(row):
            p = row[i].strip()
            if p:
                out.append(p)
    return out


def load_epmc(path: str) -> dict[str, tuple[str, list[str]]]:
    by_pmid: dict[str, tuple[str, list[str]]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            year = row[1].strip() if len(row) > 1 else ""
            cited = cited_list(row, idx)
            by_pmid[pmid] = (year, cited)
    return by_pmid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", default=XML_WIDE)
    ap.add_argument("--epmc", default=EPMC_WIDE)
    ap.add_argument("--output", default=OUTPUT)
    args = ap.parse_args()

    for p in (args.xml, args.epmc):
        if not os.path.isfile(p):
            raise SystemExit(f"Missing: {p}")

    t0 = time.time()
    print("Loading EPMC wide index...")
    epmc = load_epmc(args.epmc)
    print(f"  {len(epmc):,} PMIDs in EPMC file")

    filled_from_epmc = 0
    kept_xml = 0
    still_empty = 0
    max_refs = 0
    rows_out: list[tuple[str, str, list[str]]] = []

    print("Merging from XML wide (streaming)...")
    with open(args.xml, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        xidx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]

        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            year = row[1].strip() if len(row) > 1 else ""
            xml_cited = cited_list(row, xidx)

            if xml_cited:
                cited = xml_cited
                kept_xml += 1
            elif pmid in epmc:
                ey, ec = epmc[pmid]
                if not year and ey:
                    year = ey
                cited = ec
                if cited:
                    filled_from_epmc += 1
                else:
                    still_empty += 1
            else:
                cited = []
                still_empty += 1

            max_refs = max(max_refs, len(cited))
            rows_out.append((pmid, year, cited))

    out_header = ["pmid", "year"] + [
        f"cited_pmid_{i}" for i in range(1, max_refs + 1)
    ]
    print(f"Writing {args.output} ({max_refs} cited_pmid columns)...")
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(out_header)
        for pmid, year, cited in rows_out:
            w.writerow([pmid, year] + cited + [""] * (max_refs - len(cited)))

    print(f"Rows: {len(rows_out):,}")
    print(f"  Kept XML refs (non-empty): {kept_xml:,}")
    print(f"  Filled from EPMC (XML empty): {filled_from_epmc:,}")
    print(f"  Still no outgoing refs: {still_empty:,}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
