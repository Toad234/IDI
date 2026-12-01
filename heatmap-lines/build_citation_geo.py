#!/usr/bin/env python3
"""
Build citation-geography lookup tables for annual citation heatmaps.

Purpose (academic):
  Trace the geographic diffusion of a paper's influence: where the paper
  originates (author affiliation country) and, year by year, which countries
  cite it. This supports analyses of knowledge transfer, regional uptake, and
  North–South / core–periphery citation asymmetries.

Sources:
  - pmid_country.csv                         → author country
  - citation_pipeline/merged_pmid_to_cited_pmid.csv
      (pmid, year, cited_pmid_*)             → citing paper year + references
  - year is taken from the citation file; optionally cross-checked with
    ESI/Current/standardized_pmid_journal.csv for seed papers missing there

Outputs (under heatmap-lines/data/):
  - pmid_year_country.csv   pmid, year, country  (empty countries excluded)
  - citation_geo.sqlite     indexed reverse graph for fast PMID queries
      tables: pmid_meta(pmid, year, country)
              cited_by(cited_pmid, citing_pmid, citing_year)

The wide citation file lists references each paper cites. We invert it so that
querying a seed PMID returns papers that cite it (incoming citations).

Usage:
  python build_citation_geo.py
  python build_citation_geo.py --edges-csv   # also write full long edge CSV
"""

from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
import time
from typing import Dict, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_COUNTRY = os.path.join(SCRIPT_DIR, "pmid_country.csv")
DEFAULT_CITATIONS = os.path.join(
    ROOT, "citation_pipeline", "merged_pmid_to_cited_pmid.csv"
)
DEFAULT_YEARS = os.path.join(
    ROOT, "ESI", "Current", "standardized_pmid_journal.csv"
)
OUT_DIR = os.path.join(SCRIPT_DIR, "data")


def load_countries(path: str) -> Dict[str, str]:
    """pmid → country; drop empty / missing."""
    out: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pmid = (row.get("pmid") or "").strip()
            country = (row.get("country") or "").strip()
            if not pmid or not country or country.lower() == "missing":
                continue
            out[pmid] = country
    return out


def load_years(path: str) -> Dict[str, int]:
    """pmid → year from journal table (lean columns only)."""
    out: Dict[str, int] = {}
    if not os.path.isfile(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        try:
            i_pmid = header.index("pmid")
            i_year = header.index("year")
        except ValueError as e:
            raise SystemExit(f"year file missing pmid/year columns: {e}") from e
        for row in reader:
            if len(row) <= max(i_pmid, i_year):
                continue
            pmid = row[i_pmid].strip()
            y = row[i_year].strip()
            if not pmid or not y:
                continue
            try:
                out[pmid] = int(float(y))
            except ValueError:
                continue
    return out


def write_pmid_year_country(
    path: str,
    countries: Dict[str, str],
    years_from_cit: Dict[str, int],
    years_extra: Dict[str, int],
) -> int:
    """Merge year + country; exclude empty countries."""
    pmids = sorted(countries.keys(), key=lambda x: int(x) if x.isdigit() else x)
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "year", "country"])
        for pmid in pmids:
            year = years_from_cit.get(pmid, years_extra.get(pmid))
            year_s = "" if year is None else str(year)
            w.writerow([pmid, year_s, countries[pmid]])
            n += 1
    return n


def build_sqlite(
    db_path: str,
    citations_path: str,
    countries: Dict[str, str],
    years_extra: Dict[str, int],
    edges_csv: Optional[str] = None,
) -> Dict[str, int]:
    """
    Stream the wide citation file once:
      - record citing pmid year
      - invert cited_pmid_* → cited_by rows
      - optionally write a long edge CSV (cited_pmid, citing_pmid, citing_year,
        citing_country[, cited_country, cited_year])
    Only citing papers with a non-empty country are stored (map-ready).
    """
    if os.path.exists(db_path):
        os.remove(db_path)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=OFF")
    cur.execute("PRAGMA synchronous=OFF")
    cur.execute("PRAGMA temp_store=MEMORY")
    cur.execute(
        """
        CREATE TABLE pmid_meta (
            pmid TEXT PRIMARY KEY,
            year INTEGER,
            country TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE cited_by (
            cited_pmid TEXT NOT NULL,
            citing_pmid TEXT NOT NULL,
            citing_year INTEGER,
            citing_country TEXT NOT NULL
        )
        """
    )

    # Seed meta for all known countries (year filled as we see citing rows / extra).
    years_from_cit: Dict[str, int] = {}
    meta_rows = []
    for pmid, country in countries.items():
        y = years_extra.get(pmid)
        meta_rows.append((pmid, y, country))
    cur.executemany(
        "INSERT INTO pmid_meta(pmid, year, country) VALUES (?,?,?)", meta_rows
    )

    edge_f = None
    edge_w = None
    if edges_csv:
        edge_f = open(edges_csv, "w", newline="", encoding="utf-8")
        edge_w = csv.writer(edge_f)
        edge_w.writerow(
            [
                "cited_pmid",
                "cited_country",
                "cited_year",
                "citing_pmid",
                "citing_country",
                "citing_year",
            ]
        )

    n_rows = 0
    n_edges_raw = 0
    n_edges_kept = 0
    batch = []
    t0 = time.time()

    with open(citations_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) < 3 or header[0] != "pmid" or header[1] != "year":
            raise SystemExit(
                f"Unexpected citation header start: {header[:5]}"
            )

        for row in reader:
            n_rows += 1
            if len(row) < 2:
                continue
            citing_pmid = row[0].strip()
            year_s = row[1].strip()
            citing_year: Optional[int] = None
            if year_s:
                try:
                    citing_year = int(float(year_s))
                    years_from_cit[citing_pmid] = citing_year
                except ValueError:
                    citing_year = None

            citing_country = countries.get(citing_pmid)
            if not citing_country:
                # Still track year for meta update later; skip edges (no country).
                continue

            for cell in row[2:]:
                cited = cell.strip()
                # Drop blanks / non-PMID noise (e.g. literal "0").
                if not cited or not cited.isdigit() or cited == "0":
                    continue
                n_edges_raw += 1
                batch.append(
                    (cited, citing_pmid, citing_year, citing_country)
                )
                n_edges_kept += 1
                if edge_w is not None:
                    cited_country = countries.get(cited, "")
                    cited_year = years_extra.get(cited, years_from_cit.get(cited))
                    edge_w.writerow(
                        [
                            cited,
                            cited_country,
                            "" if cited_year is None else cited_year,
                            citing_pmid,
                            citing_country,
                            "" if citing_year is None else citing_year,
                        ]
                    )

            if len(batch) >= 50_000:
                cur.executemany(
                    "INSERT INTO cited_by VALUES (?,?,?,?)", batch
                )
                batch.clear()

            if n_rows % 50_000 == 0:
                elapsed = time.time() - t0
                print(
                    f"  rows={n_rows:,} kept_edges={n_edges_kept:,} "
                    f"({elapsed:.0f}s)",
                    flush=True,
                )

    if batch:
        cur.executemany("INSERT INTO cited_by VALUES (?,?,?,?)", batch)

    # Prefer years observed on citing rows in the citation file.
    print("  updating years on pmid_meta …", flush=True)
    cur.executemany(
        "UPDATE pmid_meta SET year = ? WHERE pmid = ?",
        [(y, pmid) for pmid, y in years_from_cit.items()],
    )
    conn.commit()

    print("  creating indexes …", flush=True)
    cur.execute(
        "CREATE INDEX idx_cited_by_cited ON cited_by(cited_pmid)"
    )
    cur.execute(
        "CREATE INDEX idx_cited_by_year ON cited_by(citing_year)"
    )
    conn.commit()

    # Export pmid_year_country from meta.
    cur.execute(
        "SELECT pmid, year, country FROM pmid_meta ORDER BY CAST(pmid AS INTEGER)"
    )
    meta_path = os.path.join(OUT_DIR, "pmid_year_country.csv")
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "year", "country"])
        n_meta = 0
        for pmid, year, country in cur:
            w.writerow([pmid, "" if year is None else year, country])
            n_meta += 1

    if edge_f is not None:
        edge_f.close()

    stats = {
        "citing_rows": n_rows,
        "edges_raw_from_country_citers": n_edges_raw,
        "edges_kept": n_edges_kept,
        "pmid_meta": n_meta,
        "countries": len(countries),
    }
    conn.close()
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--country-csv", default=DEFAULT_COUNTRY)
    p.add_argument("--citations-csv", default=DEFAULT_CITATIONS)
    p.add_argument("--years-csv", default=DEFAULT_YEARS)
    p.add_argument(
        "--edges-csv",
        action="store_true",
        help="Also write data/citation_geo_trace.csv (large; ~all kept edges)",
    )
    p.add_argument("--out-dir", default=OUT_DIR)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    db_path = os.path.join(args.out_dir, "citation_geo.sqlite")
    edges_path = (
        os.path.join(args.out_dir, "citation_geo_trace.csv")
        if args.edges_csv
        else None
    )

    print("Loading countries (excluding empty) …", flush=True)
    countries = load_countries(args.country_csv)
    print(f"  {len(countries):,} PMIDs with country", flush=True)

    print("Loading supplemental years …", flush=True)
    years_extra = load_years(args.years_csv)
    print(f"  {len(years_extra):,} years from journal file", flush=True)

    print("Building SQLite reverse citation index …", flush=True)
    stats = build_sqlite(
        db_path,
        args.citations_csv,
        countries,
        years_extra,
        edges_csv=edges_path,
    )
    print("Done.", flush=True)
    for k, v in stats.items():
        print(f"  {k}: {v:,}")
    print(f"  db: {db_path}")
    print(f"  meta csv: {os.path.join(args.out_dir, 'pmid_year_country.csv')}")
    if edges_path:
        print(f"  edges csv: {edges_path}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
