#!/usr/bin/env python3
"""
Map cited PMIDs in pmid_cited_pmids_wide_epmc_openalex.csv to journal titles via PubMed.

Output: pmid_epmc_journal.csv
  pmid, year, cited_journal_1, cited_journal_2, ... (aligned with cited_pmid_*)

Missing journals: "Not Found"
Cache (resume): tsv/pubmed_pmid_journal_cache.tsv

Usage:
  python build_pmid_epmc_journal.py
  python build_pmid_epmc_journal.py --resume
  python build_pmid_epmc_journal.py --write-only   # use cache only, build wide CSV
  python build_pmid_epmc_journal.py --limit-rows 100   # test

Env: NCBI_API_KEY (10 req/s vs 3 req/s without; strongly recommended)

Parallel esummary batches (--workers); global rate limit matches NCBI policy.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Set, Tuple

try:
    import certifi
    import requests
except ImportError:
    raise SystemExit("pip install requests certifi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TSV_DIR = os.path.join(SCRIPT_DIR, "tsv")
INPUT_WIDE = os.path.join(SCRIPT_DIR, "pmid_cited_pmids_wide_epmc_openalex.csv")
OUTPUT_WIDE = os.path.join(SCRIPT_DIR, "pmid_epmc_journal.csv")
CACHE_TSV = os.path.join(TSV_DIR, "pubmed_pmid_journal_cache.tsv")
CORPUS_CSV = os.path.join(
    SCRIPT_DIR, "..", "..", "citation_pipeline", "output", "papers_238k.csv"
)

ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
NOT_FOUND = "Not Found"
BATCH_SIZE = 200
LOG_EVERY_PMIDS = 10_000
DEFAULT_WORKERS = 20
MAX_WORKERS = 64
RPS_WITH_KEY = 9.5
RPS_WITHOUT_KEY = 2.8


class RateLimiter:
    def __init__(self, requests_per_second: float) -> None:
        self._interval = 1.0 / requests_per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
            self._next = max(now, self._next) + self._interval


def load_cache() -> Dict[str, str]:
    cache: Dict[str, str] = {}
    if not os.path.isfile(CACHE_TSV):
        return cache
    with open(CACHE_TSV, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0] != "pmid":
                cache[parts[0]] = parts[1]
    return cache


def append_cache_entries(entries: Dict[str, str]) -> None:
    os.makedirs(TSV_DIR, exist_ok=True)
    new = not os.path.isfile(CACHE_TSV)
    with open(CACHE_TSV, "a", encoding="utf-8") as f:
        if new:
            f.write("pmid\tjournal\n")
        for pmid, journal in entries.items():
            j = journal.replace("\t", " ").replace("\n", " ")
            f.write(f"{pmid}\t{j}\n")


def seed_cache_from_corpus(cache: Dict[str, str]) -> int:
    path = os.path.normpath(CORPUS_CSV)
    if not os.path.isfile(path):
        return 0
    added = 0
    batch: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pmid = row.get("pmid", "").strip()
            journal = (row.get("journal") or "").strip()
            if not pmid or pmid in cache or not journal:
                continue
            cache[pmid] = journal
            batch[pmid] = journal
            added += 1
            if len(batch) >= 5000:
                append_cache_entries(batch)
                batch.clear()
    if batch:
        append_cache_entries(batch)
    return added


def collect_unique_cited_pmids(limit_rows: int | None) -> Set[str]:
    uniq: Set[str] = set()
    with open(INPUT_WIDE, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for n, row in enumerate(reader, 1):
            for i in cited_idx:
                if i < len(row):
                    p = row[i].strip()
                    if p:
                        uniq.add(p)
            if limit_rows and n >= limit_rows:
                break
    return uniq


def esummary_journals(pmids: List[str], api_key: str | None) -> Dict[str, str]:
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}
    if api_key:
        params["api_key"] = api_key
    r = requests.get(
        ESUMMARY_URL, params=params, timeout=120, verify=certifi.where()
    )
    r.raise_for_status()
    data = r.json().get("result", {})
    out: Dict[str, str] = {}
    for uid in data.get("uids", []):
        rec = data.get(uid) or {}
        if rec.get("error"):
            out[uid] = NOT_FOUND
            continue
        journal = (rec.get("fulljournalname") or rec.get("source") or "").strip()
        out[uid] = journal if journal else NOT_FOUND
    for p in pmids:
        if p not in out:
            out[p] = NOT_FOUND
    return out


def esummary_journals_retry(
    pmids: List[str], api_key: str | None, limiter: RateLimiter
) -> Dict[str, str]:
    last_err: Exception | None = None
    for attempt in range(6):
        try:
            limiter.wait()
            return esummary_journals(pmids, api_key)
        except Exception as e:
            last_err = e
            time.sleep(min(2**attempt, 30))
    print(f"  batch failed after retries ({len(pmids)} PMIDs): {last_err}", flush=True)
    return {p: NOT_FOUND for p in pmids}


def fetch_missing_journals(
    need: List[str],
    cache: Dict[str, str],
    api_key: str | None,
    workers: int,
) -> None:
    todo = [p for p in need if p not in cache]
    if not todo:
        print("All cited PMIDs already in journal cache.")
        return
    rps = RPS_WITH_KEY if api_key else RPS_WITHOUT_KEY
    limiter = RateLimiter(rps)
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(
        f"Fetching journals for {len(todo):,} PMIDs "
        f"({len(batches):,} esummary batches of {BATCH_SIZE})...",
        flush=True,
    )
    print(
        f"Workers: {workers}  NCBI rate ~{rps:.1f} req/s  "
        f"(API key: {'yes' if api_key else 'no — set NCBI_API_KEY'})",
        flush=True,
    )
    start = time.time()
    done_pmids = 0
    last_log = 0
    state_lock = threading.Lock()

    def run_batch(batch: List[str]) -> Dict[str, str]:
        return esummary_journals_retry(batch, api_key, limiter)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_batch, b): len(b) for b in batches}
        for fut in as_completed(futures):
            n = futures[fut]
            found = fut.result()
            with state_lock:
                cache.update(found)
                append_cache_entries(found)
                done_pmids += n
                if done_pmids - last_log >= LOG_EVERY_PMIDS or done_pmids >= len(todo):
                    last_log = done_pmids
                    elapsed = time.time() - start
                    rate = done_pmids / elapsed if elapsed > 0 else 0.0
                    print(
                        f"  ...{done_pmids:,}/{len(todo):,} PMIDs  "
                        f"cache_size={len(cache):,}  "
                        f"{rate:,.0f} PMID/s  elapsed={elapsed:.0f}s",
                        flush=True,
                    )


def read_header_cited_cols() -> Tuple[List[str], List[int], int]:
    with open(INPUT_WIDE, "r", encoding="utf-8") as f:
        header = next(csv.reader(f))
    cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
    n = len(cited_idx)
    out_header = ["pmid", "year"] + [f"cited_journal_{j}" for j in range(1, n + 1)]
    return out_header, cited_idx, n


def write_wide_output(cache: Dict[str, str], limit_rows: int | None) -> None:
    out_header, cited_idx, n_j = read_header_cited_cols()
    print(f"Writing {OUTPUT_WIDE} ({n_j} journal columns)...")
    rows = 0
    with open(INPUT_WIDE, "r", encoding="utf-8") as fin, open(
        OUTPUT_WIDE, "w", newline="", encoding="utf-8"
    ) as fout:
        reader = csv.reader(fin)
        next(reader)
        writer = csv.writer(fout)
        writer.writerow(out_header)
        for row in reader:
            pmid = row[0] if row else ""
            year = row[1] if len(row) > 1 else ""
            journals: List[str] = []
            for i in cited_idx:
                cp = row[i].strip() if i < len(row) and row[i] else ""
                if not cp:
                    journals.append("")
                else:
                    journals.append(cache.get(cp, NOT_FOUND))
            writer.writerow([pmid, year] + journals)
            rows += 1
            if limit_rows and rows >= limit_rows:
                break
    print(f"Wrote {rows:,} rows -> {OUTPUT_WIDE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Use existing cache TSV")
    ap.add_argument(
        "--write-only",
        action="store_true",
        help="Skip API; build pmid_epmc_journal.csv from cache only",
    )
    ap.add_argument("--limit-rows", type=int, default=None, help="Test on N input rows")
    ap.add_argument("--skip-corpus-seed", action="store_true")
    ap.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Parallel esummary batch workers (default {DEFAULT_WORKERS})",
    )
    args = ap.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    workers = min(args.workers, MAX_WORKERS)
    if workers != args.workers:
        print(f"Note: capping --workers to {MAX_WORKERS}.", flush=True)

    if not os.path.isfile(INPUT_WIDE):
        raise SystemExit(f"Missing input: {INPUT_WIDE}")

    api_key = os.environ.get("NCBI_API_KEY")
    cache = load_cache() if args.resume or args.write_only else {}
    if not args.write_only and not args.skip_corpus_seed:
        n = seed_cache_from_corpus(cache)
        if n:
            print(f"Seeded {n:,} journals from corpus CSV into cache.")

    if not args.write_only:
        print("Collecting unique cited PMIDs from wide file...")
        uniq = collect_unique_cited_pmids(args.limit_rows)
        print(f"Unique cited PMIDs: {len(uniq):,}  (cache has {len(cache):,})")
        fetch_missing_journals(sorted(uniq), cache, api_key, workers)

    write_wide_output(cache, args.limit_rows)


if __name__ == "__main__":
    main()
