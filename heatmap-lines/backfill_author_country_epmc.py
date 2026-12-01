#!/usr/bin/env python3
"""
Backfill AUTHOR-origin country for empty rows via Europe PMC.

Uses EPMC affiliation text (article-level or first author), then parses a
country name from that string — same author-origin idea as PubMed AffiliationInfo.

Does NOT use journal / venue / publisher country.

Reads:  pmid_country.csv  (fills rows with empty country)
Cache:  tsv/epmc_pmid_author_country_cache.tsv
Writes: pmid_country.csv  (updates in place; source=epmc when filled)
        also appends filled rows to pubmed_pmid_author_country_cache.tsv

Usage:
  python backfill_author_country_epmc.py --resume
  python backfill_author_country_epmc.py --limit 200
  python backfill_author_country_epmc.py --write-only
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

try:
    import certifi
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    raise SystemExit("pip install requests certifi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from fetch_pmid_country_pubmed import (  # noqa: E402
    COUNTRY_ALIASES,
    COUNTRY_NAMES,
    country_from_affiliation,
)

PMID_COUNTRY_CSV = os.path.join(SCRIPT_DIR, "pmid_country.csv")
TSV_DIR = os.path.join(SCRIPT_DIR, "tsv")
EPMC_CACHE = os.path.join(TSV_DIR, "epmc_pmid_author_country_cache.tsv")
AUTHOR_CACHE = os.path.join(TSV_DIR, "pubmed_pmid_author_country_cache.tsv")

EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

SOURCE_EPMC = "epmc"
SOURCE_MISSING = "missing"

LOG_EVERY = 100
DEFAULT_WORKERS = 32
WRITE_EVERY = 100

_UK_POSTCODE = re.compile(
    r"\b([A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2})\b", re.I
)

_thread_local = threading.local()
_write_lock = threading.Lock()


def session() -> requests.Session:
    """Per-thread Session — avoids pool lock contention across many workers."""
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s
    s = requests.Session()
    # Do NOT auto-retry 429 with backoff — that collapses throughput under load.
    retry = Retry(
        total=2,
        connect=2,
        read=2,
        backoff_factor=0.2,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    _thread_local.session = s
    return s


def parse_affiliation_country(aff: str) -> str:
    """AUTHOR-origin from affiliation text (fast path only)."""
    c = country_from_affiliation(aff)
    if c:
        return c
    if not aff or not aff.strip():
        return ""
    part = aff.split(";")[0]
    # Cheap mid-string alias check on comma tokens (no 276 regex scans)
    for tok in part.replace(";", ",").split(","):
        key = tok.strip(" .").lower()
        if key in COUNTRY_ALIASES:
            return COUNTRY_ALIASES[key]
        for name in COUNTRY_NAMES:
            if key == name.lower():
                return name
    if _UK_POSTCODE.search(part):
        return "United Kingdom"
    return ""


def epmc_affiliation_text(result: dict) -> str:
    """Prefer article affiliation; else first author's first affiliation string."""
    aff = (result.get("affiliation") or "").strip()
    if aff:
        return aff
    authors = (result.get("authorList") or {}).get("author") or []
    if not isinstance(authors, list):
        return ""
    for a in authors:
        details = a.get("authorAffiliationDetailsList") or {}
        items = details.get("authorAffiliation") or []
        if isinstance(items, dict):
            items = [items]
        for item in items:
            t = (item.get("affiliation") or "").strip()
            if t:
                return t
    return ""


def fetch_epmc_author_country(pmid: str) -> str:
    r = session().get(
        EPMC_SEARCH,
        params={
            "query": f"EXT_ID:{pmid} AND SRC:MED",
            "format": "json",
            "resultType": "core",
            "pageSize": 1,
        },
        timeout=45,
        verify=certifi.where(),
    )
    if r.status_code == 429:
        time.sleep(1.0)
        r = session().get(
            EPMC_SEARCH,
            params={
                "query": f"EXT_ID:{pmid} AND SRC:MED",
                "format": "json",
                "resultType": "core",
                "pageSize": 1,
            },
            timeout=45,
            verify=certifi.where(),
        )
    if r.status_code == 404:
        return ""
    r.raise_for_status()
    results = (r.json().get("resultList") or {}).get("result") or []
    if not results:
        return ""
    aff = epmc_affiliation_text(results[0])
    return parse_affiliation_country(aff)


def load_empty_pmids(path: str, limit: Optional[int]) -> List[str]:
    out: List[str] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (row.get("country") or "").strip():
                continue
            p = (row.get("pmid") or "").strip()
            if p:
                out.append(p)
            if limit is not None and len(out) >= limit:
                break
    return out


def load_cache(path: str) -> Dict[str, Tuple[str, str]]:
    cache: Dict[str, Tuple[str, str]] = {}
    if not os.path.isfile(path):
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("pmid\t"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            pmid = parts[0].strip()
            country = parts[1].strip() if len(parts) > 1 else ""
            source = parts[2].strip() if len(parts) > 2 else SOURCE_EPMC
            if pmid:
                cache[pmid] = (country, source)
    return cache


def append_cache(entries: Dict[str, Tuple[str, str]], path: str) -> None:
    if not entries:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.isfile(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("pmid\tcountry\tsource\n")
        for pmid, (country, source) in entries.items():
            c = country.replace("\t", " ").replace("\n", " ")
            s = source.replace("\t", " ").replace("\n", " ")
            f.write(f"{pmid}\t{c}\t{s}\n")


def fetch_one(pmid: str) -> Tuple[str, Optional[str]]:
    try:
        return pmid, fetch_epmc_author_country(pmid)
    except Exception as e:
        print(f"  fail {pmid}: {e}", flush=True)
        return pmid, None


def run_fetch(
    todo: List[str],
    cache: Dict[str, Tuple[str, str]],
    cache_path: str,
    workers: int,
) -> None:
    if not todo:
        print("Nothing to fetch from Europe PMC.")
        return
    print(
        f"Europe PMC AUTHOR-origin backfill for {len(todo):,} PMIDs "
        f"(workers={workers})",
        flush=True,
    )
    print(f"Checkpoint: {cache_path}  (Ctrl-C safe; --resume)", flush=True)

    start = time.time()
    done = 0
    last_log = 0
    filled = 0
    pending_writes: Dict[str, Tuple[str, str]] = {}
    lock = threading.Lock()
    max_pending = max(workers * 2, 32)
    it = iter(todo)

    def submit_next(pool: ThreadPoolExecutor, futures: dict) -> bool:
        try:
            pmid = next(it)
        except StopIteration:
            return False
        futures[pool.submit(fetch_one, pmid)] = pmid
        return True

    def flush_writes() -> None:
        nonlocal pending_writes
        if not pending_writes:
            return
        batch = pending_writes
        pending_writes = {}
        append_cache(batch, cache_path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: dict = {}
        for _ in range(max_pending):
            if not submit_next(pool, futures):
                break
        while futures:
            finished = [f for f in list(futures.keys()) if f.done()]
            if not finished:
                time.sleep(0.01)
                continue
            for fut in finished:
                futures.pop(fut)
                try:
                    pmid, country = fut.result()
                except Exception as e:
                    print(f"  worker exception: {e}", flush=True)
                    submit_next(pool, futures)
                    continue
                with lock:
                    done += 1
                    if country is not None:
                        source = SOURCE_EPMC if country else SOURCE_MISSING
                        entry = (country, source)
                        cache[pmid] = entry
                        pending_writes[pmid] = entry
                        if country:
                            filled += 1
                    if len(pending_writes) >= WRITE_EVERY:
                        flush_writes()
                    if done - last_log >= LOG_EVERY or done >= len(todo):
                        last_log = done
                        elapsed = time.time() - start
                        rate = done / elapsed if elapsed else 0
                        print(
                            f"  ...{done:,}/{len(todo):,}  "
                            f"filled={filled:,}  "
                            f"{rate:,.0f} PMID/s  elapsed={elapsed:.0f}s",
                            flush=True,
                        )
                submit_next(pool, futures)
    with lock:
        flush_writes()


def apply_to_csv(
    csv_path: str,
    epmc_cache: Dict[str, Tuple[str, str]],
    author_cache_path: str,
) -> None:
    """Update pmid_country.csv: only overwrite empty countries from EPMC cache."""
    rows: List[dict] = []
    n_fill = 0
    n_still = 0
    author_append: Dict[str, Tuple[str, str]] = {}

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["pmid", "country", "source"]
        for row in reader:
            pmid = (row.get("pmid") or "").strip()
            country = (row.get("country") or "").strip()
            if not country and pmid in epmc_cache:
                epmc_c, _ = epmc_cache[pmid]
                if epmc_c:
                    row["country"] = epmc_c
                    row["source"] = SOURCE_EPMC
                    n_fill += 1
                    author_append[pmid] = (epmc_c, SOURCE_EPMC)
                else:
                    row["source"] = SOURCE_MISSING
                    n_still += 1
            elif not country:
                n_still += 1
            rows.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    append_cache(author_append, author_cache_path)
    print(
        f"Updated {csv_path}\n"
        f"  newly filled from Europe PMC: {n_fill:,}\n"
        f"  still empty: {n_still:,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Europe PMC AUTHOR-origin country backfill (empty rows only)"
    )
    ap.add_argument("--input", default=PMID_COUNTRY_CSV)
    ap.add_argument("--cache", default=EPMC_CACHE)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--write-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = ap.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    workers = args.workers

    if not os.path.isfile(args.input):
        raise SystemExit(f"Missing {args.input}")

    empty = load_empty_pmids(args.input, args.limit)
    print(f"Empty author-country PMIDs: {len(empty):,}", flush=True)
    print(
        "Mode: Europe PMC affiliation text → country "
        "(AUTHOR origin — NOT journal)",
        flush=True,
    )

    cache = load_cache(args.cache)
    print(f"EPMC cache loaded: {len(cache):,}  ({args.cache})", flush=True)

    if not args.write_only:
        todo = [p for p in empty if p not in cache]
        print(f"Still need Europe PMC fetch: {len(todo):,}", flush=True)
        run_fetch(todo, cache, args.cache, workers)
        cache = load_cache(args.cache)

    apply_to_csv(args.input, cache, AUTHOR_CACHE)


if __name__ == "__main__":
    main()
