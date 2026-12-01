#!/usr/bin/env python3
"""
Backfill cited PMIDs for needs_api_backfill=yes PMIDs via Europe PMC + OpenAlex.

- No PubMed API.
- Union of unique cited PMIDs (Europe PMC first, then OpenAlex additions).
- Does not modify pmid_cited_pmids_wide_from_xml.csv.
- Resume: progress TSV + long CSV (append per cited PMID).

OpenAlex: no account required; ?mailto= identifies you for the polite API pool.

Outputs (ESI/Current/):
  tsv/backfill_epmc_openalex_progress.tsv
  backfill_epmc_openalex_cited_long.csv     — pmid, year, ref_order, cited_pmid
  pmid_cited_pmids_wide_epmc_openalex.csv   — wide (end of run or --finalize-only)

Usage:
  python backfill_cited_pmids_epmc_openalex.py --resume
  python backfill_cited_pmids_epmc_openalex.py --resume 2>&1 | tee backfill_epmc_openalex.log
  python backfill_cited_pmids_epmc_openalex.py --finalize-only
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Dict, Iterator, List, Optional, Set, Tuple

try:
    import certifi
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
except ImportError:
    print("Install: pip install requests certifi", file=sys.stderr)
    raise

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TSV_DIR = os.path.join(SCRIPT_DIR, "tsv")
COVERAGE_CSV = os.path.join(SCRIPT_DIR, "pmid_citation_coverage.csv")
PROGRESS_TSV = os.path.join(TSV_DIR, "backfill_epmc_openalex_progress.tsv")
CITED_LONG_CSV = os.path.join(SCRIPT_DIR, "backfill_epmc_openalex_cited_long.csv")
WIDE_CSV = os.path.join(SCRIPT_DIR, "pmid_cited_pmids_wide_epmc_openalex.csv")

DEFAULT_OPENALEX_MAILTO = "olivercafferty@gmail.com"

EPMC_REF_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}/references"
EPMC_ART_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/MED/{pmid}"
EPMC_PAGE = 1000
LOG_EVERY = 1000
SLEEP_EPMC = 0.01
SLEEP_OA = 0.03
OA_BATCH = 50
MAX_WORKERS = 100
HTTP_RETRIES = 5
EPMC_TIMEOUT = 45

_write_lock = threading.Lock()
_thread_local = threading.local()


def _session() -> requests.Session:
    if not getattr(_thread_local, "session", None):
        s = requests.Session()
        retry = Retry(
            total=HTTP_RETRIES,
            connect=HTTP_RETRIES,
            read=HTTP_RETRIES,
            backoff_factor=0.8,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4)
        s.mount("https://", adapter)
        _thread_local.session = s
    return _thread_local.session


def http_get(url: str, **kwargs) -> requests.Response:
    kwargs.setdefault("timeout", EPMC_TIMEOUT)
    kwargs.setdefault("verify", certifi.where())
    last_err: Optional[Exception] = None
    for attempt in range(HTTP_RETRIES):
        try:
            return _session().get(url, **kwargs)
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError) as e:
            last_err = e
            time.sleep(min(30, 1.5 ** attempt))
    assert last_err is not None
    raise last_err


def load_backfill_queue() -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with open(COVERAGE_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("needs_api_backfill") != "yes":
                continue
            rows.append((row["pmid"], row.get("year") or ""))
    return rows


def load_done_pmids() -> Set[str]:
    done: Set[str] = set()
    if not os.path.isfile(PROGRESS_TSV):
        return done
    with open(PROGRESS_TSV, "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts and parts[0]:
                done.add(parts[0])
    return done


def append_progress(
    pmid: str, year: str, n_epmc: int, n_oa: int, n_merged: int, status: str
) -> None:
    os.makedirs(TSV_DIR, exist_ok=True)
    new = not os.path.isfile(PROGRESS_TSV)
    with open(PROGRESS_TSV, "a", encoding="utf-8") as f:
        if new:
            f.write("pmid\tyear\tn_epmc\tn_openalex\tn_merged\tstatus\tts\n")
        f.write(
            f"{pmid}\t{year}\t{n_epmc}\t{n_oa}\t{n_merged}\t{status}\t{int(time.time())}\n"
        )


def append_cited_long_csv(pmid: str, year: str, cited: List[str]) -> None:
    new = not os.path.isfile(CITED_LONG_CSV)
    with open(CITED_LONG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["pmid", "year", "ref_order", "cited_pmid"])
        for i, cp in enumerate(cited, 1):
            w.writerow([pmid, year, i, cp])
        f.flush()
        os.fsync(f.fileno())


def persist_result(
    pmid: str,
    year: str,
    epmc: List[str],
    oa: List[str],
    merged: List[str],
    status: str,
) -> None:
    with _write_lock:
        append_cited_long_csv(pmid, year, merged)
        append_progress(pmid, year, len(epmc), len(oa), len(merged), status)


def fetch_europepmc_pmids(pmid: str) -> List[str]:
    """Cited PMIDs in bibliography order (citedOrder)."""
    ordered: List[Tuple[int, str]] = []
    offset = 1
    hit_count = None
    while True:
        r = http_get(
            EPMC_REF_URL.format(pmid=pmid),
            params={"pageSize": EPMC_PAGE, "format": "json", "offSet": offset},
        )
        r.raise_for_status()
        data = r.json()
        if hit_count is None:
            hit_count = int(data.get("hitCount") or 0)
        refs = data.get("referenceList", {}).get("reference") or []
        if isinstance(refs, dict):
            refs = [refs]
        for ref in refs:
            rid = ref.get("id")
            if not rid:
                continue
            if ref.get("source") == "MED" or ref.get("match") == "Y":
                order = int(ref.get("citedOrder") or 0)
                ordered.append((order, str(rid).strip()))
        if offset + EPMC_PAGE > hit_count or not refs:
            break
        offset += EPMC_PAGE
        time.sleep(0.01)
    ordered.sort(key=lambda x: (x[0], x[1]))
    seen: Set[str] = set()
    out: List[str] = []
    for _, pid in ordered:
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def fetch_openalex_pmids(pmid: str, mailto: str) -> List[str]:
    """Resolve referenced works to PMIDs, preserving OpenAlex reference order."""
    r = http_get(
        f"https://api.openalex.org/works/pmid:{pmid}",
        params={"mailto": mailto},
        timeout=90,
    )
    if r.status_code == 404:
        art = http_get(
            EPMC_ART_URL.format(pmid=pmid),
            params={"format": "json"},
            timeout=60,
        )
        if art.ok:
            res = art.json().get("resultList", {}).get("result") or []
            doi = res[0].get("doi") if res else None
            if doi:
                r = http_get(
                    f"https://api.openalex.org/works/https://doi.org/{doi}",
                    params={"mailto": mailto},
                    timeout=90,
                )
    if r.status_code == 404:
        return []
    r.raise_for_status()
    rw = r.json().get("referenced_works") or []
    if not rw:
        return []

    id_to_pmid: Dict[str, str] = {}
    for i in range(0, len(rw), OA_BATCH):
        batch = rw[i : i + OA_BATCH]
        pipe = "|".join(w.replace("https://openalex.org/", "") for w in batch)
        for attempt in range(5):
            rr = http_get(
                "https://api.openalex.org/works",
                params={
                    "filter": f"openalex_id:{pipe}",
                    "select": "id,ids",
                    "per-page": OA_BATCH,
                    "mailto": mailto,
                },
                timeout=90,
            )
            if rr.status_code == 429:
                time.sleep(min(30, 2 ** attempt))
                continue
            rr.raise_for_status()
            for item in rr.json().get("results", []):
                wid = item.get("id", "")
                pm = (item.get("ids") or {}).get("pmid")
                if pm:
                    id_to_pmid[wid] = str(pm).replace("https://pubmed.ncbi.nlm.nih.gov/", "")
            break
        time.sleep(SLEEP_OA)

    out: List[str] = []
    seen: Set[str] = set()
    for wid in rw:
        pm = id_to_pmid.get(wid)
        if pm and pm not in seen:
            seen.add(pm)
            out.append(pm)
    return out


def merge_unique(epmc: List[str], openalex: List[str]) -> List[str]:
    seen: Set[str] = set()
    merged: List[str] = []
    for pid in epmc + openalex:
        if pid not in seen:
            seen.add(pid)
            merged.append(pid)
    return merged


def process_one_pmid(
    pmid: str, year: str, mailto: str, skip_openalex: bool
) -> Tuple[str, str, List[str], List[str], List[str], str]:
    try:
        epmc = fetch_europepmc_pmids(pmid)
        time.sleep(SLEEP_EPMC)
        if skip_openalex:
            oa: List[str] = []
            merged = epmc
        else:
            oa = fetch_openalex_pmids(pmid, mailto)
            merged = merge_unique(epmc, oa)
        return pmid, year, epmc, oa, merged, "ok"
    except Exception as e:
        print(f"  ERROR {pmid}: {e}", flush=True)
        return pmid, year, [], [], [], "error"


def write_wide_csv_from_long(path: str = WIDE_CSV) -> Tuple[int, int]:
    if not os.path.isfile(CITED_LONG_CSV):
        print("No long CSV yet; nothing to finalize.")
        return 0, 0

    by_pmid: Dict[str, Tuple[str, List[str]]] = {}
    with open(CITED_LONG_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        grouped: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
        years: Dict[str, str] = {}
        for row in reader:
            pmid = row["pmid"]
            years[pmid] = row.get("year") or ""
            grouped[pmid].append((int(row["ref_order"]), row["cited_pmid"]))
        for pmid, pairs in grouped.items():
            pairs.sort(key=lambda x: x[0])
            by_pmid[pmid] = (years[pmid], [p for _, p in pairs])

    if os.path.isfile(PROGRESS_TSV):
        with open(PROGRESS_TSV, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[0] not in by_pmid:
                    by_pmid[parts[0]] = (parts[1], [])

    max_c = max((len(c) for _, c in by_pmid.values()), default=0)
    records = sorted(by_pmid.items(), key=lambda x: x[0])
    header = ["pmid", "year"] + [f"cited_pmid_{i}" for i in range(1, max_c + 1)]
    with_c = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pmid, (year, cited) in records:
            if cited:
                with_c += 1
            row = [pmid, year] + cited + [""] * (max_c - len(cited))
            w.writerow(row)
    return len(records), with_c


def run_fetch(
    resume: bool, limit: Optional[int], workers: int, skip_openalex: bool
) -> None:
    mailto = os.environ.get("OPENALEX_MAILTO", DEFAULT_OPENALEX_MAILTO)
    queue = load_backfill_queue()
    done = load_done_pmids() if resume else set()
    if not resume:
        for p in (PROGRESS_TSV, CITED_LONG_CSV):
            if os.path.isfile(p):
                os.remove(p)

    todo = [(p, y) for p, y in queue if p not in done]
    if limit:
        todo = todo[:limit]

    total = len(queue)
    print(f"Backfill queue: {total:,} PMIDs (needs_api_backfill=yes)")
    print(f"To process this run: {len(todo):,}  (already done: {len(done):,})")
    print(f"Workers: {workers}  OpenAlex mailto: {mailto}")
    if skip_openalex:
        print("Sources: Europe PMC only (--skip-openalex)")
    else:
        print("Sources: Europe PMC + OpenAlex (union, unique PMIDs)")
    print(f"Long CSV: {CITED_LONG_CSV}")
    print(f"Wide CSV: {WIDE_CSV} (built at end; use --finalize-only if stopped early)")
    print(f"Progress: {PROGRESS_TSV}")

    start = time.time()
    processed_this_run = 0
    n_with = 0
    last_pmid = ""
    stats_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo_iter: Iterator[Tuple[str, str]] = iter(todo)
        in_flight = set()
        backlog = max(workers * 2, 1)

        def submit_next() -> None:
            try:
                pmid, year = next(todo_iter)
            except StopIteration:
                return
            in_flight.add(
                pool.submit(process_one_pmid, pmid, year, mailto, skip_openalex)
            )

        for _ in range(min(backlog, len(todo))):
            submit_next()

        while in_flight:
            done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done_set:
                pmid, year, epmc, oa, merged, status = fut.result()
                persist_result(pmid, year, epmc, oa, merged, status)
                with stats_lock:
                    processed_this_run += 1
                    if merged:
                        n_with += 1
                    last_pmid = pmid
                    n_done = processed_this_run
                    n_with_snap = n_with
                    last_snap = last_pmid

                if n_done % LOG_EVERY == 0 or n_done == len(todo):
                    elapsed = time.time() - start
                    done_total = len(done) + n_done
                    print(
                        f"[{done_total:,}/{total:,}] "
                        f"last_pmid={last_snap}  with_citations={n_with_snap:,}  "
                        f"elapsed={elapsed:.0f}s",
                        flush=True,
                    )
                submit_next()

    print("Fetch pass finished. Building wide CSV...")
    n_rows, n_with_all = write_wide_csv_from_long()
    print(f"Wrote {WIDE_CSV}  rows={n_rows:,}  with>=1 cited_pmid={n_with_all:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Skip PMIDs in progress TSV")
    ap.add_argument("--limit", type=int, default=None, help="Max PMIDs to fetch (test)")
    ap.add_argument(
        "--workers",
        type=int,
        default=100,
        help=f"Parallel PMID workers (default: 100, max: {MAX_WORKERS})",
    )
    ap.add_argument(
        "--finalize-only",
        action="store_true",
        help="Rebuild wide CSV from long CSV only (no API calls)",
    )
    ap.add_argument(
        "--skip-openalex",
        action="store_true",
        help="Europe PMC only (faster; fewer cited PMIDs than EPMC+OpenAlex)",
    )
    args = ap.parse_args()

    if args.finalize_only:
        n_rows, n_with = write_wide_csv_from_long()
        print(f"Wrote {WIDE_CSV}  rows={n_rows:,}  with>=1 cited_pmid={n_with:,}")
        return

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    workers = min(args.workers, MAX_WORKERS)
    if workers != args.workers:
        print(f"Note: capping workers to {MAX_WORKERS}.", flush=True)

    run_fetch(
        resume=args.resume,
        limit=args.limit,
        workers=workers,
        skip_openalex=args.skip_openalex,
    )


if __name__ == "__main__":
    main()
