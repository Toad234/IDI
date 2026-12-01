#!/usr/bin/env python3
"""
Backfill AUTHOR-origin country for empty rows via OpenAlex.

Uses first authorship's institution country_code only.
Does NOT use journal / venue / publisher country.

Reads:  pmid_country.csv  (fills rows with empty country)
Cache:  tsv/openalex_pmid_author_country_cache.tsv
Writes: pmid_country.csv  (updates in place; source=openalex when filled)
        also appends filled rows to pubmed_pmid_author_country_cache.tsv

Usage:
  python backfill_author_country_openalex.py --resume
  python backfill_author_country_openalex.py --resume --workers 4 --rps 8
  python backfill_author_country_openalex.py --write-only

Defaults stay under OpenAlex polite pool (~10 req/s with mailto).
429 responses use Retry-After / backoff and are NOT cached (safe to --resume).

Env optional: OPENALEX_MAILTO (default matches ESI backfill)
"""

from __future__ import annotations

import argparse
import csv
import os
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
PMID_COUNTRY_CSV = os.path.join(SCRIPT_DIR, "pmid_country.csv")
TSV_DIR = os.path.join(SCRIPT_DIR, "tsv")
OA_CACHE = os.path.join(TSV_DIR, "openalex_pmid_author_country_cache.tsv")
AUTHOR_CACHE = os.path.join(TSV_DIR, "pubmed_pmid_author_country_cache.tsv")

DEFAULT_MAILTO = "olivercafferty@gmail.com"
OA_URL = "https://api.openalex.org/works/pmid:{pmid}"

SOURCE_OPENALEX = "openalex"
SOURCE_MISSING = "missing"

LOG_EVERY = 100
# OpenAlex polite pool ≈ 10 req/s with mailto; stay under that.
DEFAULT_WORKERS = 4
DEFAULT_RPS = 8.0
WRITE_EVERY = 100
MAX_429_RETRIES = 20

# ISO 3166-1 alpha-2 → canonical names (AUTHOR institution country)
ISO2_TO_COUNTRY: Dict[str, str] = {
    "AF": "Afghanistan",
    "AL": "Albania",
    "DZ": "Algeria",
    "AD": "Andorra",
    "AO": "Angola",
    "AG": "Antigua and Barbuda",
    "AR": "Argentina",
    "AM": "Armenia",
    "AU": "Australia",
    "AT": "Austria",
    "AZ": "Azerbaijan",
    "BS": "Bahamas",
    "BH": "Bahrain",
    "BD": "Bangladesh",
    "BB": "Barbados",
    "BY": "Belarus",
    "BE": "Belgium",
    "BZ": "Belize",
    "BJ": "Benin",
    "BT": "Bhutan",
    "BO": "Bolivia",
    "BA": "Bosnia and Herzegovina",
    "BW": "Botswana",
    "BR": "Brazil",
    "BN": "Brunei",
    "BG": "Bulgaria",
    "BF": "Burkina Faso",
    "BI": "Burundi",
    "CV": "Cabo Verde",
    "KH": "Cambodia",
    "CM": "Cameroon",
    "CA": "Canada",
    "CF": "Central African Republic",
    "TD": "Chad",
    "CL": "Chile",
    "CN": "China",
    "CO": "Colombia",
    "KM": "Comoros",
    "CG": "Republic of the Congo",
    "CD": "Democratic Republic of the Congo",
    "CR": "Costa Rica",
    "CI": "Côte d'Ivoire",
    "HR": "Croatia",
    "CU": "Cuba",
    "CY": "Cyprus",
    "CZ": "Czechia",
    "DK": "Denmark",
    "DJ": "Djibouti",
    "DM": "Dominica",
    "DO": "Dominican Republic",
    "EC": "Ecuador",
    "EG": "Egypt",
    "SV": "El Salvador",
    "GQ": "Equatorial Guinea",
    "ER": "Eritrea",
    "EE": "Estonia",
    "SZ": "Eswatini",
    "ET": "Ethiopia",
    "FJ": "Fiji",
    "FI": "Finland",
    "FR": "France",
    "GA": "Gabon",
    "GM": "Gambia",
    "GE": "Georgia",
    "DE": "Germany",
    "GH": "Ghana",
    "GR": "Greece",
    "GD": "Grenada",
    "GT": "Guatemala",
    "GN": "Guinea",
    "GW": "Guinea-Bissau",
    "GY": "Guyana",
    "HT": "Haiti",
    "HN": "Honduras",
    "HK": "Hong Kong",
    "HU": "Hungary",
    "IS": "Iceland",
    "IN": "India",
    "ID": "Indonesia",
    "IR": "Iran",
    "IQ": "Iraq",
    "IE": "Ireland",
    "IL": "Israel",
    "IT": "Italy",
    "JM": "Jamaica",
    "JP": "Japan",
    "JO": "Jordan",
    "KZ": "Kazakhstan",
    "KE": "Kenya",
    "KI": "Kiribati",
    "KP": "North Korea",
    "KR": "South Korea",
    "KW": "Kuwait",
    "KG": "Kyrgyzstan",
    "LA": "Laos",
    "LV": "Latvia",
    "LB": "Lebanon",
    "LS": "Lesotho",
    "LR": "Liberia",
    "LY": "Libya",
    "LI": "Liechtenstein",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "MO": "Macao",
    "MG": "Madagascar",
    "MW": "Malawi",
    "MY": "Malaysia",
    "MV": "Maldives",
    "ML": "Mali",
    "MT": "Malta",
    "MH": "Marshall Islands",
    "MR": "Mauritania",
    "MU": "Mauritius",
    "MX": "Mexico",
    "FM": "Micronesia",
    "MD": "Moldova",
    "MC": "Monaco",
    "MN": "Mongolia",
    "ME": "Montenegro",
    "MA": "Morocco",
    "MZ": "Mozambique",
    "MM": "Myanmar",
    "NA": "Namibia",
    "NR": "Nauru",
    "NP": "Nepal",
    "NL": "Netherlands",
    "NZ": "New Zealand",
    "NI": "Nicaragua",
    "NE": "Niger",
    "NG": "Nigeria",
    "MK": "North Macedonia",
    "NO": "Norway",
    "OM": "Oman",
    "PK": "Pakistan",
    "PW": "Palau",
    "PS": "Palestine",
    "PA": "Panama",
    "PG": "Papua New Guinea",
    "PY": "Paraguay",
    "PE": "Peru",
    "PH": "Philippines",
    "PL": "Poland",
    "PT": "Portugal",
    "QA": "Qatar",
    "RO": "Romania",
    "RU": "Russia",
    "RW": "Rwanda",
    "KN": "Saint Kitts and Nevis",
    "LC": "Saint Lucia",
    "VC": "Saint Vincent and the Grenadines",
    "WS": "Samoa",
    "SM": "San Marino",
    "ST": "Sao Tome and Principe",
    "SA": "Saudi Arabia",
    "SN": "Senegal",
    "RS": "Serbia",
    "SC": "Seychelles",
    "SL": "Sierra Leone",
    "SG": "Singapore",
    "SK": "Slovakia",
    "SI": "Slovenia",
    "SB": "Solomon Islands",
    "SO": "Somalia",
    "ZA": "South Africa",
    "SS": "South Sudan",
    "ES": "Spain",
    "LK": "Sri Lanka",
    "SD": "Sudan",
    "SR": "Suriname",
    "SE": "Sweden",
    "CH": "Switzerland",
    "SY": "Syria",
    "TW": "Taiwan",
    "TJ": "Tajikistan",
    "TZ": "Tanzania",
    "TH": "Thailand",
    "TL": "Timor-Leste",
    "TG": "Togo",
    "TO": "Tonga",
    "TT": "Trinidad and Tobago",
    "TN": "Tunisia",
    "TR": "Turkey",
    "TM": "Turkmenistan",
    "TV": "Tuvalu",
    "UG": "Uganda",
    "UA": "Ukraine",
    "AE": "United Arab Emirates",
    "GB": "United Kingdom",
    "US": "United States",
    "UY": "Uruguay",
    "UZ": "Uzbekistan",
    "VU": "Vanuatu",
    "VA": "Vatican City",
    "VE": "Venezuela",
    "VN": "Vietnam",
    "YE": "Yemen",
    "ZM": "Zambia",
    "ZW": "Zimbabwe",
}

_thread_local = threading.local()
_rate_lock = threading.Lock()
_next_slot = 0.0


def wait_for_rate_slot(rps: float) -> None:
    """Global spacing so concurrent workers stay under OpenAlex polite RPS."""
    global _next_slot
    if rps <= 0:
        return
    interval = 1.0 / rps
    with _rate_lock:
        now = time.monotonic()
        slot = max(now, _next_slot)
        _next_slot = slot + interval
        delay = slot - now
    if delay > 0:
        time.sleep(delay)


def pause_rate_limiter(seconds: float) -> None:
    """Push the next global slot forward so all workers back off after a 429."""
    global _next_slot
    if seconds <= 0:
        return
    with _rate_lock:
        _next_slot = max(_next_slot, time.monotonic() + seconds)


def session() -> requests.Session:
    """Per-thread Session — avoids pool lock contention across many workers."""
    s = getattr(_thread_local, "session", None)
    if s is not None:
        return s
    s = requests.Session()
    # 429 handled explicitly in fetch (Retry-After + backoff); do not auto-retry it.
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


def load_oa_cache(path: str) -> Dict[str, Tuple[str, str]]:
    """pmid -> (country, source). Empty country means queried, no author country."""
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
            source = parts[2].strip() if len(parts) > 2 else SOURCE_OPENALEX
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


def first_author_country_from_work(work: dict) -> str:
    """
    AUTHOR-origin only: first authorship's first institution with country_code.
    Ignores primary_location / host_venue / journal fields entirely.
    """
    authorships = work.get("authorships") or []
    ordered = []
    for a in authorships:
        pos = (a.get("author_position") or "").lower()
        if pos == "first":
            ordered.append(a)
    if not ordered:
        ordered = list(authorships[:1])

    for a in ordered:
        for inst in a.get("institutions") or []:
            cc = (inst.get("country_code") or "").strip().upper()
            if cc and cc in ISO2_TO_COUNTRY:
                return ISO2_TO_COUNTRY[cc]
            if cc:
                return cc
    return ""


def fetch_openalex_author_country(pmid: str, mailto: str, rps: float) -> str:
    attempt = 0
    while True:
        wait_for_rate_slot(rps)
        r = session().get(
            OA_URL.format(pmid=pmid),
            params={"mailto": mailto},
            timeout=45,
            verify=certifi.where(),
        )
        if r.status_code == 429:
            attempt += 1
            if attempt > MAX_429_RETRIES:
                r.raise_for_status()
            retry_after = r.headers.get("Retry-After")
            try:
                sleep_s = float(retry_after) if retry_after else min(2.0 ** attempt, 60.0)
            except ValueError:
                sleep_s = min(2.0 ** attempt, 60.0)
            sleep_s = max(sleep_s, 1.0)
            # Back off globally so other workers do not keep slamming the API.
            pause_rate_limiter(sleep_s)
            if attempt == 1 or attempt % 5 == 0:
                print(
                    f"  429 backoff {sleep_s:.1f}s for {pmid} "
                    f"(attempt {attempt}/{MAX_429_RETRIES})",
                    flush=True,
                )
            time.sleep(sleep_s)
            continue
        if r.status_code == 404:
            return ""
        r.raise_for_status()
        return first_author_country_from_work(r.json())


def fetch_one(pmid: str, mailto: str, rps: float) -> Tuple[str, Optional[str]]:
    """Return (pmid, country). country is None on hard failure (do not cache)."""
    try:
        return pmid, fetch_openalex_author_country(pmid, mailto, rps)
    except Exception as e:
        print(f"  fail {pmid}: {e}", flush=True)
        return pmid, None


def run_fetch(
    todo: List[str],
    cache: Dict[str, Tuple[str, str]],
    cache_path: str,
    mailto: str,
    workers: int,
    rps: float,
) -> None:
    if not todo:
        print("Nothing to fetch from OpenAlex.")
        return
    print(
        f"OpenAlex AUTHOR-origin backfill for {len(todo):,} PMIDs "
        f"(workers={workers}, rps={rps:g}, mailto={mailto})",
        flush=True,
    )
    print(f"Checkpoint: {cache_path}  (Ctrl-C safe; --resume)", flush=True)

    start = time.time()
    done = 0
    last_log = 0
    filled = 0
    hard_fail = 0
    pending_writes: Dict[str, Tuple[str, str]] = {}
    lock = threading.Lock()
    max_pending = max(workers * 2, 8)
    it = iter(todo)

    def submit_next(pool: ThreadPoolExecutor, futures: dict) -> bool:
        try:
            pmid = next(it)
        except StopIteration:
            return False
        futures[pool.submit(fetch_one, pmid, mailto, rps)] = pmid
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
                    # Only cache successful responses (incl. empty string → missing).
                    # country is None on hard failure (e.g. exhausted 429s) → not cached.
                    if country is not None:
                        source = SOURCE_OPENALEX if country else SOURCE_MISSING
                        entry = (country, source)
                        cache[pmid] = entry
                        pending_writes[pmid] = entry
                        if country:
                            filled += 1
                    else:
                        hard_fail += 1
                    if len(pending_writes) >= WRITE_EVERY:
                        flush_writes()
                    if done - last_log >= LOG_EVERY or done >= len(todo):
                        last_log = done
                        elapsed = time.time() - start
                        rate = done / elapsed if elapsed else 0
                        print(
                            f"  ...{done:,}/{len(todo):,}  "
                            f"filled={filled:,}  hard_fail={hard_fail:,}  "
                            f"{rate:,.0f} PMID/s  elapsed={elapsed:.0f}s",
                            flush=True,
                        )
                submit_next(pool, futures)
    with lock:
        flush_writes()
    print(
        f"Fetch done: filled={filled:,}  hard_fail={hard_fail:,} "
        f"(hard_fail PMIDs not cached — re-run with --resume)",
        flush=True,
    )


def apply_to_csv(
    csv_path: str,
    oa_cache: Dict[str, Tuple[str, str]],
    author_cache_path: str,
) -> None:
    """Update pmid_country.csv: only overwrite empty countries from OA cache."""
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
            if not country and pmid in oa_cache:
                oa_c, _ = oa_cache[pmid]
                if oa_c:
                    row["country"] = oa_c
                    row["source"] = SOURCE_OPENALEX
                    n_fill += 1
                    author_append[pmid] = (oa_c, SOURCE_OPENALEX)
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
        f"  newly filled from OpenAlex: {n_fill:,}\n"
        f"  still empty: {n_still:,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="OpenAlex AUTHOR-origin country backfill (empty rows only)"
    )
    ap.add_argument("--input", default=PMID_COUNTRY_CSV)
    ap.add_argument("--cache", default=OA_CACHE)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--write-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument(
        "--rps",
        type=float,
        default=DEFAULT_RPS,
        help=f"Max OpenAlex requests/sec across all workers (default {DEFAULT_RPS})",
    )
    ap.add_argument(
        "--mailto",
        default=os.environ.get("OPENALEX_MAILTO", DEFAULT_MAILTO),
    )
    args = ap.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.rps <= 0:
        raise SystemExit("--rps must be > 0")

    if not os.path.isfile(args.input):
        raise SystemExit(f"Missing {args.input}")

    empty = load_empty_pmids(args.input, args.limit)
    print(f"Empty author-country PMIDs: {len(empty):,}", flush=True)
    print(
        "Mode: OpenAlex first-author institution country_code "
        "(AUTHOR origin — NOT journal)",
        flush=True,
    )

    cache = load_oa_cache(args.cache)
    print(f"OpenAlex cache loaded: {len(cache):,}  ({args.cache})", flush=True)

    if not args.write_only:
        todo = [p for p in empty if p not in cache]
        print(f"Still need OpenAlex fetch: {len(todo):,}", flush=True)
        run_fetch(todo, cache, args.cache, args.mailto, args.workers, args.rps)
        cache = load_oa_cache(args.cache)

    apply_to_csv(args.input, cache, AUTHOR_CACHE)


if __name__ == "__main__":
    main()
