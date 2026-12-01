#!/usr/bin/env python3
"""
Map PMIDs → author country of origin via PubMed E-utilities (efetch XML).

Uses the FIRST author's first AffiliationInfo string, then extracts a country
name / alias from that text. This is NOT MedlineJournalInfo/Country (journal
publisher country).

Input:  standardized_pmids.csv
Cache:  tsv/pubmed_pmid_author_country_cache.tsv   (resume-safe)
Output: pmid_country.csv                           (pmid, country, source)

Usage:
  python fetch_pmid_country_pubmed.py --resume
  python fetch_pmid_country_pubmed.py --write-only
  python fetch_pmid_country_pubmed.py --limit 200

Env: NCBI_API_KEY (recommended)
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

try:
    import certifi
    import requests
except ImportError:
    raise SystemExit("pip install requests certifi")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PMIDS = os.path.join(SCRIPT_DIR, "standardized_pmids.csv")
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "pmid_country.csv")
TSV_DIR = os.path.join(SCRIPT_DIR, "tsv")
CACHE_TSV = os.path.join(TSV_DIR, "pubmed_pmid_author_country_cache.tsv")

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
BATCH_SIZE = 100
LOG_EVERY = 5_000
DEFAULT_WORKERS = 8
MAX_WORKERS = 24
RPS_WITH_KEY = 9.0
RPS_WITHOUT_KEY = 2.5

SOURCE_PUBMED = "pubmed"
SOURCE_MISSING = "missing"

_AMP_RE = re.compile(rb"&(?!amp;|lt;|gt;|quot;|apos;|#)")
_BAD_CHARS = bytes(list(range(0x00, 0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20)))
_CLEAN_TABLE = bytes.maketrans(_BAD_CHARS, b" " * len(_BAD_CHARS))
_EMAIL_RE = re.compile(r"\S+@\S+")
_ELECTRONIC_RE = re.compile(r"Electronic address:.*", re.I)

# Canonical display name ← lowercase alias / official name
COUNTRY_ALIASES: Dict[str, str] = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "united states": "United States",
    "united states of america": "United States",
    "america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "united kingdom": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "scotland": "United Kingdom",
    "wales": "United Kingdom",
    "northern ireland": "United Kingdom",
    "republic of korea": "South Korea",
    "korea, republic of": "South Korea",
    "south korea": "South Korea",
    "korea": "South Korea",
    "north korea": "North Korea",
    "democratic people's republic of korea": "North Korea",
    "prc": "China",
    "people's republic of china": "China",
    "peoples republic of china": "China",
    "china": "China",
    "hong kong": "Hong Kong",
    "hong kong sar": "Hong Kong",
    "hong kong sar china": "Hong Kong",
    "macau": "Macao",
    "macao": "Macao",
    "taiwan": "Taiwan",
    "taiwan, province of china": "Taiwan",
    "roc": "Taiwan",
    "russia": "Russia",
    "russian federation": "Russia",
    "iran": "Iran",
    "islamic republic of iran": "Iran",
    "syria": "Syria",
    "syrian arab republic": "Syria",
    "vietnam": "Vietnam",
    "viet nam": "Vietnam",
    "laos": "Laos",
    "lao people's democratic republic": "Laos",
    "brunei": "Brunei",
    "brunei darussalam": "Brunei",
    "czech republic": "Czechia",
    "czechia": "Czechia",
    "holland": "Netherlands",
    "the netherlands": "Netherlands",
    "netherlands": "Netherlands",
    "ivory coast": "Côte d'Ivoire",
    "cote d'ivoire": "Côte d'Ivoire",
    "côte d'ivoire": "Côte d'Ivoire",
    "swaziland": "Eswatini",
    "eswatini": "Eswatini",
    "cape verde": "Cabo Verde",
    "cabo verde": "Cabo Verde",
    "east timor": "Timor-Leste",
    "timor-leste": "Timor-Leste",
    "burma": "Myanmar",
    "myanmar": "Myanmar",
    "palestine": "Palestine",
    "state of palestine": "Palestine",
    "occupied palestinian territory": "Palestine",
    "uae": "United Arab Emirates",
    "u.a.e.": "United Arab Emirates",
    "united arab emirates": "United Arab Emirates",
    "republic of ireland": "Ireland",
    "éire": "Ireland",
    "brasil": "Brazil",
    "méxico": "Mexico",
    "deutschland": "Germany",
    "españa": "Spain",
    "italia": "Italy",
    "türkiye": "Turkey",
    "turkiye": "Turkey",
    "turkey": "Turkey",
}

# Longest-first official / common country names for end-of-string match
COUNTRY_NAMES: List[str] = sorted(
    {
        "Afghanistan",
        "Albania",
        "Algeria",
        "Andorra",
        "Angola",
        "Antigua and Barbuda",
        "Argentina",
        "Armenia",
        "Australia",
        "Austria",
        "Azerbaijan",
        "Bahamas",
        "Bahrain",
        "Bangladesh",
        "Barbados",
        "Belarus",
        "Belgium",
        "Belize",
        "Benin",
        "Bhutan",
        "Bolivia",
        "Bosnia and Herzegovina",
        "Botswana",
        "Brazil",
        "Brunei",
        "Bulgaria",
        "Burkina Faso",
        "Burundi",
        "Cabo Verde",
        "Cambodia",
        "Cameroon",
        "Canada",
        "Central African Republic",
        "Chad",
        "Chile",
        "China",
        "Colombia",
        "Comoros",
        "Congo",
        "Costa Rica",
        "Croatia",
        "Cuba",
        "Cyprus",
        "Czechia",
        "Denmark",
        "Djibouti",
        "Dominica",
        "Dominican Republic",
        "Ecuador",
        "Egypt",
        "El Salvador",
        "Equatorial Guinea",
        "Eritrea",
        "Estonia",
        "Eswatini",
        "Ethiopia",
        "Fiji",
        "Finland",
        "France",
        "Gabon",
        "Gambia",
        "Georgia",
        "Germany",
        "Ghana",
        "Greece",
        "Grenada",
        "Guatemala",
        "Guinea",
        "Guinea-Bissau",
        "Guyana",
        "Haiti",
        "Honduras",
        "Hong Kong",
        "Hungary",
        "Iceland",
        "India",
        "Indonesia",
        "Iran",
        "Iraq",
        "Ireland",
        "Israel",
        "Italy",
        "Jamaica",
        "Japan",
        "Jordan",
        "Kazakhstan",
        "Kenya",
        "Kiribati",
        "Kuwait",
        "Kyrgyzstan",
        "Laos",
        "Latvia",
        "Lebanon",
        "Lesotho",
        "Liberia",
        "Libya",
        "Liechtenstein",
        "Lithuania",
        "Luxembourg",
        "Macao",
        "Madagascar",
        "Malawi",
        "Malaysia",
        "Maldives",
        "Mali",
        "Malta",
        "Marshall Islands",
        "Mauritania",
        "Mauritius",
        "Mexico",
        "Micronesia",
        "Moldova",
        "Monaco",
        "Mongolia",
        "Montenegro",
        "Morocco",
        "Mozambique",
        "Myanmar",
        "Namibia",
        "Nauru",
        "Nepal",
        "Netherlands",
        "New Zealand",
        "Nicaragua",
        "Niger",
        "Nigeria",
        "North Korea",
        "North Macedonia",
        "Norway",
        "Oman",
        "Pakistan",
        "Palau",
        "Palestine",
        "Panama",
        "Papua New Guinea",
        "Paraguay",
        "Peru",
        "Philippines",
        "Poland",
        "Portugal",
        "Qatar",
        "Romania",
        "Russia",
        "Rwanda",
        "Saint Kitts and Nevis",
        "Saint Lucia",
        "Saint Vincent and the Grenadines",
        "Samoa",
        "San Marino",
        "Sao Tome and Principe",
        "Saudi Arabia",
        "Senegal",
        "Serbia",
        "Seychelles",
        "Sierra Leone",
        "Singapore",
        "Slovakia",
        "Slovenia",
        "Solomon Islands",
        "Somalia",
        "South Africa",
        "South Korea",
        "South Sudan",
        "Spain",
        "Sri Lanka",
        "Sudan",
        "Suriname",
        "Sweden",
        "Switzerland",
        "Syria",
        "Taiwan",
        "Tajikistan",
        "Tanzania",
        "Thailand",
        "Timor-Leste",
        "Togo",
        "Tonga",
        "Trinidad and Tobago",
        "Tunisia",
        "Turkey",
        "Turkmenistan",
        "Tuvalu",
        "Uganda",
        "Ukraine",
        "United Arab Emirates",
        "United Kingdom",
        "United States",
        "Uruguay",
        "Uzbekistan",
        "Vanuatu",
        "Vatican City",
        "Venezuela",
        "Vietnam",
        "Yemen",
        "Zambia",
        "Zimbabwe",
        "Côte d'Ivoire",
        "Democratic Republic of the Congo",
        "Republic of the Congo",
    },
    key=len,
    reverse=True,
)

# Precompile end-match patterns (longest first)
_ALIAS_PATTERNS: List[Tuple[re.Pattern[str], str]] = []
for alias, canon in sorted(COUNTRY_ALIASES.items(), key=lambda x: -len(x[0])):
    _ALIAS_PATTERNS.append(
        (re.compile(rf"(?:^|[,;\s]){re.escape(alias)}\.?$", re.I), canon)
    )
_NAME_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?:^|[,;\s]){re.escape(n)}\.?$", re.I), n) for n in COUNTRY_NAMES
]


def country_from_affiliation(aff: str) -> str:
    """Extract country of origin from an affiliation string."""
    if not aff or not aff.strip():
        return ""
    # First listed institution if multi-affiliation
    part = aff.split(";")[0]
    part = _ELECTRONIC_RE.sub("", part)
    part = _EMAIL_RE.sub("", part)
    text = part.strip(" .,;\t\n\r")
    if not text:
        return ""
    low = text.lower().rstrip(".")

    for pat, canon in _ALIAS_PATTERNS:
        if pat.search(low):
            return canon
    for pat, canon in _NAME_PATTERNS:
        if pat.search(low):
            return canon

    # Last comma token as last resort (if known)
    tok = text.split(",")[-1].strip(" .")
    key = tok.lower().rstrip(".")
    if key in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[key]
    for n in COUNTRY_NAMES:
        if key == n.lower():
            return n
    return ""


def first_author_affiliation(article: ET.Element) -> str:
    """First Author's first AffiliationInfo text; else any affiliation on the article."""
    mc = article.find("MedlineCitation")
    if mc is None:
        return ""
    authors = mc.findall("Article/AuthorList/Author")
    for author in authors:
        for aff in author.findall("AffiliationInfo/Affiliation"):
            if aff.text and aff.text.strip():
                return aff.text.strip()
    # Fallback: any affiliation node under this article
    for aff in article.findall(".//AffiliationInfo/Affiliation"):
        if aff.text and aff.text.strip():
            return aff.text.strip()
    return ""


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


def load_pmids(path: str, limit: Optional[int]) -> List[str]:
    pmids: List[str] = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "pmid" not in (reader.fieldnames or []):
            raise SystemExit(f"{path}: missing pmid column")
        for row in reader:
            p = (row.get("pmid") or "").strip()
            if p:
                pmids.append(p)
            if limit is not None and len(pmids) >= limit:
                break
    return pmids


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
            source = parts[2].strip() if len(parts) > 2 else SOURCE_PUBMED
            if pmid:
                cache[pmid] = (country, source)
    return cache


def append_cache_entries(entries: Dict[str, Tuple[str, str]], path: str) -> None:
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


def parse_efetch_xml(content: bytes) -> Dict[str, str]:
    """pmid -> author-origin country (may be empty)."""
    out: Dict[str, str] = {}
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        cleaned = content.translate(_CLEAN_TABLE)
        cleaned = _AMP_RE.sub(b"&amp;", cleaned)
        root = ET.fromstring(cleaned)

    for art in root.findall(".//PubmedArticle"):
        mc = art.find("MedlineCitation")
        if mc is None:
            continue
        pmid_el = mc.find("PMID")
        if pmid_el is None or not (pmid_el.text or "").strip():
            continue
        pmid = pmid_el.text.strip()
        aff = first_author_affiliation(art)
        out[pmid] = country_from_affiliation(aff)
    return out


def efetch_countries(pmids: List[str], api_key: Optional[str]) -> Dict[str, str]:
    params: Dict[str, str] = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
    }
    if api_key:
        params["api_key"] = api_key
    r = requests.get(
        EFETCH_URL,
        params=params,
        timeout=180,
        verify=certifi.where(),
    )
    r.raise_for_status()
    found = parse_efetch_xml(r.content)
    return {p: found.get(p, "") for p in pmids}


def efetch_countries_retry(
    pmids: List[str], api_key: Optional[str], limiter: RateLimiter
) -> Dict[str, str]:
    last_err: Optional[Exception] = None
    for attempt in range(6):
        try:
            limiter.wait()
            return efetch_countries(pmids, api_key)
        except Exception as e:
            last_err = e
            time.sleep(min(2**attempt, 30))
    print(
        f"  batch failed after retries ({len(pmids)} PMIDs): {last_err}",
        flush=True,
    )
    return {}


def fetch_missing(
    todo: List[str],
    cache: Dict[str, Tuple[str, str]],
    cache_path: str,
    api_key: Optional[str],
    workers: int,
) -> None:
    if not todo:
        print("Nothing left to fetch from PubMed.")
        return
    rps = RPS_WITH_KEY if api_key else RPS_WITHOUT_KEY
    limiter = RateLimiter(rps)
    batches = [todo[i : i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(
        f"Fetching AUTHOR-origin countries for {len(todo):,} PMIDs "
        f"({len(batches):,} efetch batches of {BATCH_SIZE})...",
        flush=True,
    )
    print(
        f"Workers: {workers}  NCBI rate ~{rps:.1f} req/s  "
        f"(API key: {'yes' if api_key else 'no — set NCBI_API_KEY'})",
        flush=True,
    )
    print(
        f"Checkpoint: {cache_path}  (safe to Ctrl-C; re-run with --resume)",
        flush=True,
    )

    start = time.time()
    done = 0
    last_log = 0
    lock = threading.Lock()
    failed_batches = 0

    def run_batch(batch: List[str]) -> Dict[str, str]:
        return efetch_countries_retry(batch, api_key, limiter)

    max_pending = max(workers * 4, 16)
    batch_iter = iter(batches)

    def submit_next(pool: ThreadPoolExecutor, futures: dict) -> bool:
        try:
            b = next(batch_iter)
        except StopIteration:
            return False
        futures[pool.submit(run_batch, b)] = len(b)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures: dict = {}
        for _ in range(max_pending):
            if not submit_next(pool, futures):
                break
        while futures:
            done_futs = [fut for fut in list(futures.keys()) if fut.done()]
            if not done_futs:
                time.sleep(0.05)
                continue
            for fut in done_futs:
                n = futures.pop(fut)
                try:
                    found = fut.result()
                except Exception as e:
                    print(f"  worker exception: {e}", flush=True)
                    found = {}
                with lock:
                    if found:
                        entries = {p: (c, SOURCE_PUBMED) for p, c in found.items()}
                        cache.update(entries)
                        append_cache_entries(entries, cache_path)
                    else:
                        failed_batches += 1
                    done += n
                    if done - last_log >= LOG_EVERY or done >= len(todo):
                        last_log = done
                        elapsed = time.time() - start
                        rate = done / elapsed if elapsed > 0 else 0.0
                        n_filled = sum(1 for _, (c, _) in cache.items() if c)
                        print(
                            f"  ...{done:,}/{len(todo):,} PMIDs  "
                            f"cache={len(cache):,}  filled={n_filled:,}  "
                            f"{rate:,.0f} PMID/s  elapsed={elapsed:.0f}s  "
                            f"failed_batches={failed_batches}",
                            flush=True,
                        )
                submit_next(pool, futures)


def write_output(
    pmids: List[str], cache: Dict[str, Tuple[str, str]], path: str
) -> None:
    n_with = 0
    n_empty = 0
    n_miss = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "country", "source"])
        for pmid in pmids:
            if pmid in cache:
                country, source = cache[pmid]
                if not country:
                    source = SOURCE_MISSING
                    n_empty += 1
                else:
                    n_with += 1
                w.writerow([pmid, country, source])
            else:
                n_miss += 1
                w.writerow([pmid, "", SOURCE_MISSING])
    print(
        f"Wrote {path}\n"
        f"  with author-origin country: {n_with:,}\n"
        f"  empty (no parseable affiliation): {n_empty:,}\n"
        f"  not yet fetched: {n_miss:,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="PMID → author country of origin via PubMed efetch"
    )
    ap.add_argument("--input", default=INPUT_PMIDS)
    ap.add_argument("--output", default=OUTPUT_CSV)
    ap.add_argument("--cache", default=CACHE_TSV)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--write-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    args = ap.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    workers = min(args.workers, MAX_WORKERS)

    if not os.path.isfile(args.input):
        raise SystemExit(f"Missing input: {args.input}")

    api_key = os.environ.get("NCBI_API_KEY")
    pmids = load_pmids(args.input, args.limit)
    print(f"Input PMIDs: {len(pmids):,}  from {args.input}", flush=True)
    print(
        "Mode: AUTHOR affiliation country of origin "
        "(first author), NOT journal MedlineJournalInfo/Country",
        flush=True,
    )

    cache = load_cache(args.cache)
    if args.resume or os.path.isfile(args.cache):
        print(f"Cache loaded: {len(cache):,}  ({args.cache})", flush=True)
    else:
        print(f"Starting fresh cache at {args.cache}", flush=True)

    if not args.write_only:
        todo = [p for p in pmids if p not in cache]
        print(f"Still need PubMed fetch: {len(todo):,}", flush=True)
        fetch_missing(todo, cache, args.cache, api_key, workers)

    write_output(pmids, cache, args.output)


if __name__ == "__main__":
    main()
