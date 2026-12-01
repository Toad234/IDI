#!/usr/bin/env python3
"""
Rebuild pmid_terms_wide from results_complex.xml.

Each row: pmid, year, term_1, term_2, ...
  - MeSH heading descriptors (MeshHeading/DescriptorName)
  - Author keywords (KeywordList/Keyword), when present

Matches the wide layout used by content_novelty_evans_shi_tf_fastpg.py.
Qualifiers and supplementary MeSH are not included (same as legacy wide files).
"""

import csv
import os
import re
import time
import xml.etree.ElementTree as ET

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
XML_PATH = os.path.join(PROJECT_ROOT, "Raw_data", "results_complex.xml")
OUT_CSV = os.path.join(SCRIPT_DIR, "pmid_terms_wide_from_xml.csv")
OUT_REPORT = os.path.join(SCRIPT_DIR, "pmid_terms_wide_from_xml_report.txt")

_AMP_RE = re.compile(rb"&(?!amp;|lt;|gt;|quot;|apos;|#)")
_BAD_CHARS = bytes(list(range(0x00, 0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20)))
_CLEAN_TABLE = bytes.maketrans(_BAD_CHARS, b" " * len(_BAD_CHARS))


def _clean_xml(raw_bytes):
    raw_bytes = raw_bytes.translate(_CLEAN_TABLE)
    raw_bytes = _AMP_RE.sub(b"&amp;", raw_bytes)
    return raw_bytes.decode("utf-8", errors="replace")


def get_text(elem):
    if elem is None:
        return ""
    return "".join(elem.itertext()).strip()


def extract_year(mc, article):
    if article is not None:
        y = article.find("Journal/JournalIssue/PubDate/Year")
        if y is not None and y.text:
            return y.text.strip()
        md = article.find("Journal/JournalIssue/PubDate/MedlineDate")
        if md is not None and md.text:
            m = re.search(r"(\d{4})", md.text)
            if m:
                return m.group(1)
        ad = article.find("ArticleDate/Year")
        if ad is not None and ad.text:
            return ad.text.strip()
    if mc is not None:
        dc = mc.find("DateCompleted/Year")
        if dc is not None and dc.text:
            return dc.text.strip()
    return ""


def collect_terms(mc):
    """MeSH descriptors first, then author keywords; dedupe case-insensitively."""
    seen = set()
    terms = []

    def add(t):
        if not t:
            return
        key = t.lower()
        if key in seen:
            return
        seen.add(key)
        terms.append(t)

    if mc is not None:
        for mh in mc.findall("MeshHeadingList/MeshHeading"):
            desc = mh.find("DescriptorName")
            if desc is not None:
                add(get_text(desc))
        for kw in mc.findall("KeywordList/Keyword"):
            add(get_text(kw))

    return terms


def main():
    print(f"Parsing {XML_PATH}")
    print(f"Output → {OUT_CSV}\n")

    rows = []
    max_terms = 0
    n_articles = 0
    n_parse_errors = 0
    n_zero_terms = 0
    n_one_term = 0
    n_mesh_only = 0
    n_with_keywords = 0

    start = time.time()

    with open(XML_PATH, "rb") as f:
        buf = []
        in_article = False

        for line in f:
            if b"<PubmedArticle>" in line and not in_article:
                in_article = True
                buf = [line]
            elif in_article:
                buf.append(line)
                if b"</PubmedArticle>" in line:
                    raw = b"".join(buf)
                    in_article = False
                    buf = []

                    try:
                        elem = ET.fromstring(_clean_xml(raw))
                    except ET.ParseError:
                        n_parse_errors += 1
                        continue

                    mc = elem.find("MedlineCitation")
                    article = mc.find("Article") if mc is not None else None
                    pmid = get_text(mc.find("PMID")) if mc is not None else ""
                    year = extract_year(mc, article)
                    terms = collect_terms(mc)

                    n_articles += 1
                    n = len(terms)
                    max_terms = max(max_terms, n)
                    if n == 0:
                        n_zero_terms += 1
                    elif n == 1:
                        n_one_term += 1
                    if mc is not None and mc.find("KeywordList") is not None:
                        n_with_keywords += 1
                    if terms and mc is not None and mc.find("MeshHeadingList") is not None:
                        if mc.find("KeywordList") is None:
                            n_mesh_only += 1

                    rows.append((pmid, year, terms))

                    if n_articles % 50_000 == 0:
                        elapsed = time.time() - start
                        print(f"  ...{n_articles:,} articles ({elapsed:.1f}s)")

    elapsed = time.time() - start
    n_ge2 = sum(1 for _, _, t in rows if len(t) >= 2)

    header = ["pmid", "year"] + [f"term_{i}" for i in range(1, max_terms + 1)]
    print(f"\nWriting {OUT_CSV} ...")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pmid, year, terms in rows:
            row = [pmid, year] + terms + [""] * (max_terms - len(terms))
            w.writerow(row)

    report = f"""pmid_terms_wide XML build report
==============================
Articles parsed:        {n_articles:,}
Parse errors skipped:   {n_parse_errors:,}
Max terms per paper:    {max_terms}
Columns (term_*):       {max_terms}

Papers with 0 terms:    {n_zero_terms:,}
Papers with 1 term:     {n_one_term:,}
Papers with >=2 terms:  {n_ge2:,}  (eligible for content novelty hyperedges)
Papers with KeywordList:{n_with_keywords:,}
Elapsed:                {elapsed:.1f}s
"""
    with open(OUT_REPORT, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
