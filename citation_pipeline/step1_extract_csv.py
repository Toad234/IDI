#!/usr/bin/env python3
"""
Step 1: Extract paper metadata and cited references from the PubMed XML.

Outputs (in citation_pipeline/output/):
  papers_metadata.csv         – optional enrich from XML: pmid, publication_year, country, ...
  papers_with_citations.csv   – (legacy) XML-only wide refs; not used for the graph

Each citation column contains the raw reference text. If a cited PMID is available
in the XML, it is prepended as [PMID:12345678].

Uses per-article parsing so malformed articles are skipped rather than crashing.
"""

import csv
import os
import re
import time
import xml.etree.ElementTree as ET

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
XML_PATH = os.path.join(PROJECT_ROOT, "Raw_data", "results_complex.xml")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

_AMP_RE = re.compile(rb"&(?!amp;|lt;|gt;|quot;|apos;|#)")
_BAD_CHARS = bytes(list(range(0x00, 0x09)) + [0x0B, 0x0C] + list(range(0x0E, 0x20)))
_CLEAN_TABLE = bytes.maketrans(_BAD_CHARS, b" " * len(_BAD_CHARS))


def _clean_xml(raw_bytes):
    """Fix bare &, strip control chars, decode."""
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


def collect_references(ref_list):
    """Recursively collect references from ReferenceList (handles nesting)."""
    refs = []
    if ref_list is None:
        return refs
    for ref in ref_list.findall("Reference"):
        citation_text = get_text(ref.find("Citation"))
        cited_pmid = ""
        aid_list = ref.find("ArticleIdList")
        if aid_list is not None:
            for aid in aid_list.findall("ArticleId"):
                if aid.get("IdType") == "pubmed" and aid.text:
                    cited_pmid = aid.text.strip()
                    break
        if citation_text or cited_pmid:
            if cited_pmid:
                refs.append(f"[PMID:{cited_pmid}] {citation_text}".strip())
            else:
                refs.append(citation_text)
    for nested in ref_list.findall("ReferenceList"):
        refs.extend(collect_references(nested))
    return refs


def process_article(elem):
    """Extract metadata and references from a PubmedArticle element."""
    mc = elem.find("MedlineCitation")
    article = mc.find("Article") if mc is not None else None

    pmid = get_text(mc.find("PMID")) if mc is not None else ""
    year = extract_year(mc, article)
    country = get_text(mc.find("MedlineJournalInfo/Country")) if mc is not None else ""
    title = get_text(article.find("ArticleTitle")) if article is not None else ""
    journal = get_text(article.find("Journal/Title")) if article is not None else ""
    if not journal and article is not None:
        journal = get_text(article.find("Journal/ISOAbbreviation"))

    pubmed_data = elem.find("PubmedData")
    ref_list = pubmed_data.find("ReferenceList") if pubmed_data is not None else None
    refs = collect_references(ref_list)

    return pmid, year, country, title, journal, refs


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    papers_path = os.path.join(OUTPUT_DIR, "papers_metadata.csv")
    citations_path = os.path.join(OUTPUT_DIR, "papers_with_citations.csv")

    print(f"Parsing {XML_PATH}")
    print(f"Output → {OUTPUT_DIR}\n")

    papers = []
    citation_rows = []
    max_refs = 0
    n_articles = 0
    n_parse_errors = 0
    total_refs_extracted = 0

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
                        xml_str = _clean_xml(raw)
                        elem = ET.fromstring(xml_str)
                    except ET.ParseError:
                        n_parse_errors += 1
                        continue

                    pmid, year, country, title, journal, refs = process_article(elem)
                    n_articles += 1
                    papers.append((pmid, year, country, title, journal))

                    if refs:
                        total_refs_extracted += len(refs)
                        max_refs = max(max_refs, len(refs))
                        citation_rows.append((pmid, year, country, title, journal, refs))

                    if n_articles % 50_000 == 0:
                        elapsed = time.time() - start
                        print(f"  ...{n_articles:,} articles  "
                              f"(errors: {n_parse_errors:,})  ({elapsed:.1f}s)")

    elapsed = time.time() - start
    n_with_refs = len(citation_rows)
    print(f"\nExtraction done: {n_articles:,} articles in {elapsed:.1f}s")
    print(f"  With reference lists: {n_with_refs:,} ({100 * n_with_refs / n_articles:.1f}%)")
    print(f"  Total references:     {total_refs_extracted:,}")
    print(f"  Max refs/article:     {max_refs}")
    print(f"  Parse errors skipped: {n_parse_errors:,}")

    # ── Write papers_metadata.csv (optional enrich for Step 2) ──
    print(f"\nWriting {papers_path} ...")
    with open(papers_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pmid", "publication_year", "country", "article_title", "journal"])
        w.writerows(papers)
    print(f"  {len(papers):,} rows")

    # ── Write papers_with_citations.csv (wide format) ──
    print(f"Writing {citations_path} ...")
    header = ["pmid", "publication_year", "country", "article_title", "journal"]
    header += [f"citation_{i}" for i in range(1, max_refs + 1)]
    with open(citations_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pmid, year, country, title, journal, refs in citation_rows:
            row = [pmid, year, country, title, journal] + refs
            row += [""] * (len(header) - len(row))
            w.writerow(row)
    print(f"  {n_with_refs:,} rows, {max_refs} citation columns")

    print("\nStep 1 complete.")


if __name__ == "__main__":
    main()
