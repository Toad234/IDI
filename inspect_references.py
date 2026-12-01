#!/usr/bin/env python
"""
Analyze reference/citation structure in results_complex.xml.
Streams the first 50,000 PubmedArticle elements and reports on
ReferenceList presence, Reference sub-structure, and prints examples.
"""

import xml.etree.ElementTree as ET
from collections import Counter
import time

XML_PATH = "Raw_data/results_complex.xml"
SAMPLE_SIZE = 50_000
NUM_EXAMPLES = 10

# Collect examples evenly from articles that have references
EXAMPLE_INTERVAL = None  # computed dynamically after first pass estimate


def main():
    print(f"Scanning {XML_PATH} (first {SAMPLE_SIZE:,} articles)...\n")

    n_articles = 0
    n_with_reflist = 0
    total_references = 0

    # Per-reference structure tracking
    refs_with_citation = 0
    refs_with_articleidlist = 0
    refs_with_both = 0
    refs_with_neither = 0
    idtype_counter = Counter()
    ids_per_ref = Counter()  # how many ArticleId elements per Reference

    # Track how many references per article (for articles that have them)
    refs_per_article = []

    examples = []  # (article_index, pmid, raw_xml_string)

    start = time.time()

    context = ET.iterparse(XML_PATH, events=("end",))
    for event, elem in context:
        if elem.tag != "PubmedArticle":
            continue

        n_articles += 1
        if n_articles > SAMPLE_SIZE:
            break

        # Find PubmedData/ReferenceList
        pubmed_data = elem.find("PubmedData")
        ref_list = pubmed_data.find("ReferenceList") if pubmed_data is not None else None

        if ref_list is not None:
            n_with_reflist += 1
            refs = ref_list.findall("Reference")
            n_refs = len(refs)
            total_references += n_refs
            refs_per_article.append(n_refs)

            for ref in refs:
                has_citation = ref.find("Citation") is not None
                aid_list = ref.find("ArticleIdList")
                has_aids = aid_list is not None and len(aid_list.findall("ArticleId")) > 0

                if has_citation:
                    refs_with_citation += 1
                if has_aids:
                    refs_with_articleidlist += 1
                if has_citation and has_aids:
                    refs_with_both += 1
                if not has_citation and not has_aids:
                    refs_with_neither += 1

                if has_aids:
                    aids = aid_list.findall("ArticleId")
                    ids_per_ref[len(aids)] += 1
                    for aid in aids:
                        idtype = aid.get("IdType", "MISSING")
                        idtype_counter[idtype] += 1

            # Collect example Reference elements spread across the file
            # Grab examples at ref-article indices: 1, then every ~660th
            example_step = max(1, 6641 // NUM_EXAMPLES)  # ~13% of 50k
            if n_with_reflist == 1 or n_with_reflist % example_step == 0:
                if len(examples) < NUM_EXAMPLES and refs:
                    pmid_elem = elem.find(".//MedlineCitation/PMID")
                    pmid = pmid_elem.text if pmid_elem is not None else "?"
                    # Grab the first ref with the most structure
                    best_ref = max(refs[:5], key=lambda r: len(ET.tostring(r, encoding="unicode")))
                    raw = ET.tostring(best_ref, encoding="unicode")
                    examples.append((n_articles, pmid, n_refs, raw))

        elem.clear()

        if n_articles % 10_000 == 0:
            elapsed = time.time() - start
            print(f"  ...scanned {n_articles:,} articles ({elapsed:.1f}s)")

    elapsed = time.time() - start

    # ---- Report ----
    print(f"\n{'='*70}")
    print("REFERENCE STRUCTURE ANALYSIS")
    print(f"{'='*70}")
    print(f"Articles scanned:           {n_articles:>10,}")
    print(f"Articles WITH ReferenceList: {n_with_reflist:>10,}  "
          f"({100*n_with_reflist/n_articles:.2f}%)")
    print(f"Articles WITHOUT:            {n_articles - n_with_reflist:>10,}  "
          f"({100*(n_articles - n_with_reflist)/n_articles:.2f}%)")
    print(f"Total Reference elements:    {total_references:>10,}")
    print(f"Time elapsed:                {elapsed:>10.1f}s")

    if refs_per_article:
        avg = sum(refs_per_article) / len(refs_per_article)
        refs_per_article_sorted = sorted(refs_per_article)
        median = refs_per_article_sorted[len(refs_per_article_sorted) // 2]
        print(f"\nAmong articles WITH references:")
        print(f"  Mean refs/article:   {avg:.1f}")
        print(f"  Median refs/article: {median}")
        print(f"  Min refs/article:    {min(refs_per_article)}")
        print(f"  Max refs/article:    {max(refs_per_article)}")

    print(f"\n{'='*70}")
    print("PER-REFERENCE STRUCTURE")
    print(f"{'='*70}")
    print(f"Total references examined:    {total_references:>10,}")
    print(f"  with <Citation> text:       {refs_with_citation:>10,}  "
          f"({100*refs_with_citation/max(total_references,1):.2f}%)")
    print(f"  with <ArticleIdList>:       {refs_with_articleidlist:>10,}  "
          f"({100*refs_with_articleidlist/max(total_references,1):.2f}%)")
    print(f"  with BOTH:                  {refs_with_both:>10,}  "
          f"({100*refs_with_both/max(total_references,1):.2f}%)")
    print(f"  with NEITHER:               {refs_with_neither:>10,}  "
          f"({100*refs_with_neither/max(total_references,1):.2f}%)")

    print(f"\nArticleId @IdType distribution:")
    for idtype, count in idtype_counter.most_common():
        print(f"  {idtype:<12} {count:>10,}")

    print(f"\nArticleIds per Reference (when ArticleIdList present):")
    for n_ids, count in sorted(ids_per_ref.items()):
        print(f"  {n_ids} id(s): {count:>10,} references")

    print(f"\n{'='*70}")
    print(f"EXAMPLE REFERENCE ELEMENTS ({len(examples)} samples)")
    print(f"{'='*70}")
    for idx, (art_num, pmid, n_refs, raw) in enumerate(examples, 1):
        print(f"\n--- Example {idx} (article #{art_num:,}, PMID {pmid}, {n_refs} refs) ---")
        print(raw)

    print(f"\n{'='*70}")
    print("DONE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
