#!/usr/bin/env python
"""
Inspect results_complex.xml to discover all field paths and their frequencies.
Uses iterparse streaming to handle the 7.8GB file without loading it into memory.
Samples the first N articles, then prints a full field inventory.
"""

import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter
import time

XML_PATH = "Raw_data/results_complex.xml"
SAMPLE_SIZE = 5000


def get_paths(elem, prefix=""):
    """Recursively collect all tag paths, attributes, and sample values."""
    paths = []
    tag_path = f"{prefix}/{elem.tag}" if prefix else elem.tag

    # Record attributes
    for attr_name, attr_val in elem.attrib.items():
        paths.append(("attr", f"{tag_path}@{attr_name}", attr_val))

    # Record text content
    text = (elem.text or "").strip()
    if text:
        snippet = text[:120] + ("..." if len(text) > 120 else "")
        paths.append(("text", tag_path, snippet))

    # Recurse into children
    for child in elem:
        paths.extend(get_paths(child, tag_path))

    return paths


def main():
    print(f"Scanning {XML_PATH} (first {SAMPLE_SIZE:,} articles)...")
    print()

    field_counts = Counter()       # path -> count of articles containing it
    attr_counts = Counter()        # path@attr -> count
    attr_values = defaultdict(set) # path@attr -> sample values (capped)
    text_samples = defaultdict(list)  # path -> sample text snippets
    child_counts = defaultdict(Counter)  # parent_path -> child_tag -> count per article

    n_articles = 0
    start = time.time()

    try:
        context = ET.iterparse(XML_PATH, events=("end",))
        for event, elem in context:
            if elem.tag != "PubmedArticle":
                continue

            n_articles += 1
            if n_articles > SAMPLE_SIZE:
                break

            seen_in_article = set()
            paths = get_paths(elem)

            for kind, path, value in paths:
                if kind == "attr":
                    attr_counts[path] += 1
                    if len(attr_values[path]) < 10:
                        attr_values[path].add(value)
                elif kind == "text":
                    if path not in seen_in_article:
                        field_counts[path] += 1
                        seen_in_article.add(path)
                    if len(text_samples[path]) < 3:
                        text_samples[path].append(value)

            # Track child multiplicity (e.g., how many Authors per article)
            for child in elem:
                _count_children(child, elem.tag, child_counts)

            elem.clear()

            if n_articles % 1000 == 0:
                elapsed = time.time() - start
                print(f"  ...scanned {n_articles:,} articles ({elapsed:.1f}s)")

    except ET.ParseError as e:
        print(f"XML parse error after {n_articles:,} articles: {e}")
    except Exception as e:
        print(f"Error after {n_articles:,} articles: {e}")

    elapsed = time.time() - start
    print(f"\nScanned {n_articles:,} articles in {elapsed:.1f}s\n")

    # ---- Report ----
    print("=" * 80)
    print("TEXT FIELDS (tag paths with text content)")
    print("=" * 80)
    print(f"\n{'Count':>7}  {'Pct':>6}  Path")
    print(f"{'-----':>7}  {'---':>6}  {'----'}")
    for path, count in field_counts.most_common():
        pct = 100.0 * count / n_articles
        print(f"{count:>7,}  {pct:>5.1f}%  {path}")
        for sample in text_samples.get(path, []):
            print(f"{'':>16}  ex: {sample}")

    print()
    print("=" * 80)
    print("ATTRIBUTES")
    print("=" * 80)
    print(f"\n{'Count':>7}  {'Pct':>6}  Attribute Path  ->  Sample Values")
    print(f"{'-----':>7}  {'---':>6}  {'----'}")
    for path, count in attr_counts.most_common():
        pct = 100.0 * count / n_articles
        vals = sorted(attr_values[path])
        vals_str = ", ".join(vals[:8])
        if len(attr_values[path]) > 8:
            vals_str += ", ..."
        print(f"{count:>7,}  {pct:>5.1f}%  {path}  ->  {vals_str}")

    print()
    print("=" * 80)
    print(f"TOTAL ARTICLES SCANNED: {n_articles:,}")
    print("=" * 80)


def _count_children(elem, parent_path, child_counts):
    tag_path = f"{parent_path}/{elem.tag}"
    child_counts[parent_path][elem.tag] += 1
    for child in elem:
        _count_children(child, tag_path, child_counts)


if __name__ == "__main__":
    main()
