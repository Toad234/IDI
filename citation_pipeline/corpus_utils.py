"""Corpus = rows in merged_pmid_to_cited_pmid.csv; optional XML metadata for titles/country."""

from __future__ import annotations

import os
from collections import defaultdict

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

DEFAULT_MERGED = os.path.join(SCRIPT_DIR, "merged_pmid_to_cited_pmid.csv")
ALT_MERGED = os.path.join(
    PROJECT_ROOT, "ESI", "Current", "merged_pmid_to_cited_pmid.csv"
)
PAPERS_CORPUS_PATH = os.path.join(OUTPUT_DIR, "papers_corpus.csv")

ANALYSIS_COHORT_CANDIDATES = (
    os.path.join(PROJECT_ROOT, "ESI", "Current", "standardized_pmid_journal.csv"),
    os.path.join(PROJECT_ROOT, "ESI", "Current", "standardized_pmid_term.csv"),
)

METADATA_CANDIDATES = (os.path.join(OUTPUT_DIR, "papers_metadata.csv"),)


def resolve_merged_path(explicit: str | None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"Merged cited-PMID file not found: {explicit}")
        return explicit
    for p in (DEFAULT_MERGED, ALT_MERGED):
        if os.path.isfile(p):
            return p
    raise SystemExit(
        "Merged cited-PMID file not found. Expected "
        f"{DEFAULT_MERGED} or {ALT_MERGED} (or pass --merged-cited)."
    )


def resolve_metadata_path(explicit: str | None) -> str | None:
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"Metadata CSV not found: {explicit}")
        return explicit
    for p in METADATA_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def load_corpus_from_merged(merged_path: str) -> pd.DataFrame:
    """One row per corpus paper: pmid, publication_year (from merged `year`)."""
    df = pd.read_csv(merged_path, usecols=["pmid", "year"], dtype=str)
    df["pmid"] = df["pmid"].astype(str)
    df = df.rename(columns={"year": "publication_year"})
    df["country"] = ""
    df["article_title"] = ""
    df["journal"] = ""
    return df


def enrich_with_metadata(corpus: pd.DataFrame, metadata_path: str | None) -> pd.DataFrame:
    if not metadata_path:
        return corpus
    meta = pd.read_csv(metadata_path, dtype=str)
    if "pmid" not in meta.columns:
        raise SystemExit(f"{metadata_path}: missing pmid column")
    meta["pmid"] = meta["pmid"].astype(str)
    if "publication_year" not in meta.columns and "year" in meta.columns:
        meta["publication_year"] = meta["year"]
    keep = ["pmid"]
    for col in ("country", "article_title", "journal"):
        if col in meta.columns:
            keep.append(col)
    meta = meta[keep].drop_duplicates("pmid")
    out = corpus.drop(columns=["country", "article_title", "journal"], errors="ignore")
    out = out.merge(meta, on="pmid", how="left")
    for col in ("country", "article_title", "journal"):
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("")
    return out


def load_papers_corpus(
    merged_path: str | None = None,
    metadata_path: str | None = None,
) -> pd.DataFrame:
    merged = resolve_merged_path(merged_path)
    corpus = load_corpus_from_merged(merged)
    meta = resolve_metadata_path(metadata_path)
    return enrich_with_metadata(corpus, meta)


def resolve_analysis_cohort_path(explicit: str | None) -> str:
    if explicit:
        if not os.path.isfile(explicit):
            raise SystemExit(f"Analysis cohort CSV not found: {explicit}")
        return explicit
    for p in ANALYSIS_COHORT_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise SystemExit(
        "Analysis cohort PMID list not found. Expected one of:\n  "
        + "\n  ".join(ANALYSIS_COHORT_CANDIDATES)
        + "\n(or pass --analysis-cohort)."
    )


def load_analysis_cohort_pmids(path: str | None = None) -> set[str]:
    cohort_path = resolve_analysis_cohort_path(path)
    df = pd.read_csv(cohort_path, usecols=["pmid"], dtype=str)
    return set(df["pmid"].astype(str))


def write_papers_corpus(df: pd.DataFrame) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cols = ["pmid", "publication_year", "country", "article_title", "journal"]
    df[cols].to_csv(PAPERS_CORPUS_PATH, index=False)
    return PAPERS_CORPUS_PATH


def merged_reference_stats(merged_path: str | None = None) -> dict[str, int]:
    """Counts from merged_pmid_to_cited_pmid (outgoing refs vs in-corpus links)."""
    import csv

    path = resolve_merged_path(merged_path)
    corpus: set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                corpus.add(row[0].strip())

    with_outgoing = 0
    with_in_corpus_outgoing = 0
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for row in reader:
            if not row:
                continue
            refs = [
                row[i].strip()
                for i in cited_idx
                if i < len(row) and row[i].strip()
            ]
            if not refs:
                continue
            with_outgoing += 1
            if any(r in corpus for r in refs):
                with_in_corpus_outgoing += 1

    return {
        "corpus_rows": len(corpus),
        "with_outgoing_refs": with_outgoing,
        "with_in_corpus_outgoing": with_in_corpus_outgoing,
    }


def outgoing_ref_counts_for_subset(
    merged_path: str | None,
    subset: set[str],
    corpus_pmids: set[str],
) -> tuple[int, int]:
    """Papers in subset with any outgoing refs / with ≥1 cited PMID in corpus_pmids."""
    import csv

    path = resolve_merged_path(merged_path)
    with_any = 0
    with_in = 0
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            if pmid not in subset:
                continue
            refs = [
                row[i].strip()
                for i in cited_idx
                if i < len(row) and row[i].strip()
            ]
            if not refs:
                continue
            with_any += 1
            if any(r in corpus_pmids for r in refs):
                with_in += 1
    return with_any, with_in


def merged_outgoing_by_pmid(merged_path: str | None = None) -> dict[str, int]:
    """Per-PMID count of outgoing cited_pmid cells in merged (0 if none)."""
    import csv

    path = resolve_merged_path(merged_path)
    counts: dict[str, int] = defaultdict(int)
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        cited_idx = [i for i, c in enumerate(header) if c.startswith("cited_pmid_")]
        for row in reader:
            if not row:
                continue
            pmid = row[0].strip()
            n = sum(
                1
                for i in cited_idx
                if i < len(row) and row[i].strip()
            )
            counts[pmid] = n
    return counts
