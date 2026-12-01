#!/usr/bin/env python
"""
Clean and standardize both ESI CSVs so they share the exact same PMID set.

Steps:
  1. Remove all "Not found in PubMed" entries from journal refs
  2. Count valid refs and terms per paper
  3. Keep only PMIDs that have >=2 valid refs AND >=2 valid terms
  4. Save cleaned CSVs and a removed_pmids.csv with removal reasons
"""

import pandas as pd
import numpy as np
import time

JOURNAL_CSV = "ESI/pmid_journal_ref_final_728cols_cleaned_with_year.csv"
TERMS_CSV = "ESI/pmid_terms_wide_cleaned_with_year.csv"

OUT_JOURNAL = "ESI/pmid_journal_ref_cleaned_standardized.csv"
OUT_TERMS = "ESI/pmid_terms_wide_cleaned_standardized.csv"
OUT_REMOVED = "ESI/removed_pmids.csv"


def main():
    start = time.time()

    # ================================================================
    # 1. LOAD
    # ================================================================
    print("Loading journal refs CSV...")
    jdf = pd.read_csv(JOURNAL_CSV, dtype=str, low_memory=False)
    print(f"  Rows: {len(jdf):,}")

    print("Loading terms CSV...")
    tdf = pd.read_csv(TERMS_CSV, dtype=str, low_memory=False)
    print(f"  Rows: {len(tdf):,}")

    ref_cols = [c for c in jdf.columns if c.startswith("ref_")]
    term_cols = [c for c in tdf.columns if c.startswith("term_")]
    print(f"  ref_ columns: {len(ref_cols)}")
    print(f"  term_ columns: {len(term_cols)}")

    # ================================================================
    # 2. REMOVE "Not found in PubMed" FROM JOURNAL REFS
    # ================================================================
    print("\nRemoving 'Not found in PubMed' from journal refs...")
    not_found = "Not found in PubMed"
    ref_data = jdf[ref_cols].values

    mask = np.zeros(ref_data.shape, dtype=bool)
    for i in range(ref_data.shape[0]):
        for j in range(ref_data.shape[1]):
            v = ref_data[i, j]
            if isinstance(v, str) and v.strip().lower() == not_found.lower():
                mask[i, j] = True

    n_removed_cells = mask.sum()
    n_affected_rows = (mask.any(axis=1)).sum()
    ref_data[mask] = np.nan
    jdf[ref_cols] = ref_data
    print(f"  Cleared {n_removed_cells:,} cells across {n_affected_rows:,} papers")

    # ================================================================
    # 3. COUNT VALID REFS AND TERMS PER PAPER
    # ================================================================
    print("\nCounting valid values per paper...")

    ref_vals = jdf[ref_cols].values
    ref_counts = np.zeros(len(jdf), dtype=int)
    for i in range(len(jdf)):
        ref_counts[i] = sum(
            1 for v in ref_vals[i] if isinstance(v, str) and v.strip()
        )

    term_vals = tdf[term_cols].values
    term_counts = np.zeros(len(tdf), dtype=int)
    for i in range(len(tdf)):
        term_counts[i] = sum(
            1 for v in term_vals[i] if isinstance(v, str) and v.strip()
        )

    jdf["_ref_count"] = ref_counts
    tdf["_term_count"] = term_counts

    print(f"  Journal refs <2: {(ref_counts < 2).sum():,} papers")
    print(f"  MeSH terms  <2: {(term_counts < 2).sum():,} papers")

    # ================================================================
    # 4. BUILD REMOVAL LOG
    # ================================================================
    print("\nBuilding removal log...")

    j_pmids = set(jdf["pmid"].values)
    t_pmids = set(tdf["pmid"].values)
    all_pmids = j_pmids | t_pmids

    removed = []

    # Papers not in journal CSV at all
    for pmid in t_pmids - j_pmids:
        removed.append((pmid, "missing_from_journal_csv"))

    # Papers not in terms CSV at all
    for pmid in j_pmids - t_pmids:
        removed.append((pmid, "missing_from_terms_csv"))

    # Papers with <2 refs (after removing "Not found in PubMed")
    low_ref = jdf[jdf["_ref_count"] < 2]
    for _, row in low_ref.iterrows():
        removed.append((row["pmid"], f"refs_below_2 (count={row['_ref_count']})"))

    # Papers with <2 terms
    low_term = tdf[tdf["_term_count"] < 2]
    for _, row in low_term.iterrows():
        removed.append((row["pmid"], f"terms_below_2 (count={row['_term_count']})"))

    # Deduplicate: a PMID may have multiple reasons
    from collections import defaultdict
    reasons_by_pmid = defaultdict(list)
    for pmid, reason in removed:
        reasons_by_pmid[pmid].append(reason)

    # ================================================================
    # 5. COMPUTE VALID PMID SET
    # ================================================================
    valid_j = set(jdf[jdf["_ref_count"] >= 2]["pmid"].values)
    valid_t = set(tdf[tdf["_term_count"] >= 2]["pmid"].values)
    valid_pmids = valid_j & valid_t

    # Any PMID not in valid set gets added to removed if not already there
    for pmid in all_pmids - valid_pmids:
        if pmid not in reasons_by_pmid:
            reasons_by_pmid[pmid].append("not_in_both_valid_sets")

    print(f"\n  Total PMIDs across both files: {len(all_pmids):,}")
    print(f"  Valid in journal (>=2 refs):   {len(valid_j):,}")
    print(f"  Valid in terms (>=2 terms):    {len(valid_t):,}")
    print(f"  Valid in BOTH (intersection):  {len(valid_pmids):,}")
    print(f"  Removed PMIDs:                 {len(reasons_by_pmid):,}")

    # ================================================================
    # 6. SAVE REMOVED PMIDS
    # ================================================================
    removed_rows = []
    for pmid, reasons in sorted(reasons_by_pmid.items()):
        removed_rows.append({"pmid": pmid, "reasons": "; ".join(reasons)})

    removed_df = pd.DataFrame(removed_rows)
    removed_df.to_csv(OUT_REMOVED, index=False)
    print(f"\n  Saved {len(removed_df):,} removed PMIDs -> {OUT_REMOVED}")

    # ================================================================
    # 7. FILTER AND SAVE CLEANED CSVs
    # ================================================================
    jdf_clean = jdf[jdf["pmid"].isin(valid_pmids)].drop(columns=["_ref_count"])
    tdf_clean = tdf[tdf["pmid"].isin(valid_pmids)].drop(columns=["_term_count"])

    # Sort by pmid for consistency
    jdf_clean = jdf_clean.sort_values("pmid").reset_index(drop=True)
    tdf_clean = tdf_clean.sort_values("pmid").reset_index(drop=True)

    assert set(jdf_clean["pmid"].values) == set(tdf_clean["pmid"].values), \
        "PMID sets don't match!"
    assert len(jdf_clean) == len(tdf_clean), \
        f"Row counts don't match: {len(jdf_clean)} vs {len(tdf_clean)}"

    print(f"\n  Final matched rows: {len(jdf_clean):,}")

    jdf_clean.to_csv(OUT_JOURNAL, index=False)
    print(f"  Saved -> {OUT_JOURNAL}")

    tdf_clean.to_csv(OUT_TERMS, index=False)
    print(f"  Saved -> {OUT_TERMS}")

    # ================================================================
    # SUMMARY
    # ================================================================
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Original journal rows:     {len(jdf):,}")
    print(f"  Original terms rows:       {len(tdf):,}")
    print(f"  'Not found in PubMed' cleared: {n_removed_cells:,} cells")
    print(f"  Removed PMIDs total:       {len(reasons_by_pmid):,}")

    # Breakdown
    reason_counts = defaultdict(int)
    for reasons in reasons_by_pmid.values():
        for r in reasons:
            reason_counts[r.split(" (")[0]] += 1
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"    {reason}: {count:,}")

    print(f"  Final standardized rows:   {len(jdf_clean):,}")
    print(f"  Runtime: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
