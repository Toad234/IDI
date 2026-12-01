#!/usr/bin/env python
"""
Yearly novelty summary across both dimensions (content + context).
Outputs a human-readable txt report to results/.
"""

import os
import pickle
import random
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONTENT_CSV = os.path.join(SCRIPT_DIR, "content_novelty_evans_shi.csv")
CONTEXT_CSV = os.path.join(SCRIPT_DIR, "context_novelty_evans_shi.csv")
CONTENT_PKL = os.path.join(SCRIPT_DIR, "theta_content_evans_shi.pkl")
CONTEXT_PKL = os.path.join(SCRIPT_DIR, "theta_evans_shi.pkl")
OUTPUT_TXT = os.path.join(SCRIPT_DIR, "novelty_summary.txt")

TOP_N = 10


# ============================================================
# AUC ESTIMATION (from reference evaluate.py)
# ============================================================

def ph(h, theta):
    """Propensity of a hyperedge."""
    return max(theta[list(h), :].prod(axis=0).sum(), 1e-8)


def estimate_auc(theta, edges_dict, N, iterations=10, batchsize=1000):
    """
    AUC: fraction of times a real edge scores higher than a random one.
    """
    edge_keys = list(edges_dict.keys())
    edge_set = set(edge_keys)
    batchsize2 = min(batchsize, len(edge_keys))
    auc = np.zeros(iterations)

    for i in range(iterations):
        sample = random.sample(edge_keys, batchsize2)
        l_pos = np.zeros(batchsize2)
        l_neg = np.zeros(batchsize2)
        for j, h in enumerate(sample):
            l_pos[j] = ph(h, theta)
            while True:
                e = tuple(sorted(random.sample(range(N), len(h))))
                if e not in edge_set:
                    break
            l_neg[j] = ph(e, theta)
        auc[i] = (l_pos >= l_neg).sum() / batchsize2

    return float(auc.mean()), float(auc.std())


def try_load_pkl(path):
    """Try loading a pkl from results/ or root."""
    for p in [path, os.path.basename(path)]:
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
    return None


# ============================================================
# MAIN
# ============================================================

def main():
    lines = []

    def w(text=""):
        lines.append(text)
        print(text)

    w("=" * 78)
    w("NOVELTY SUMMARY REPORT")
    w(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 78)

    # --- Load CSVs ---
    content_df = pd.read_csv(CONTENT_CSV) if os.path.exists(CONTENT_CSV) else None
    context_df = pd.read_csv(CONTEXT_CSV) if os.path.exists(CONTEXT_CSV) else None

    if content_df is None and context_df is None:
        w("\nERROR: No novelty CSVs found in results/.")
        return

    # --- Merge ---
    if content_df is not None and context_df is not None:
        merged = pd.merge(content_df, context_df, on=["pmid", "year"], how="outer")
        w(f"\nContent papers:  {len(content_df):,}")
        w(f"Context papers:  {len(context_df):,}")
        w(f"Merged (union):  {len(merged):,}")
        w(f"Both dimensions: {merged.dropna(subset=['content_novelty','context_novelty']).shape[0]:,}")
    elif content_df is not None:
        merged = content_df.copy()
        w(f"\nContent papers: {len(content_df):,}")
        w("Context CSV not found — reporting content only.")
    else:
        merged = context_df.copy()
        w(f"\nContext papers: {len(context_df):,}")
        w("Content CSV not found — reporting context only.")

    years = sorted(merged["year"].unique())

    # ================================================================
    # SECTION 1: YEARLY STATISTICS
    # ================================================================
    w("\n" + "=" * 78)
    w("YEARLY STATISTICS")
    w("=" * 78)

    has_content = "content_novelty" in merged.columns
    has_context = "context_novelty" in merged.columns

    header_parts = [f"{'Year':>6}", f"{'N':>8}"]
    if has_content:
        header_parts += [f"{'Cont Mean':>10}", f"{'Cont Std':>10}",
                         f"{'Cont Med':>10}", f"{'Cont 95p':>10}"]
    if has_context:
        header_parts += [f"{'Cntx Mean':>10}", f"{'Cntx Std':>10}",
                         f"{'Cntx Med':>10}", f"{'Cntx 95p':>10}"]
    w()
    w("  ".join(header_parts))
    w("-" * len("  ".join(header_parts)))

    for year in years:
        yr = merged[merged["year"] == year]
        parts = [f"{year:>6}", f"{len(yr):>8}"]

        if has_content:
            c = yr["content_novelty"].dropna()
            if len(c) > 0:
                parts += [f"{c.mean():>10.4f}", f"{c.std():>10.4f}",
                          f"{c.median():>10.4f}", f"{np.percentile(c, 95):>10.4f}"]
            else:
                parts += [f"{'—':>10}"] * 4

        if has_context:
            x = yr["context_novelty"].dropna()
            if len(x) > 0:
                parts += [f"{x.mean():>10.4f}", f"{x.std():>10.4f}",
                          f"{x.median():>10.4f}", f"{np.percentile(x, 95):>10.4f}"]
            else:
                parts += [f"{'—':>10}"] * 4

        w("  ".join(parts))

    # Overall
    w()
    parts = [f"{'ALL':>6}", f"{len(merged):>8}"]
    if has_content:
        c = merged["content_novelty"].dropna()
        parts += [f"{c.mean():>10.4f}", f"{c.std():>10.4f}",
                  f"{c.median():>10.4f}", f"{np.percentile(c, 95):>10.4f}"]
    if has_context:
        x = merged["context_novelty"].dropna()
        parts += [f"{x.mean():>10.4f}", f"{x.std():>10.4f}",
                  f"{x.median():>10.4f}", f"{np.percentile(x, 95):>10.4f}"]
    w("  ".join(parts))

    # ================================================================
    # SECTION 2: MOST NOVEL PAPERS PER YEAR
    # ================================================================
    for dim_name, col_name in [("CONTENT", "content_novelty"),
                                ("CONTEXT", "context_novelty")]:
        if col_name not in merged.columns:
            continue

        w("\n" + "=" * 78)
        w(f"TOP {TOP_N} MOST NOVEL PAPERS PER YEAR — {dim_name}")
        w("=" * 78)

        for year in years:
            yr = merged[merged["year"] == year].dropna(subset=[col_name])
            if len(yr) == 0:
                continue
            top = yr.nlargest(TOP_N, col_name)

            w(f"\n  --- {year} ({len(yr):,} papers) ---")
            for rank, (_, row) in enumerate(top.iterrows(), 1):
                extra = ""
                if has_content and has_context:
                    other = "context_novelty" if col_name == "content_novelty" else "content_novelty"
                    oval = row.get(other)
                    if pd.notna(oval):
                        extra = f"  ({other.split('_')[0][:4]}={oval:.4f})"
                w(f"    {rank:>2}. PMID {row['pmid']}  {col_name.split('_')[0][:4]}={row[col_name]:.4f}{extra}")

    # ================================================================
    # SECTION 3: MOST NOVEL ON BOTH DIMENSIONS (COMBINED)
    # ================================================================
    if has_content and has_context:
        both = merged.dropna(subset=["content_novelty", "context_novelty"]).copy()

        if len(both) > 0:
            for col in ["content_novelty", "context_novelty"]:
                mu = both[col].mean()
                sd = both[col].std()
                both[f"{col}_z"] = (both[col] - mu) / max(sd, 1e-10)

            both["combined_z"] = both["content_novelty_z"] + both["context_novelty_z"]

            w("\n" + "=" * 78)
            w(f"TOP {TOP_N} MOST NOVEL ON BOTH DIMENSIONS (combined z-score) PER YEAR")
            w("=" * 78)

            for year in years:
                yr = both[both["year"] == year]
                if len(yr) == 0:
                    continue
                top = yr.nlargest(TOP_N, "combined_z")
                w(f"\n  --- {year} ({len(yr):,} papers) ---")
                for rank, (_, row) in enumerate(top.iterrows(), 1):
                    w(f"    {rank:>2}. PMID {row['pmid']}  "
                      f"content={row['content_novelty']:.4f}  "
                      f"context={row['context_novelty']:.4f}  "
                      f"combined_z={row['combined_z']:.3f}")

            w("\n" + "-" * 78)
            w(f"TOP {TOP_N} MOST NOVEL OVERALL (all years combined)")
            w("-" * 78)
            top_all = both.nlargest(TOP_N, "combined_z")
            for rank, (_, row) in enumerate(top_all.iterrows(), 1):
                w(f"  {rank:>2}. PMID {row['pmid']} ({int(row['year'])})  "
                  f"content={row['content_novelty']:.4f}  "
                  f"context={row['context_novelty']:.4f}  "
                  f"combined_z={row['combined_z']:.3f}")

    # ================================================================
    # SECTION 4: AUC (if theta pkl files available)
    # ================================================================
    for label, pkl_path in [("CONTENT", CONTENT_PKL), ("CONTEXT", CONTEXT_PKL)]:
        data = try_load_pkl(pkl_path)
        if data is None:
            continue

        thetas = data["thetas"]
        K = data["K"]

        if label == "CONTENT":
            id_map = data.get("term_to_id", {})
            src_csv = CONTENT_CSV
            src_df = content_df
        else:
            id_map = data.get("journal_to_id", {})
            src_csv = CONTEXT_CSV
            src_df = context_df

        if src_df is None:
            continue

        N = max(id_map.values()) + 1 if id_map else 0
        if N == 0:
            continue

        w("\n" + "=" * 78)
        w(f"AUC EVALUATION — {label}")
        w("=" * 78)

        # Reconstruct edges_by_year from the original data CSV
        orig_csv = None
        parent_dir = os.path.dirname(SCRIPT_DIR)
        if label == "CONTENT":
            candidates = [
                os.path.join(parent_dir, "pmid_terms_wide_cleaned_standardized.csv"),
                "pmid_terms_wide_cleaned_with_year.csv",
                "pmid_terms_wide_cleaned_standardized.csv",
            ]
        else:
            candidates = [
                os.path.join(parent_dir, "pmid_journal_ref_cleaned_standardized.csv"),
                "pmid_journal_ref_final_728cols_cleaned_with_year.csv",
                "pmid_journal_ref_cleaned_standardized.csv",
            ]

        for c in candidates:
            if os.path.exists(c):
                orig_csv = c
                break

        if orig_csv is None:
            w(f"  (Skipped — original data CSV not found for edge reconstruction)")
            continue

        w(f"  Loading edges from {orig_csv}...")
        odf = pd.read_csv(orig_csv, dtype=str, low_memory=False)
        odf["year"] = odf["year"].astype(int)

        if label == "CONTENT":
            item_cols = [c for c in odf.columns if c.startswith("term_")]
        else:
            item_cols = [c for c in odf.columns if c.startswith("ref_")]

        edges_by_year = {}
        for year in sorted(odf["year"].unique()):
            ydf = odf[odf["year"] == year]
            edge_counter = Counter()
            for i in range(len(ydf)):
                row = ydf.iloc[i]
                items = [row[c].lower().strip() for c in item_cols
                         if isinstance(row[c], str) and row[c].strip()]
                node_ids = tuple(sorted(id_map[t] for t in items if t in id_map))
                if len(node_ids) >= 2:
                    edge_counter[node_ids] += 1
            if edge_counter:
                edges_by_year[year] = edge_counter

        theta_years = sorted(thetas.keys())
        w(f"\n  {'Year':>6}  {'Edges':>8}  {'AUC':>8}  {'Std':>8}")
        w(f"  {'-'*6}  {'-'*8}  {'-'*8}  {'-'*8}")

        for year in sorted(edges_by_year.keys()):
            ty = max([y for y in theta_years if y <= year], default=theta_years[0])
            theta = thetas[ty]
            E = edges_by_year[year]
            auc_mean, auc_std = estimate_auc(theta, E, N,
                                             iterations=10, batchsize=1000)
            w(f"  {year:>6}  {len(E):>8,}  {auc_mean:>8.4f}  {auc_std:>8.4f}")

    # ================================================================
    # WRITE OUTPUT
    # ================================================================
    w("\n" + "=" * 78)
    w("END OF REPORT")
    w("=" * 78)

    with open(OUTPUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n→ Saved to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
