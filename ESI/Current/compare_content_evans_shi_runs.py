#!/usr/bin/env python
"""
Compare the three Evans–Shi content-novelty controlled runs.

Loads:
  content_novelty_evans_shi_{primary_baseline,stability_test,literal_reproduction}.csv
  diagnostics_content_{primary_baseline,stability_test,literal_reproduction}.pkl

Reports:
  1. Novelty rank stability (Spearman of content_novelty_faithful_pct)
  2. Annual forward AUC
  3. Gradient clipping diagnostics
  4. Theta magnitude
  5. Final-subepoch likelihood / flare flags
  6. Interpretation (prefer unclipped copy baseline unless clipping clearly wins)
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RUNS = ("primary_baseline", "stability_test", "literal_reproduction")
MERGE_KEYS = ["pmid", "year"]
SCORE_COL = "content_novelty_faithful_pct"


def load_novelty(run_label: str, directory: Path) -> pd.DataFrame:
    path = directory / f"content_novelty_evans_shi_{run_label}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing novelty CSV: {path}")
    df = pd.read_csv(path)
    needed = MERGE_KEYS + [SCORE_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[needed].copy()


def load_diagnostics(run_label: str, directory: Path) -> dict:
    path = directory / f"diagnostics_content_{run_label}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing diagnostics pickle: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def spearman_by_year(left: pd.DataFrame, right: pd.DataFrame, label: str) -> tuple[pd.DataFrame, float]:
    merged = left.merge(right, on=MERGE_KEYS, suffixes=("_a", "_b"), how="inner")
    rows = []
    for year, g in merged.groupby("year"):
        if len(g) < 3:
            rho, p = np.nan, np.nan
        else:
            rho, p = spearmanr(g[f"{SCORE_COL}_a"], g[f"{SCORE_COL}_b"])
        rows.append({"comparison": label, "year": int(year), "n": len(g),
                     "spearman": float(rho) if rho == rho else np.nan,
                     "pvalue": float(p) if p == p else np.nan})
    per_year = pd.DataFrame(rows).sort_values("year")
    if len(merged) >= 3:
        pooled_rho, _ = spearmanr(merged[f"{SCORE_COL}_a"], merged[f"{SCORE_COL}_b"])
        pooled = float(pooled_rho)
    else:
        pooled = float("nan")
    return per_year, pooled


def fmt(x, nd=4):
    if x is None:
        return "NA"
    try:
        if x != x:  # NaN
            return "NA"
    except Exception:
        return str(x)
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}g}"


def build_report(directory: Path) -> str:
    novelty = {r: load_novelty(r, directory) for r in RUNS}
    diags = {r: load_diagnostics(r, directory) for r in RUNS}

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Evans–Shi content novelty — three-run comparison")
    lines.append("=" * 72)
    lines.append(f"Directory: {directory.resolve()}")
    lines.append("")

    # ---- 1. Novelty rank stability ----
    lines.append("1. NOVELTY RANK STABILITY")
    lines.append("-" * 72)
    lines.append(f"Score column: {SCORE_COL}")
    lines.append(f"Merge keys: {MERGE_KEYS}")
    lines.append("")

    rank_tables = {}
    pooled = {}
    for other in ("stability_test", "literal_reproduction"):
        label = f"primary_baseline vs {other}"
        per_year, pooled_rho = spearman_by_year(novelty["primary_baseline"], novelty[other], label)
        rank_tables[other] = per_year
        pooled[other] = pooled_rho
        lines.append(label)
        lines.append(per_year.to_string(index=False))
        lines.append(f"Pooled Spearman: {fmt(pooled_rho)}")
        lines.append("")

    # ---- 2. Forward AUC ----
    lines.append("2. ANNUAL FORWARD AUC")
    lines.append("-" * 72)
    years_auc = sorted({
        y
        for r in RUNS
        for y in diags[r].get("forward_auc", {}).keys()
    })
    auc_rows = []
    for year in years_auc:
        row = {"year": year}
        for r in RUNS:
            fa = diags[r].get("forward_auc", {}).get(year, {})
            row[f"{r}_mean"] = fa.get("mean", np.nan)
            row[f"{r}_std"] = fa.get("std", np.nan)
        auc_rows.append(row)
    auc_df = pd.DataFrame(auc_rows)
    if len(auc_df):
        lines.append(auc_df.to_string(index=False))
        lines.append("")
        for r in RUNS:
            col = f"{r}_mean"
            lines.append(f"Mean AUC across years [{r}]: {fmt(auc_df[col].mean())}")
    else:
        lines.append("(no forward AUC entries found)")
    lines.append("")

    # ---- 3. Gradient clipping ----
    lines.append("3. GRADIENT CLIPPING")
    lines.append("-" * 72)
    years_all = sorted({
        y for r in RUNS for y in diags[r].get("by_year", {}).keys()
    })
    clip_rows = []
    for year in years_all:
        for r in RUNS:
            yd = diags[r]["by_year"][year]
            norms = np.asarray(yd.get("raw_grad_norms", []), dtype=np.float64)
            n_batches = int(yd.get("n_batches", len(norms)))
            # Baseline and literal must explicitly report zero clipped batches
            if diags[r].get("gradient_clip", "none") == "none":
                n_clipped = 0
                clipped_fraction = 0.0
            else:
                n_clipped = int(yd.get("n_clipped", 0))
                clipped_fraction = float(yd.get("clipped_fraction", 0.0))
            thr = yd.get("threshold", None)
            if thr is None and r == "stability_test":
                thr = diags[r].get("threshold_by_year", {}).get(year)
            if thr is None and r == "primary_baseline":
                thr = diags[r].get("threshold_by_year", {}).get(year)
            clip_rows.append({
                "year": year,
                "run": r,
                "n_batches": n_batches,
                "n_clipped": n_clipped,
                "clipped_fraction": clipped_fraction,
                "threshold": thr if thr is not None else np.nan,
                "grad_norm_median": float(np.median(norms)) if len(norms) else np.nan,
                "grad_norm_p99": float(np.percentile(norms, 99)) if len(norms) else np.nan,
                "grad_norm_max": float(np.max(norms)) if len(norms) else np.nan,
            })
    clip_df = pd.DataFrame(clip_rows)
    lines.append(clip_df.to_string(index=False))
    lines.append("")

    # ---- 4. Theta magnitude ----
    lines.append("4. THETA MAGNITUDE")
    lines.append("-" * 72)
    theta_rows = []
    for year in years_all:
        base_max = diags["primary_baseline"]["by_year"][year]["theta_max"]
        for r in RUNS:
            yd = diags[r]["by_year"][year]
            theta_rows.append({
                "year": year,
                "run": r,
                "theta_median": yd["theta_median"],
                "theta_p99": yd["theta_p99"],
                "theta_max": yd["theta_max"],
                "max_ratio_vs_baseline": (
                    float(yd["theta_max"] / base_max) if base_max else np.nan
                ),
            })
    theta_df = pd.DataFrame(theta_rows)
    lines.append(theta_df.to_string(index=False))
    lines.append("")
    # Aggregate ratios across years
    lit_ratios = [
        diags["literal_reproduction"]["by_year"][y]["theta_max"]
        / diags["primary_baseline"]["by_year"][y]["theta_max"]
        for y in years_all
        if diags["primary_baseline"]["by_year"][y]["theta_max"]
    ]
    stab_ratios = [
        diags["stability_test"]["by_year"][y]["theta_max"]
        / diags["primary_baseline"]["by_year"][y]["theta_max"]
        for y in years_all
        if diags["primary_baseline"]["by_year"][y]["theta_max"]
    ]
    lines.append(
        f"literal maximum / baseline maximum (mean over years): {fmt(np.mean(lit_ratios) if lit_ratios else np.nan)}"
    )
    lines.append(
        f"stability maximum / baseline maximum (mean over years): {fmt(np.mean(stab_ratios) if stab_ratios else np.nan)}"
    )
    lines.append("")

    # ---- 5. Final-subepoch likelihood ----
    lines.append("5. FINAL-SUBEPOCH LIKELIHOOD")
    lines.append("-" * 72)
    ll_rows = []
    for year in years_all:
        for r in RUNS:
            yd = diags[r]["by_year"][year]
            ll_rows.append({
                "year": year,
                "run": r,
                "mean": yd["ll_mean"],
                "median": yd["ll_median"],
                "minimum": yd["ll_min"],
                "maximum": yd["ll_max"],
                "flare": bool(yd["flare"]),
            })
    ll_df = pd.DataFrame(ll_rows)
    lines.append(ll_df.to_string(index=False))
    lines.append("")

    # ---- 6. Interpretation ----
    lines.append("6. INTERPRETATION")
    lines.append("-" * 72)

    base_flares = {y for y, yd in diags["primary_baseline"]["by_year"].items() if yd["flare"]}
    lit_flares = {y for y, yd in diags["literal_reproduction"]["by_year"].items() if yd["flare"]}
    stab_flares = {y for y, yd in diags["stability_test"]["by_year"].items() if yd["flare"]}

    stab_clip = clip_df[clip_df["run"] == "stability_test"]
    mean_clip_frac = float(stab_clip["clipped_fraction"].mean()) if len(stab_clip) else float("nan")

    spearman_stab = pooled.get("stability_test", float("nan"))
    spearman_lit = pooled.get("literal_reproduction", float("nan"))

    if len(auc_df):
        auc_base = float(auc_df["primary_baseline_mean"].mean())
        auc_stab = float(auc_df["stability_test_mean"].mean())
        auc_lit = float(auc_df["literal_reproduction_mean"].mean())
    else:
        auc_base = auc_stab = auc_lit = float("nan")

    mean_lit_ratio = float(np.mean(lit_ratios)) if lit_ratios else float("nan")
    mean_stab_ratio = float(np.mean(stab_ratios)) if stab_ratios else float("nan")

    clip_removes_flares = (len(base_flares) > 0 or len(lit_flares) > 0) and len(stab_flares) == 0
    clip_rare = (not np.isnan(mean_clip_frac)) and (mean_clip_frac <= 0.01)
    ranks_preserved = (not np.isnan(spearman_stab)) and (spearman_stab >= 0.95)
    auc_ok = (not np.isnan(auc_stab)) and (not np.isnan(auc_base)) and (auc_stab >= auc_base - 0.01)
    alias_inflates = (not np.isnan(mean_lit_ratio)) and (mean_lit_ratio > 2.0)
    alias_hurts_ranks = (not np.isnan(spearman_lit)) and (spearman_lit < 0.95)
    alias_flares = len(lit_flares) > 0
    baseline_stable = len(base_flares) == 0

    lines.append(
        f"Calibrated clipping removes rare likelihood flares: "
        f"{'YES' if clip_removes_flares else 'NO'} "
        f"(baseline flares={sorted(base_flares) or 'none'}; "
        f"literal flares={sorted(lit_flares) or 'none'}; "
        f"stability flares={sorted(stab_flares) or 'none'})"
    )
    lines.append(
        f"Clipping affects only a small fraction of batches: "
        f"{'YES' if clip_rare else 'NO'} "
        f"(mean clipped fraction={fmt(mean_clip_frac, 4)}; design target ~0.5%)"
    )
    lines.append(
        f"Clipping preserves within-year paper rankings: "
        f"{'YES' if ranks_preserved else 'NO'} "
        f"(pooled Spearman baseline vs stability={fmt(spearman_stab)})"
    )
    lines.append(
        f"AUC remains stable or improves under clipping: "
        f"{'YES' if auc_ok else 'NO'} "
        f"(baseline mean AUC={fmt(auc_base)}; stability mean AUC={fmt(auc_stab)}; "
        f"literal mean AUC={fmt(auc_lit)})"
    )
    lines.append(
        f"Aliasing inflates theta values: "
        f"{'YES' if alias_inflates else 'NO'} "
        f"(mean literal_max/baseline_max={fmt(mean_lit_ratio)}; "
        f"mean stability_max/baseline_max={fmt(mean_stab_ratio)})"
    )
    lines.append(
        f"Aliasing changes novelty rankings materially: "
        f"{'YES' if alias_hurts_ranks else 'NO'} "
        f"(pooled Spearman baseline vs literal={fmt(spearman_lit)})"
    )
    lines.append(
        f"Aliasing produces likelihood flares: "
        f"{'YES' if alias_flares else 'NO'}"
    )
    lines.append(
        f"Unclipped copy-boundary baseline already stable (no flares): "
        f"{'YES' if baseline_stable else 'NO'}"
    )
    lines.append("")

    # Prefer unclipped copy baseline unless clipping clearly improves stability
    # while preserving novelty ranks and forward AUC.
    clipping_clearly_helps = (
        clip_removes_flares
        and ranks_preserved
        and auc_ok
        and not baseline_stable
    )
    if clipping_clearly_helps:
        recommendation = (
            "RECOMMENDATION: Prefer stability_test (calibrated clipping). "
            "It removes flares while preserving ranks and AUC; the unclipped "
            "baseline was not already stable."
        )
    else:
        recommendation = (
            "RECOMMENDATION: Prefer primary_baseline (unclipped copy boundary). "
            "Do not automatically adopt the clipped run; clipping did not clearly "
            "improve stability while preserving novelty ranks and forward AUC, "
            "or the copy-boundary baseline was already sufficiently stable."
        )
    lines.append(recommendation)
    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Compare Evans–Shi content three-run experiment outputs"
    )
    ap.add_argument(
        "--dir",
        default=".",
        help="Directory containing novelty CSVs and diagnostics pickles",
    )
    ap.add_argument(
        "--out",
        default="comparison_content_evans_shi_report.txt",
        help="Report output path",
    )
    args = ap.parse_args()

    directory = Path(args.dir)
    report = build_report(directory)
    out_path = Path(args.out)
    out_path.write_text(report)
    print(report)
    print(f"\n→ Wrote {out_path}")


if __name__ == "__main__":
    main()
