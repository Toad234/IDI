#!/usr/bin/env python
"""
Compare rank-stability-converged context novelty across seeds 42, 43, and 44.

Loads (from this folder by default):
  context_novelty_evans_shi_copy_lr_rank_converge_seed{42,43,44}.csv
  diagnostics_context_copy_lr_rank_converge_seed{42,43,44}.pkl

Reports per seed-pair (42vs43, 42vs44, 43vs44):
  - Per-year and pooled percentile-novelty Spearman
  - Mean absolute percentile difference
  - Top-1% / top-5% / top-10% overlap
  - Annual forward AUC
  - Epoch stopped / locked checkpoint, final theta-change, rank Spearman
"""

from __future__ import annotations

import argparse
import itertools
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SEEDS = (42, 43, 44)
RUN_TAG = "copy_lr_rank_converge"
MERGE_KEYS = ["pmid", "year"]
SCORE_COL = "context_novelty_faithful_pct"
DEFAULT_DIR = Path(__file__).resolve().parent


def seed_label(seed: int) -> str:
    return f"{RUN_TAG}_seed{seed}"


def load_novelty(seed: int, directory: Path) -> pd.DataFrame:
    path = directory / f"context_novelty_evans_shi_{seed_label(seed)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing novelty CSV: {path}")
    df = pd.read_csv(path)
    needed = MERGE_KEYS + [SCORE_COL]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[needed].copy()


def load_diagnostics(seed: int, directory: Path) -> dict:
    path = directory / f"diagnostics_context_{seed_label(seed)}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing diagnostics pickle: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def fmt(x, nd=4):
    if x is None:
        return "NA"
    try:
        if x != x:
            return "NA"
    except Exception:
        return str(x)
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{nd}g}"


def top_pct_overlap_within_year(g: pd.DataFrame, pct: float) -> float:
    """Overlap of top-pct papers within a single year."""
    n = len(g)
    if n == 0:
        return float("nan")
    k = max(1, int(round(n * pct)))
    a = g.nlargest(k, f"{SCORE_COL}_a")
    b = g.nlargest(k, f"{SCORE_COL}_b")
    keys_a = set(a["pmid"].astype(str))
    keys_b = set(b["pmid"].astype(str))
    return float(len(keys_a & keys_b) / k)


def pair_novelty_stats(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    merged = left.merge(right, on=MERGE_KEYS, suffixes=("_a", "_b"), how="inner")
    rows = []
    top1, top5, top10, weights = [], [], [], []
    for year, g in merged.groupby("year"):
        if len(g) < 3:
            rho = np.nan
        else:
            rho, _ = spearmanr(g[f"{SCORE_COL}_a"], g[f"{SCORE_COL}_b"])
        t1 = top_pct_overlap_within_year(g, 0.01)
        t5 = top_pct_overlap_within_year(g, 0.05)
        t10 = top_pct_overlap_within_year(g, 0.10)
        rows.append({
            "year": int(year),
            "n": len(g),
            "spearman": float(rho) if rho == rho else np.nan,
            "mae_pct": float(np.mean(np.abs(g[f"{SCORE_COL}_a"] - g[f"{SCORE_COL}_b"]))),
            "top1_overlap": t1,
            "top5_overlap": t5,
            "top10_overlap": t10,
        })
        if np.isfinite(t1):
            top1.append(t1); top5.append(t5); top10.append(t10); weights.append(len(g))
    per_year = pd.DataFrame(rows).sort_values("year")
    if len(merged) >= 3:
        pooled_rho, _ = spearmanr(merged[f"{SCORE_COL}_a"], merged[f"{SCORE_COL}_b"])
        pooled = float(pooled_rho) if pooled_rho == pooled_rho else float("nan")
    else:
        pooled = float("nan")
    mae = float(np.mean(np.abs(merged[f"{SCORE_COL}_a"] - merged[f"{SCORE_COL}_b"]))) if len(merged) else float("nan")
    def _wmean(vals):
        return float(np.average(vals, weights=weights)) if vals else float("nan")
    return {
        "per_year": per_year,
        "pooled_spearman": pooled,
        "mae_pct": mae,
        "top1_overlap": _wmean(top1),
        "top5_overlap": _wmean(top5),
        "top10_overlap": _wmean(top10),
        "n": len(merged),
    }


def build_report(directory: Path, seeds: tuple[int, ...] = SEEDS) -> str:
    novelty = {s: load_novelty(s, directory) for s in seeds}
    diags = {s: load_diagnostics(s, directory) for s in seeds}

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Evans–Shi context novelty — LR-epoch-anneal seed comparison")
    lines.append("=" * 72)
    lines.append(f"Directory: {directory.resolve()}")
    lines.append(f"Seeds: {list(seeds)}")
    lines.append("Config: boundary=copy  gradient_clip=none")
    lines.append("")

    # ---- 1. Convergence summary ----
    lines.append("1. CONVERGENCE SUMMARY")
    lines.append("-" * 72)
    conv_rows = []
    for s in seeds:
        conv = diags[s].get("convergence", {})
        hist = conv.get("history", [])
        last = hist[-1] if hist else {}
        conv_rows.append({
            "seed": s,
            "epochs_run": conv.get("epochs_run"),
            "locked_epoch": conv.get("locked_epoch"),
            "restored_locked": conv.get("restored_locked_checkpoint"),
            "stopped_early": conv.get("stopped_early"),
            "converged": conv.get("converged"),
            "final_theta_medΔ_stop": last.get(
                "theta_rel_median_stop", last.get("theta_rel_median")
            ),
            "final_theta_maxΔ_stop": last.get(
                "theta_rel_max_stop", last.get("theta_rel_max")
            ),
            "final_wSpearman_stop": last.get(
                "novelty_spearman_weighted_stop", last.get("novelty_spearman_weighted")
            ),
            "final_minSpearman_stop": last.get(
                "novelty_spearman_min_yearly_stop", last.get("novelty_spearman_min_yearly")
            ),
        })
    lines.append(pd.DataFrame(conv_rows).to_string(index=False))
    lines.append("")
    for s in seeds:
        hist = diags[s].get("convergence", {}).get("history", [])
        if not hist:
            lines.append(f"seed{s}: no convergence history")
            continue
        lines.append(f"seed{s} epoch trajectory:")
        cols = [c for c in [
            "epoch",
            "theta_rel_median_stop", "theta_rel_max_stop",
            "novelty_spearman_weighted_stop", "novelty_spearman_min_yearly_stop",
            "theta_ok", "ranks_ok", "criteria_ok", "consecutive_ok",
            "is_locked_checkpoint", "converged",
        ] if c in hist[0]]
        if not cols:
            cols = [c for c in [
                "epoch", "val_ll_per_paper", "val_rel_change",
                "theta_rel_median", "theta_rel_max",
                "novelty_spearman_weighted", "novelty_spearman_min_yearly",
                "criteria_ok", "consecutive_ok", "converged",
            ] if c in hist[0]]
        # backward-compat with older keys
        if "val_ll_per_paper" not in hist[0] and "val_ll" in hist[0]:
            for h in hist:
                h["val_ll_per_paper"] = h.get("val_ll")
            cols = [c for c in [
                "epoch", "val_ll_per_paper", "val_rel_change",
                "theta_rel_change", "novelty_spearman", "converged",
            ] if c in hist[0]]
        lines.append(pd.DataFrame(hist)[cols].to_string(index=False))
        lines.append("")

    # ---- 2. Seed-pair novelty comparison ----
    lines.append("2. SEED-PAIR NOVELTY COMPARISON")
    lines.append("-" * 72)
    lines.append(f"Score column: {SCORE_COL}")
    lines.append("")

    pair_summaries = {}
    for a, b in itertools.combinations(seeds, 2):
        label = f"seed{a} vs seed{b}"
        stats = pair_novelty_stats(novelty[a], novelty[b])
        pair_summaries[(a, b)] = stats
        lines.append(label)
        lines.append(stats["per_year"].to_string(index=False))
        lines.append(
            f"Pooled Spearman: {fmt(stats['pooled_spearman'])} | "
            f"MAE(pct): {fmt(stats['mae_pct'])} | "
            f"top1% overlap: {fmt(stats['top1_overlap'])} | "
            f"top5%: {fmt(stats['top5_overlap'])} | "
            f"top10%: {fmt(stats['top10_overlap'])} | n={stats['n']}"
        )
        lines.append("")

    # ---- 3. Forward AUC ----
    lines.append("3. ANNUAL FORWARD AUC")
    lines.append("-" * 72)
    years_auc = sorted({
        y for s in seeds for y in diags[s].get("forward_auc", {}).keys()
    })
    auc_rows = []
    for year in years_auc:
        row = {"year": year}
        for s in seeds:
            fa = diags[s].get("forward_auc", {}).get(year, {})
            row[f"seed{s}_mean"] = fa.get("mean", np.nan)
            row[f"seed{s}_std"] = fa.get("std", np.nan)
        auc_rows.append(row)
    auc_df = pd.DataFrame(auc_rows)
    if len(auc_df):
        lines.append(auc_df.to_string(index=False))
        lines.append("")
        for s in seeds:
            lines.append(
                f"Mean AUC across years [seed{s}]: {fmt(auc_df[f'seed{s}_mean'].mean())}"
            )
    else:
        lines.append("(no forward AUC entries found)")
    lines.append("")

    # ---- 4. Pair stop / val / theta snapshot ----
    lines.append("4. EPOCH STOPPED / LOCKED CHECKPOINT / FINAL THETA CHANGE")
    lines.append("-" * 72)
    snap_rows = []
    for s in seeds:
        conv = diags[s].get("convergence", {})
        last = (conv.get("history") or [{}])[-1]
        snap_rows.append({
            "seed": s,
            "epoch_stopped": conv.get("epochs_run"),
            "locked_epoch": conv.get("locked_epoch"),
            "converged": conv.get("converged"),
            "final_theta_medΔ": last.get(
                "theta_rel_median_stop", last.get("theta_rel_median")
            ),
            "final_theta_maxΔ": last.get(
                "theta_rel_max_stop", last.get("theta_rel_max")
            ),
            "final_wSpearman": last.get(
                "novelty_spearman_weighted_stop",
                last.get("novelty_spearman_weighted"),
            ),
            "final_minSpearman": last.get(
                "novelty_spearman_min_yearly_stop",
                last.get("novelty_spearman_min_yearly"),
            ),
        })
    lines.append(pd.DataFrame(snap_rows).to_string(index=False))
    lines.append("")

    # ---- 5. Interpretation ----
    lines.append("5. INTERPRETATION")
    lines.append("-" * 72)
    converged_flags = [
        bool(diags[s].get("convergence", {}).get("converged")) for s in seeds
    ]
    all_converged = all(converged_flags) if converged_flags else False
    pooled_vals = [
        st["pooled_spearman"] for st in pair_summaries.values()
        if st["pooled_spearman"] == st["pooled_spearman"]
    ]
    min_pooled = float(np.min(pooled_vals)) if pooled_vals else float("nan")
    mean_top1 = float(np.mean([
        st["top1_overlap"] for st in pair_summaries.values()
        if st["top1_overlap"] == st["top1_overlap"]
    ])) if pair_summaries else float("nan")

    if len(auc_df):
        auc_means = {s: float(auc_df[f"seed{s}_mean"].mean()) for s in seeds}
        auc_spread = float(max(auc_means.values()) - min(auc_means.values()))
    else:
        auc_means, auc_spread = {}, float("nan")

    ranks_stable = (not np.isnan(min_pooled)) and (min_pooled >= 0.95)
    auc_stable = (not np.isnan(auc_spread)) and (auc_spread <= 0.01)

    lines.append(
        f"All seeds converged under rank-stability criteria: "
        f"{'YES' if all_converged else 'NO'} {dict(zip(seeds, converged_flags))}"
    )
    lines.append(
        f"Cross-seed novelty ranks similar (min pooled Spearman≥0.95): "
        f"{'YES' if ranks_stable else 'NO'} (min={fmt(min_pooled)})"
    )
    for (a, b), st in pair_summaries.items():
        lines.append(
            f"  seed{a} vs seed{b}: Spearman={fmt(st['pooled_spearman'])}, "
            f"MAE={fmt(st['mae_pct'])}, top1%={fmt(st['top1_overlap'])}"
        )
    lines.append(
        f"Mean top-1% overlap across pairs: {fmt(mean_top1)}"
    )
    lines.append(
        f"Forward AUC similar across seeds: "
        f"{'YES' if auc_stable else 'NO'} (spread={fmt(auc_spread)})"
    )
    lines.append("")
    if all_converged and ranks_stable and auc_stable:
        lines.append(
            "RECOMMENDATION: Rank-stability-converged context model is reproducible and "
            "yields similar novelty rankings across seeds 42/43/44."
        )
    elif ranks_stable and auc_stable:
        lines.append(
            "RECOMMENDATION: Final novelty rankings are similar across seeds, but "
            "not all seeds met early-stop criteria. Inspect epoch trajectories."
        )
    else:
        lines.append(
            "RECOMMENDATION: Investigate seed sensitivity / non-convergence for "
            "LR-epoch-anneal context novelty."
        )
    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Compare Evans–Shi context LR-epoch-anneal runs across seeds"
    )
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument(
        "--out",
        default=str(DEFAULT_DIR / "comparison_context_seed_copy_report.txt"),
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = ap.parse_args()

    directory = Path(args.dir)
    report = build_report(directory, tuple(args.seeds))
    out_path = Path(args.out)
    out_path.write_text(report)
    print(report)
    print(f"\n→ Wrote {out_path}")


if __name__ == "__main__":
    main()
