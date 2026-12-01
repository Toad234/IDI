#!/usr/bin/env python
"""
Compare context novelty across seeds 42–51.

Loads:
  seeds 42–44 from ../5-lr-comparion-converge/
  seeds 45–51 from this folder (6-more_seeds/)

Reports:
  1. Convergence summary (all seeds)
  2. Pairwise pooled Spearman / top-1% (compact table; not full per-year dump)
  3. Random 5-vs-5 ensemble partitions: sample disjoint groups of 5 seeds,
     average within-year percentiles within each group, Spearman between groups
  4. Full 10-seed ensemble leave-one-out vs held-out seed
  5. Forward AUC summary
"""

from __future__ import annotations

import argparse
import itertools
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TRAIN_SEEDS = (45, 46, 47, 48, 49, 50, 51)
ALL_SEEDS = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)
LEGACY_SEEDS = (42, 43, 44)
RUN_TAG = "copy_lr_rank_converge"
MERGE_KEYS = ["pmid", "year"]
SCORE_COL = "context_novelty_faithful_pct"
RAW_COL = "context_novelty_raw"
DEFAULT_DIR = Path(__file__).resolve().parent
LEGACY_DIR = DEFAULT_DIR.parent / "5-lr-comparion-converge"


def seed_label(seed: int) -> str:
    return f"{RUN_TAG}_seed{seed}"


def seed_dir(seed: int, primary: Path, legacy: Path) -> Path:
    if seed in LEGACY_SEEDS:
        return legacy
    return primary


def load_novelty(seed: int, primary: Path, legacy: Path) -> pd.DataFrame:
    directory = seed_dir(seed, primary, legacy)
    path = directory / f"context_novelty_evans_shi_{seed_label(seed)}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing novelty CSV: {path}")
    usecols = MERGE_KEYS + [SCORE_COL]
    # raw optional (for top-k)
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if RAW_COL in header:
        usecols = usecols + [RAW_COL]
    df = pd.read_csv(path, usecols=usecols)
    return df


def load_diagnostics(seed: int, primary: Path, legacy: Path) -> dict:
    directory = seed_dir(seed, primary, legacy)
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


def top_pct_overlap(merged: pd.DataFrame, col_a: str, col_b: str, pct: float) -> float:
    overs, weights = [], []
    for _, g in merged.groupby("year"):
        n = len(g)
        if n == 0:
            continue
        k = max(1, int(round(n * pct)))
        a = set(g.nlargest(k, col_a)["pmid"].astype(str))
        b = set(g.nlargest(k, col_b)["pmid"].astype(str))
        overs.append(len(a & b) / k)
        weights.append(n)
    if not overs:
        return float("nan")
    return float(np.average(overs, weights=weights))


def pair_pooled(left: pd.DataFrame, right: pd.DataFrame) -> dict:
    merged = left.merge(right, on=MERGE_KEYS, suffixes=("_a", "_b"), how="inner")
    if len(merged) < 3:
        return {
            "pooled_spearman": float("nan"),
            "mae_pct": float("nan"),
            "top1_overlap": float("nan"),
            "n": len(merged),
        }
    rho, _ = spearmanr(merged[f"{SCORE_COL}_a"], merged[f"{SCORE_COL}_b"])
    return {
        "pooled_spearman": float(rho) if rho == rho else float("nan"),
        "mae_pct": float(np.mean(np.abs(merged[f"{SCORE_COL}_a"] - merged[f"{SCORE_COL}_b"]))),
        "top1_overlap": top_pct_overlap(merged, f"{SCORE_COL}_a", f"{SCORE_COL}_b", 0.01),
        "n": len(merged),
    }


def build_wide(novelty: dict[int, pd.DataFrame], seeds: tuple[int, ...]) -> pd.DataFrame:
    """One row per paper; columns p{seed} = within-year faithful pct; optional f{seed}."""
    m = None
    for s in seeds:
        df = novelty[s][MERGE_KEYS + [SCORE_COL]].copy()
        df = df.rename(columns={SCORE_COL: f"p{s}"})
        if RAW_COL in novelty[s].columns:
            df[f"f{s}"] = novelty[s][RAW_COL].to_numpy()
        m = df if m is None else m.merge(df, on=MERGE_KEYS, how="inner")
    return m


def ensemble_cols(m: pd.DataFrame, seeds: list[int], prefix: str = "p") -> pd.Series:
    return m[[f"{prefix}{s}" for s in seeds]].mean(axis=1)


def random_5v5_partitions(
    m: pd.DataFrame,
    seeds: tuple[int, ...],
    n_draws: int,
    rng: random.Random,
    ks: tuple[int, ...] = (10, 25, 50, 100, 1000),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random disjoint 5-vs-5 splits; corpus Spearman + top-k raw Spearman."""
    if len(seeds) != 10:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    top_rows = []
    for draw in range(1, n_draws + 1):
        shuffled = list(seeds)
        rng.shuffle(shuffled)
        g1, g2 = shuffled[:5], shuffled[5:]
        e1 = ensemble_cols(m, g1, "p")
        e2 = ensemble_cols(m, g2, "p")
        rho, _ = spearmanr(e1, e2)
        rows.append({
            "draw": draw,
            "group_a": ",".join(str(s) for s in sorted(g1)),
            "group_b": ",".join(str(s) for s in sorted(g2)),
            "spearman_pct": float(rho) if rho == rho else float("nan"),
        })
        # top-k on raw ensembles if available
        if all(f"f{s}" in m.columns for s in seeds):
            f1 = ensemble_cols(m, g1, "f")
            f2 = ensemble_cols(m, g2, "f")
            tmp = m[MERGE_KEYS].copy()
            tmp["e1"] = f1
            tmp["e2"] = f2
            for k in ks:
                sub = tmp.nlargest(k, "e1")
                rk, _ = spearmanr(sub["e1"], sub["e2"])
                top_rows.append({
                    "draw": draw,
                    "k": k,
                    "spearman_raw_topk": float(rk) if rk == rk else float("nan"),
                })
    return pd.DataFrame(rows), pd.DataFrame(top_rows)


def build_report(
    primary: Path,
    legacy: Path,
    seeds: tuple[int, ...] = ALL_SEEDS,
    n_draws: int = 20,
    rng_seed: int = 0,
) -> str:
    novelty = {s: load_novelty(s, primary, legacy) for s in seeds}
    diags = {s: load_diagnostics(s, primary, legacy) for s in seeds}
    m = build_wide(novelty, seeds)
    rng = random.Random(rng_seed)

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("Evans–Shi context novelty — seeds 42–51 ensemble comparison")
    lines.append("=" * 72)
    lines.append(f"Primary dir (45–51): {primary.resolve()}")
    lines.append(f"Legacy dir  (42–44): {legacy.resolve()}")
    lines.append(f"Seeds: {list(seeds)}")
    lines.append("Config: boundary=copy  gradient_clip=none")
    lines.append("")

    # ---- 1. Convergence ----
    lines.append("1. CONVERGENCE SUMMARY")
    lines.append("-" * 72)
    conv_rows = []
    for s in seeds:
        conv = diags[s].get("convergence", {})
        hist = conv.get("history", [])
        last = hist[-1] if hist else {}
        conv_rows.append({
            "seed": s,
            "src": "legacy5" if s in LEGACY_SEEDS else "folder6",
            "epochs_run": conv.get("epochs_run"),
            "locked_epoch": conv.get("locked_epoch"),
            "stopped_early": conv.get("stopped_early"),
            "converged": conv.get("converged"),
            "final_wSpearman_stop": last.get(
                "novelty_spearman_weighted_stop", last.get("novelty_spearman_weighted")
            ),
            "final_minSpearman_stop": last.get(
                "novelty_spearman_min_yearly_stop", last.get("novelty_spearman_min_yearly")
            ),
        })
    lines.append(pd.DataFrame(conv_rows).to_string(index=False))
    lines.append("")

    # ---- 2. Pairwise compact ----
    lines.append("2. PAIRWISE POOLED COMPARISON (faithful_pct)")
    lines.append("-" * 72)
    pair_rows = []
    for a, b in itertools.combinations(seeds, 2):
        st = pair_pooled(novelty[a], novelty[b])
        pair_rows.append({
            "a": a, "b": b,
            "spearman": st["pooled_spearman"],
            "mae_pct": st["mae_pct"],
            "top1_overlap": st["top1_overlap"],
        })
    pair_df = pd.DataFrame(pair_rows)
    lines.append(
        f"n_pairs={len(pair_df)}  "
        f"mean_Spearman={fmt(pair_df['spearman'].mean())}  "
        f"min={fmt(pair_df['spearman'].min())}  "
        f"max={fmt(pair_df['spearman'].max())}  "
        f"mean_top1%={fmt(pair_df['top1_overlap'].mean())}"
    )
    lines.append("")
    lines.append(pair_df.to_string(index=False))
    lines.append("")

    # ---- 3. Random 5-vs-5 ensembles ----
    lines.append("3. RANDOM 5-vs-5 ENSEMBLE PARTITIONS")
    lines.append("-" * 72)
    lines.append(
        f"Each draw: shuffle seeds 42–51, split into two groups of 5, "
        f"average {SCORE_COL} within group, Spearman between group ensembles."
    )
    lines.append(f"n_draws={n_draws}  rng_seed={rng_seed}")
    lines.append("")
    part_df, top_df = random_5v5_partitions(m, seeds, n_draws, rng)
    if len(part_df) == 0:
        lines.append("(skipped — need exactly 10 seeds for 5-vs-5 partitions)")
        lines.append("")
        mean_5v5 = float("nan")
    else:
        lines.append(part_df.to_string(index=False))
        lines.append("")
        mean_5v5 = float(part_df["spearman_pct"].mean())
        lines.append(
            f"5-vs-5 corpus Spearman: mean={fmt(mean_5v5)}  "
            f"min={fmt(part_df['spearman_pct'].min())}  "
            f"max={fmt(part_df['spearman_pct'].max())}  "
            f"std={fmt(part_df['spearman_pct'].std())}"
        )
        lines.append("")
        if len(top_df):
            lines.append(
                "Top-k Spearman on RAW novelty "
                "(ensemble of group A top-k vs group B):"
            )
            summ = (
                top_df.groupby("k")["spearman_raw_topk"]
                .agg(["mean", "min", "max", "std"])
                .reset_index()
            )
            lines.append(summ.to_string(index=False))
            lines.append("")

    # ---- 4. Full ensemble LOO ----
    lines.append(f"4. FULL {len(seeds)}-SEED ENSEMBLE LEAVE-ONE-OUT")
    lines.append("-" * 72)
    loo = []
    for hold in seeds:
        others = [s for s in seeds if s != hold]
        ens = ensemble_cols(m, others, "p")
        rho, _ = spearmanr(ens, m[f"p{hold}"])
        loo.append({
            "held_out": hold,
            "spearman_vs_ens": float(rho) if rho == rho else float("nan"),
        })
    loo_df = pd.DataFrame(loo)
    lines.append(loo_df.to_string(index=False))
    mean_loo = float(loo_df["spearman_vs_ens"].mean())
    lines.append(
        f"mean LOO Spearman (ens of {len(seeds)-1} vs held-out): {fmt(mean_loo)}"
    )
    lines.append("")

    # ---- 5. Forward AUC ----
    lines.append("5. FORWARD AUC (mean across years)")
    lines.append("-" * 72)
    auc_means = {}
    for s in seeds:
        fa = diags[s].get("forward_auc", {})
        if not fa:
            auc_means[s] = float("nan")
            continue
        vals = [v.get("mean", np.nan) for v in fa.values()]
        auc_means[s] = float(np.nanmean(vals))
    auc_df = pd.DataFrame([{"seed": s, "mean_auc": auc_means[s]} for s in seeds])
    lines.append(auc_df.to_string(index=False))
    finite = [v for v in auc_means.values() if v == v]
    if finite:
        lines.append(
            f"AUC spread (max-min): {fmt(max(finite) - min(finite))}"
        )
    lines.append("")

    # ---- 6. Interpretation ----
    lines.append("6. INTERPRETATION")
    lines.append("-" * 72)
    mean_1v1 = float(pair_df["spearman"].mean())
    lines.append(f"Mean single-seed vs single-seed Spearman: {fmt(mean_1v1)}")
    lines.append(f"Mean random 5-vs-5 ensemble Spearman:     {fmt(mean_5v5)}")
    lines.append(
        f"Mean {len(seeds)-1}-seed ensemble vs held-out:     {fmt(mean_loo)}"
    )
    lines.append("")
    if mean_5v5 == mean_5v5 and mean_5v5 > mean_1v1 + 0.02:
        lines.append(
            "RECOMMENDATION: Ensemble of 5 seeds is materially more stable than "
            "single-seed ranks. Prefer the 10-seed (or 5-seed) mean percentile as "
            "the published context novelty score."
        )
    else:
        lines.append(
            "RECOMMENDATION: Ensembles help only modestly here; inspect top-k "
            "tables and consider size-adjusted novelty in addition to ensembling."
        )
    lines.append("")
    lines.append("=" * 72)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(
        description="Compare context novelty seeds 42–51 with random 5-vs-5 ensembles"
    )
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="Folder with seeds 45–51")
    ap.add_argument(
        "--legacy-dir",
        default=str(LEGACY_DIR),
        help="Folder with seeds 42–44 (default: ../5-lr-comparion-converge)",
    )
    ap.add_argument(
        "--out",
        default=str(DEFAULT_DIR / "comparison_context_seeds_42_51_report.txt"),
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=list(ALL_SEEDS))
    ap.add_argument("--n-draws", type=int, default=20, help="Random 5-vs-5 partitions")
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args()

    seeds = tuple(args.seeds)
    if len(seeds) != 10:
        print(
            f"WARNING: 5-vs-5 partition logic expects 10 seeds; got {len(seeds)}. "
            "Partition section requires exactly 10."
        )

    report = build_report(
        Path(args.dir),
        Path(args.legacy_dir),
        seeds=seeds,
        n_draws=args.n_draws,
        rng_seed=args.rng_seed,
    )
    out_path = Path(args.out)
    out_path.write_text(report)
    print(report)
    print(f"\n→ Wrote {out_path}")


if __name__ == "__main__":
    main()
