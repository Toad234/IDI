#!/usr/bin/env python3
"""
Integrate Evans & Shi context/content novelty with citation-pipeline metrics.

Top-normalizes each metric (value / column max) so every pillar is on [0, 1] with
equal weight in the composite score (unweighted mean of normalized pillars).

Defaults target the 317,779 PMID standardized cohort (Evans & Shi exports).
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DEFAULT_CONTEXT = os.path.join(
    PROJECT_ROOT, "ESI", "Current", "results", "context_novelty_evans_shi.csv"
)
DEFAULT_CONTENT = os.path.join(
    PROJECT_ROOT, "ESI", "Current", "results", "content_novelty_evans_shi.csv"
)
DEFAULT_RELEVANCE = os.path.join(
    SCRIPT_DIR, "output", "citation_relevance_evans_shi.csv"
)
DEFAULT_REPLACEMENT = os.path.join(
    SCRIPT_DIR, "output", "replacement_summary_evans_shi.csv"
)
DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "output")

# Raw columns pulled into the integrated table (before _norm)
NOVELTY_COLS = ("context_novelty", "content_novelty")
CITATION_COLS = (
    "total_citations_in_corpus",
    "persistence_fraction",
    "citations_last_5_years",
)
REPLACEMENT_COL = "replacement_score_full_depth1"

PILLAR_RAW = (
    "context_novelty",
    "content_novelty",
    "total_citations_in_corpus",
    "persistence_fraction",
    "replacement_score_full_depth1",
)


def top_normalize(series: pd.Series) -> pd.Series:
    """Scale to [0, 1] by dividing by the finite maximum (0 if max is 0)."""
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    mx = s.max()
    if mx <= 0 or not np.isfinite(mx):
        return s * 0.0
    return s / mx


def load_novelty(path: str, value_col: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"pmid": str})
    df["pmid"] = df["pmid"].astype(str)
    keep = ["pmid", "year", value_col]
    extra = [c for c in df.columns if c.startswith("num_")]
    keep.extend(extra)
    return df[keep].rename(columns={"year": "publication_year"})


def main() -> None:
    ap = argparse.ArgumentParser(description="Integrated novelty + citation analysis")
    ap.add_argument("--context", default=DEFAULT_CONTEXT)
    ap.add_argument("--content", default=DEFAULT_CONTENT)
    ap.add_argument("--relevance", default=DEFAULT_RELEVANCE)
    ap.add_argument("--replacement", default=DEFAULT_REPLACEMENT)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    for p in (args.context, args.content, args.relevance, args.replacement):
        if not os.path.isfile(p):
            raise SystemExit(f"Missing input: {p}")

    ctx = load_novelty(args.context, "context_novelty")
    cnt = load_novelty(args.content, "content_novelty")
    rel = pd.read_csv(args.relevance, dtype={"pmid": str})
    rel["pmid"] = rel["pmid"].astype(str)
    rep = pd.read_csv(args.replacement, dtype={"pmid": str})
    rep["pmid"] = rep["pmid"].astype(str)

    rel_cols = ["pmid"] + [c for c in CITATION_COLS if c in rel.columns]
    rep_cols = ["pmid", REPLACEMENT_COL] if REPLACEMENT_COL in rep.columns else ["pmid"]

    cnt_drop = cnt.drop(columns=["publication_year"], errors="ignore")
    df = ctx.merge(cnt_drop, on="pmid", how="inner")

    df = df.merge(rel[rel_cols], on="pmid", how="left")
    df = df.merge(rep[rep_cols], on="pmid", how="left")

    for col in PILLAR_RAW:
        if col not in df.columns:
            df[col] = np.nan

    for col in PILLAR_RAW:
        norm_col = f"{col}_norm"
        df[norm_col] = top_normalize(df[col])

    norm_cols = [f"{c}_norm" for c in PILLAR_RAW]
    df["composite_equal_weight"] = df[norm_cols].mean(axis=1)

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "integrated_evans_shi_analysis.csv")
    df.to_csv(out_csv, index=False)

    # ── Summary report ──
    lines: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.extend(
        [
            "=" * 72,
            "INTEGRATED ANALYSIS — CONTEXT, CONTENT, CITATION (317k cohort)",
            f"Generated: {ts}",
            "=" * 72,
            "",
            f"Rows (inner novelty join): {len(ctx):,} context, {len(cnt):,} content",
            f"Integrated table rows:     {len(df):,}",
            "",
            "Top normalization: each pillar divided by its column maximum (equal weight",
            "in composite_equal_weight = mean of pillar *_norm columns).",
            "",
            "── Pillar maxima (raw, used for top-normalize) ──",
        ]
    )
    for col in PILLAR_RAW:
        s = pd.to_numeric(df[col], errors="coerce")
        valid = s.notna().sum()
        lines.append(
            f"  {col:40s}  max={s.max():.6g}  "
            f"mean={s.mean():.6g}  non-null={valid:,}"
        )

    lines.extend(["", "── Normalized pillar means (should be << 1 except spread) ──"])
    for col in norm_cols:
        lines.append(f"  {col:40s}  mean={df[col].mean():.4f}")

    lines.extend(
        [
            "",
            f"Composite equal-weight: mean={df['composite_equal_weight'].mean():.4f}  "
            f"max={df['composite_equal_weight'].max():.4f}",
            "",
            "── Coverage flags ──",
            f"  Has ≥1 in-corpus citation: "
            f"{(df['total_citations_in_corpus'] > 0).sum():,}  "
            f"({100 * (df['total_citations_in_corpus'] > 0).mean():.1f}%)",
            f"  Has replacement depth-1 score: "
            f"{df[REPLACEMENT_COL].notna().sum():,}  "
            f"({100 * df[REPLACEMENT_COL].notna().mean():.1f}%)",
            "",
            "── Top 25 by composite_equal_weight ──",
            "  rank  pmid       year  composite  ctx_n  cnt_n  cit_n  pers_n  repl_n",
        ]
    )

    show = df.nlargest(25, "composite_equal_weight")
    for rank, (_, r) in enumerate(show.iterrows(), start=1):
        yr = r.get("publication_year", "")
        lines.append(
            f"  {rank:4d}  {r['pmid']:<10}  {yr!s:<4}  "
            f"{r['composite_equal_weight']:.4f}  "
            f"{r['context_novelty_norm']:.3f}  {r['content_novelty_norm']:.3f}  "
            f"{r['total_citations_in_corpus_norm']:.3f}  "
            f"{r['persistence_fraction_norm']:.3f}  "
            f"{r['replacement_score_full_depth1_norm']:.3f}"
        )

    lines.extend(["", "── Pearson correlation (raw pillars) ──"])
    raw = df[list(PILLAR_RAW)].apply(pd.to_numeric, errors="coerce")
    corr = raw.corr(numeric_only=True)
    for i, a in enumerate(PILLAR_RAW):
        parts = [f"  {a:32s}"]
        for b in PILLAR_RAW:
            v = corr.loc[a, b]
            parts.append(f"{v:7.3f}" if np.isfinite(v) else "    nan")
        lines.append("".join(parts))

    lines.append("")
    lines.append(f"Wrote {out_csv}")
    lines.append("=" * 72)

    report = "\n".join(lines)
    out_txt = os.path.join(args.out_dir, "integrated_evans_shi_summary.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    print(report)
    print(f"\nWrote {out_txt}")


if __name__ == "__main__":
    main()
