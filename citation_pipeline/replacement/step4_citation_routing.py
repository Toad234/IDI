#!/usr/bin/env python3
"""
Step 4 (replacement/): dual citation-routing analyses.

Analysis 1 — raw later-paper F/B/A routing + disruption D
Analysis 2 — MeSH-aware semantic dimension + weighted sensitivity

Writes only under citation_pipeline/replacement/output/.
Does not modify parent citation_pipeline files.

Usage:
  python step4_citation_routing.py
  python step4_citation_routing.py --analysis2-only
  python step4_citation_routing.py --seed 42 --skip-tests
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
PARENT = os.path.dirname(THIS_DIR)
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

from analysis1_raw_routing import load_checkpoint, run_analysis1  # noqa: E402
from analysis2_mesh_routing import run_analysis2  # noqa: E402
from routing_indexes import OUTPUT_DIR, RNG_SEED, load_corpus_indexes  # noqa: E402
from test_synthetic_routing import run_all_tests  # noqa: E402


def _load_paper_level_for_meta(path: str):
    """Optional: not required for Analysis 2 core; checkpoint holds groups."""
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Citation-routing dual analysis")
    ap.add_argument(
        "--analysis2-only",
        action="store_true",
        help="Skip Analysis 1; load checkpoint + paper-level from output/",
    )
    ap.add_argument("--seed", type=int, default=RNG_SEED)
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--out-dir", default=OUTPUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    total_t0 = time.time()

    print("=" * 70)
    print("Citation-routing dual analysis (replacement/)")
    print("=" * 70)

    if not args.skip_tests:
        print("\nRunning synthetic tests ...")
        run_all_tests()

    print("\nLoading corpus indexes ...")
    t_load = time.time()
    idx = load_corpus_indexes()
    print(
        f"  papers={idx.n_papers:,} edges={idx.n_edges:,} "
        f"years={idx.y_min}–{idx.y_max} ({time.time() - t_load:.1f}s)"
    )

    a1_result = None
    a2_result = None

    if args.analysis2_only:
        ckpt = os.path.join(args.out_dir, "analysis1_routing_checkpoint.npz")
        paper_csv = os.path.join(args.out_dir, "citation_routing_paper_level.csv")
        if not os.path.isfile(ckpt):
            raise SystemExit(
                f"--analysis2-only requires {ckpt}. Run Analysis 1 first."
            )
        print(f"\nLoading Analysis 1 checkpoint: {ckpt}")
        routing_events = load_checkpoint(ckpt)
        paper_rows = _load_paper_level_for_meta(paper_csv)
        a1_result = {
            "runtime_s": 0.0,
            "n_eligible": len(routing_events),
            "n_defined": sum(1 for e in routing_events.values() if e["n_t"] > 0),
            "routing_events": routing_events,
            "files": [ckpt, paper_csv],
        }
    else:
        a1_result = run_analysis1(idx, out_dir=args.out_dir)
        routing_events = a1_result["routing_events"]

    a2_result = run_analysis2(
        idx,
        routing_events=routing_events,
        paper_level_rows=None,
        out_dir=args.out_dir,
        seed=args.seed,
    )

    total_rt = time.time() - total_t0
    corr = a2_result.get("corr_stats", {})

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Eligible focals (Analysis 1):     {a1_result['n_eligible']:,}")
    print(f"Defined raw scores (N_T>0):       {a1_result['n_defined']:,}")
    print(f"Defined semantic scores (W_T>0):  {a2_result['n_sem_defined']:,}")
    print(
        f"MeSH coverage (term docs / field): "
        f"{a2_result['n_term_docs']:,} / {idx.n_papers:,}"
    )
    print(
        f"Raw–semantic Pearson P_F:         {corr.get('pearson_p_f', float('nan')):.4f}"
    )
    print(
        f"Raw–semantic Spearman P_F:        {corr.get('spearman_p_f', float('nan')):.4f}"
    )
    print(f"Analysis 1 runtime:               {a1_result['runtime_s']:.1f}s")
    print(f"Analysis 2 runtime:               {a2_result['runtime_s']:.1f}s")
    print(f"Total runtime:                    {total_rt:.1f}s")
    print("\nFiles created:")
    seen = set()
    for f in list(a1_result.get("files", [])) + list(a2_result.get("files", [])):
        if f and f not in seen:
            print(f"  {f}")
            seen.add(f)
    print("=" * 70)


if __name__ == "__main__":
    main()
