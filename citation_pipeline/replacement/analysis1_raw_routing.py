#!/usr/bin/env python3
"""Analysis 1: raw citation-routing replacement (later-paper F/B/A classification)."""

from __future__ import annotations

import csv
import os
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from routing_indexes import (
    OUTPUT_DIR,
    PRIMARY_WINDOW,
    SENSITIVITY_WINDOW,
    CorpusIndexes,
    RoutingCounts,
    ancestry_cumulative,
    ancestry_direct,
    classify_routing,
    eligibility_reason,
    followup_years,
    nan_safe_mean,
)

SUBGROUP_MIN_FOCAL = 30
SUBGROUP_MIN_EVENTS = 50
PROGRESS_EVERY = 5000


def _score_fields(rc: RoutingCounts, prefix: str = "") -> Dict[str, Any]:
    pf, pb, pa, d, r_raw = rc.proportions()
    return {
        f"{prefix}n_f": rc.n_f,
        f"{prefix}n_b": rc.n_b,
        f"{prefix}n_a": rc.n_a,
        f"{prefix}n_t": rc.n_t,
        f"{prefix}p_f": pf,
        f"{prefix}p_b": pb,
        f"{prefix}p_a": pa,
        f"{prefix}disruption_d": d,
        f"{prefix}r_raw_focal_only_pct": r_raw,
        f"{prefix}nt_ge_1": int(rc.n_t >= 1),
        f"{prefix}nt_ge_3": int(rc.n_t >= 3),
        f"{prefix}nt_ge_5": int(rc.n_t >= 5),
        f"{prefix}nt_ge_10": int(rc.n_t >= 10),
    }


def run_analysis1(
    idx: CorpusIndexes,
    out_dir: str = OUTPUT_DIR,
    progress_every: int = PROGRESS_EVERY,
) -> Dict[str, Any]:
    """
    Run Analysis 1 end-to-end and write all outputs.

    Returns diagnostics dict used by the Markdown report and Analysis 2 checkpoint.
    """
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print("\n=== Analysis 1: Raw citation-routing ===\n")

    all_pmids = sorted(idx.pmid_to_year.keys())
    n_candidate = len(all_pmids)
    exclusion_counts: Counter = Counter()
    rows: List[Dict[str, Any]] = []
    # For depth/window sensitivity aggregates
    sens_depth3: List[RoutingCounts] = []
    sens_5yr: List[RoutingCounts] = []
    n_eligible = 0
    n_defined = 0  # N_T > 0

    # Store later-paper sets for Analysis 2 checkpoint (eligible focals only)
    routing_events: Dict[str, Dict[str, Any]] = {}

    for i, pmid in enumerate(all_pmids):
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  scanned {i + 1:,}/{n_candidate:,} papers ...")

        reason = eligibility_reason(pmid, idx, PRIMARY_WINDOW)
        t_i = idx.pmid_to_year.get(pmid)
        anc1 = ancestry_direct(pmid, idx.fwd) if pmid in idx.fwd else set()
        anc_cum = ancestry_cumulative(pmid, idx.fwd, max_depth=3) if anc1 else {}
        anc3 = anc_cum.get(3, set()) if anc_cum else set()

        base = {
            "pmid": pmid,
            "publication_year": t_i if t_i is not None else "",
            "country": idx.country.get(pmid, ""),
            "journal": idx.journal.get(pmid, ""),
            "article_title": idx.title.get(pmid, ""),
            "content_novelty_faithful_pct": idx.content_pct.get(pmid, float("nan")),
            "context_novelty_faithful_pct": idx.context_pct.get(pmid, float("nan")),
            "n_direct_ancestors": len(anc1),
            "n_depth1to3_ancestors": len(anc3),
            "followup_start_year": (t_i + 1) if t_i is not None else "",
            "followup_end_year": (t_i + PRIMARY_WINDOW) if t_i is not None else "",
            "complete_followup_3yr": 0,
            "eligible": 0,
            "exclusion_reason": reason or "",
        }

        if reason is not None:
            exclusion_counts[reason] += 1
            # Still write a row for transparency (scores empty / zero counts)
            base.update(_score_fields(RoutingCounts()))
            # Clear proportions to NaN for ineligible
            for k in ("p_f", "p_b", "p_a", "disruption_d", "r_raw_focal_only_pct"):
                base[k] = float("nan")
            base["n_f"] = base["n_b"] = base["n_a"] = base["n_t"] = 0
            # sensitivity placeholders
            for pref in ("d3_", "y5_"):
                base.update(_score_fields(RoutingCounts(), prefix=pref))
                for k in (
                    f"{pref}p_f",
                    f"{pref}p_b",
                    f"{pref}p_a",
                    f"{pref}disruption_d",
                    f"{pref}r_raw_focal_only_pct",
                ):
                    base[k] = float("nan")
            rows.append(base)
            continue

        assert t_i is not None
        years3 = followup_years(t_i, PRIMARY_WINDOW, idx.y_max)
        assert years3 is not None
        base["complete_followup_3yr"] = 1
        base["eligible"] = 1
        n_eligible += 1
        exclusion_counts["eligible"] += 1

        rc = classify_routing(pmid, anc1, years3, idx.pmid_to_year, idx.rev, idx.fwd)
        base.update(_score_fields(rc))
        if rc.n_t > 0:
            n_defined += 1

        # Depth 1–3 sensitivity (same 3yr window)
        rc_d3 = classify_routing(pmid, anc3, years3, idx.pmid_to_year, idx.rev, idx.fwd)
        base.update(_score_fields(rc_d3, prefix="d3_"))
        sens_depth3.append(rc_d3)

        # 5-year sensitivity when complete
        years5 = followup_years(t_i, SENSITIVITY_WINDOW, idx.y_max)
        if years5 is not None:
            rc5 = classify_routing(pmid, anc1, years5, idx.pmid_to_year, idx.rev, idx.fwd)
            base["complete_followup_5yr"] = 1
        else:
            rc5 = RoutingCounts()
            base["complete_followup_5yr"] = 0
        base.update(_score_fields(rc5, prefix="y5_"))
        if years5 is not None:
            sens_5yr.append(rc5)
            for k in (
                "y5_p_f",
                "y5_p_b",
                "y5_p_a",
                "y5_disruption_d",
                "y5_r_raw_focal_only_pct",
            ):
                if rc5.n_t == 0:
                    base[k] = float("nan")
        else:
            for k in (
                "y5_p_f",
                "y5_p_b",
                "y5_p_a",
                "y5_disruption_d",
                "y5_r_raw_focal_only_pct",
            ):
                base[k] = float("nan")

        rows.append(base)
        routing_events[pmid] = {
            "ancestors": anc1,
            "ancestors_d3": anc3,
            "followup_years": years3,
            "later_f": rc.later_f,
            "later_b": rc.later_b,
            "later_a": rc.later_a,
            "n_f": rc.n_f,
            "n_b": rc.n_b,
            "n_a": rc.n_a,
            "n_t": rc.n_t,
            "publication_year": t_i,
        }

    paper_path = os.path.join(out_dir, "citation_routing_paper_level.csv")
    _write_dicts_csv(paper_path, rows)
    print(f"  wrote {paper_path} ({len(rows):,} rows)")

    eligible_rows = [r for r in rows if r.get("eligible") == 1]
    by_year_path = os.path.join(out_dir, "citation_routing_by_year.csv")
    by_year = _aggregate_by_key(eligible_rows, "publication_year")
    _write_dicts_csv(by_year_path, by_year)
    print(f"  wrote {by_year_path}")

    # Subgroups
    subgroup_paths = _write_subgroups(eligible_rows, out_dir)

    coverage = _build_coverage(
        n_candidate=n_candidate,
        exclusion_counts=exclusion_counts,
        eligible_rows=eligible_rows,
        y_min=idx.y_min,
        y_max=idx.y_max,
        n_edges=idx.n_edges,
        n_papers=idx.n_papers,
    )
    cov_path = os.path.join(out_dir, "citation_routing_coverage.csv")
    _write_dicts_csv(cov_path, coverage)
    print(f"  wrote {cov_path}")

    dist_rows, dist_stats = _build_distributions(eligible_rows, sens_depth3, sens_5yr)
    dist_path = os.path.join(out_dir, "citation_routing_distributions.csv")
    _write_dicts_csv(dist_path, dist_rows)
    print(f"  wrote {dist_path}")

    # Checkpoint for Analysis 2
    ckpt_path = os.path.join(out_dir, "analysis1_routing_checkpoint.npz")
    _save_checkpoint(ckpt_path, routing_events)
    print(f"  wrote checkpoint {ckpt_path} ({len(routing_events):,} eligible focals)")

    report_path = os.path.join(out_dir, "citation_routing_analysis.md")
    write_analysis1_report(
        report_path,
        idx=idx,
        coverage=coverage,
        dist_stats=dist_stats,
        by_year=by_year,
        eligible_rows=eligible_rows,
        subgroup_paths=subgroup_paths,
        out_dir=out_dir,
        runtime_s=time.time() - t0,
    )
    print(f"  wrote {report_path}")

    files = [
        paper_path,
        by_year_path,
        cov_path,
        dist_path,
        ckpt_path,
        report_path,
        *subgroup_paths,
    ]
    elapsed = time.time() - t0
    print(f"\nAnalysis 1 done in {elapsed:.1f}s — eligible={n_eligible:,} defined_NT={n_defined:,}")

    return {
        "runtime_s": elapsed,
        "n_candidate": n_candidate,
        "n_eligible": n_eligible,
        "n_defined": n_defined,
        "exclusion_counts": dict(exclusion_counts),
        "routing_events": routing_events,
        "eligible_rows": eligible_rows,
        "files": files,
        "dist_stats": dist_stats,
        "coverage": coverage,
        "paper_path": paper_path,
        "checkpoint_path": ckpt_path,
    }


def _save_checkpoint(path: str, routing_events: Dict[str, Dict[str, Any]]) -> None:
    """Save compact checkpoint: lists of PMIDs per group (npz-free npz)."""
    focals = sorted(routing_events.keys())
    # Store as object arrays of comma-joined PMID strings for portability
    payload: Dict[str, Any] = {"focals": np.array(focals, dtype=object)}
    for key in ("later_f", "later_b", "later_a", "ancestors", "ancestors_d3"):
        payload[key] = np.array(
            [",".join(sorted(routing_events[f][key])) for f in focals],
            dtype=object,
        )
    payload["publication_year"] = np.array(
        [routing_events[f]["publication_year"] for f in focals], dtype=np.int32
    )
    payload["n_f"] = np.array([routing_events[f]["n_f"] for f in focals], dtype=np.int32)
    payload["n_b"] = np.array([routing_events[f]["n_b"] for f in focals], dtype=np.int32)
    payload["n_a"] = np.array([routing_events[f]["n_a"] for f in focals], dtype=np.int32)
    payload["n_t"] = np.array([routing_events[f]["n_t"] for f in focals], dtype=np.int32)
    np.savez_compressed(path, **payload)


def load_checkpoint(path: str) -> Dict[str, Dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    focals = list(data["focals"])
    out: Dict[str, Dict[str, Any]] = {}
    for i, f in enumerate(focals):
        def split(s: str) -> Set[str]:
            return set(s.split(",")) if s else set()

        out[str(f)] = {
            "later_f": split(str(data["later_f"][i])),
            "later_b": split(str(data["later_b"][i])),
            "later_a": split(str(data["later_a"][i])),
            "ancestors": split(str(data["ancestors"][i])),
            "ancestors_d3": split(str(data["ancestors_d3"][i])),
            "publication_year": int(data["publication_year"][i]),
            "n_f": int(data["n_f"][i]),
            "n_b": int(data["n_b"][i]),
            "n_a": int(data["n_a"][i]),
            "n_t": int(data["n_t"][i]),
        }
    return out


def _aggregate_by_key(rows: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r.get(key)].append(r)
    out = []
    for k in sorted(groups.keys(), key=lambda x: (x is None, x == "", str(x))):
        g = groups[k]
        defined = [r for r in g if r.get("n_t", 0) > 0 and r.get("p_f") == r.get("p_f")]
        sum_f = sum(int(r["n_f"]) for r in g)
        sum_b = sum(int(r["n_b"]) for r in g)
        sum_a = sum(int(r["n_a"]) for r in g)
        sum_t = sum_f + sum_b + sum_a
        row = {
            key: k,
            "n_focal": len(g),
            "n_focal_defined": len(defined),
            "sum_n_f": sum_f,
            "sum_n_b": sum_b,
            "sum_n_a": sum_a,
            "sum_n_t": sum_t,
            "mean_p_f": nan_safe_mean(r["p_f"] for r in defined),
            "mean_p_b": nan_safe_mean(r["p_b"] for r in defined),
            "mean_p_a": nan_safe_mean(r["p_a"] for r in defined),
            "mean_disruption_d": nan_safe_mean(r["disruption_d"] for r in defined),
            "pooled_p_f": (sum_f / sum_t) if sum_t else float("nan"),
            "pooled_p_b": (sum_b / sum_t) if sum_t else float("nan"),
            "pooled_p_a": (sum_a / sum_t) if sum_t else float("nan"),
            "pooled_disruption_d": ((sum_f - sum_b) / sum_t) if sum_t else float("nan"),
        }
        out.append(row)
    return out


def _write_subgroups(eligible_rows: List[Dict[str, Any]], out_dir: str) -> List[str]:
    paths: List[str] = []

    def maybe_write(name: str, key: str, rows: List[Dict[str, Any]], top_n: Optional[int] = None):
        agg = _aggregate_by_key(rows, key)
        # Filter small groups (year always kept)
        if key != "publication_year":
            agg = [
                a
                for a in agg
                if a["n_focal"] >= SUBGROUP_MIN_FOCAL and a["sum_n_t"] >= SUBGROUP_MIN_EVENTS
            ]
        if top_n is not None:
            agg = sorted(agg, key=lambda a: -a["sum_n_t"])[:top_n]
            agg = sorted(agg, key=lambda a: str(a[key]))
        if not agg:
            return
        path = os.path.join(out_dir, name)
        _write_dicts_csv(path, agg)
        paths.append(path)
        print(f"  wrote {path} ({len(agg)} groups)")

    # Country
    maybe_write("citation_routing_by_country.csv", "country", eligible_rows)
    # Journal — top by events among those meeting size thresholds
    maybe_write("citation_routing_by_journal.csv", "journal", eligible_rows, top_n=50)

    # Novelty bins (content)
    binned = []
    for r in eligible_rows:
        pct = r.get("content_novelty_faithful_pct")
        if pct != pct or pct == "" or pct is None:
            continue
        try:
            p = float(pct)
        except (TypeError, ValueError):
            continue
        if p < 25:
            b = "content_pct_0_25"
        elif p < 50:
            b = "content_pct_25_50"
        elif p < 75:
            b = "content_pct_50_75"
        else:
            b = "content_pct_75_100"
        rr = dict(r)
        rr["novelty_bin"] = b
        binned.append(rr)
    if binned:
        maybe_write("citation_routing_by_novelty_bin.csv", "novelty_bin", binned)

    return paths


def _build_coverage(
    n_candidate: int,
    exclusion_counts: Counter,
    eligible_rows: List[Dict[str, Any]],
    y_min: int,
    y_max: int,
    n_edges: int,
    n_papers: int,
) -> List[Dict[str, Any]]:
    n_elig = len(eligible_rows)
    n_nt0 = sum(1 for r in eligible_rows if int(r["n_t"]) == 0)
    n_nt1 = sum(1 for r in eligible_rows if int(r["n_t"]) >= 1)
    n_nt3 = sum(1 for r in eligible_rows if int(r["n_t"]) >= 3)
    n_nt5 = sum(1 for r in eligible_rows if int(r["n_t"]) >= 5)
    n_nt10 = sum(1 for r in eligible_rows if int(r["n_t"]) >= 10)
    rows = [
        {"metric": "n_papers_corpus", "value": n_papers},
        {"metric": "n_citation_edges", "value": n_edges},
        {"metric": "year_min", "value": y_min},
        {"metric": "year_max", "value": y_max},
        {"metric": "n_candidate_focal", "value": n_candidate},
        {"metric": "n_unknown_year", "value": exclusion_counts.get("unknown_year", 0)},
        {
            "metric": "n_incomplete_followup",
            "value": exclusion_counts.get("incomplete_followup", 0),
        },
        {
            "metric": "n_no_direct_in_corpus_refs",
            "value": exclusion_counts.get("no_direct_in_corpus_refs", 0),
        },
        {"metric": "n_eligible", "value": n_elig},
        {"metric": "n_eligible_nt_eq_0", "value": n_nt0},
        {"metric": "n_eligible_nt_ge_1", "value": n_nt1},
        {"metric": "n_eligible_nt_ge_3", "value": n_nt3},
        {"metric": "n_eligible_nt_ge_5", "value": n_nt5},
        {"metric": "n_eligible_nt_ge_10", "value": n_nt10},
    ]
    return rows


def _build_distributions(
    eligible_rows: List[Dict[str, Any]],
    sens_depth3: List[RoutingCounts],
    sens_5yr: List[RoutingCounts],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    def dist_block(name: str, vals: List[int]) -> List[Dict[str, Any]]:
        if not vals:
            return [{"metric": f"{name}_n", "value": 0}]
        a = np.array(vals, dtype=float)
        return [
            {"metric": f"{name}_n", "value": len(vals)},
            {"metric": f"{name}_mean", "value": float(a.mean())},
            {"metric": f"{name}_median", "value": float(np.median(a))},
            {"metric": f"{name}_p90", "value": float(np.percentile(a, 90))},
            {"metric": f"{name}_p99", "value": float(np.percentile(a, 99))},
            {"metric": f"{name}_max", "value": float(a.max())},
            {"metric": f"{name}_share_zero", "value": float(np.mean(a == 0))},
        ]

    nf = [int(r["n_f"]) for r in eligible_rows]
    nb = [int(r["n_b"]) for r in eligible_rows]
    na = [int(r["n_a"]) for r in eligible_rows]
    nt = [int(r["n_t"]) for r in eligible_rows]
    rows: List[Dict[str, Any]] = []
    rows += dist_block("n_f", nf)
    rows += dist_block("n_b", nb)
    rows += dist_block("n_a", na)
    rows += dist_block("n_t", nt)

    sum_f, sum_b, sum_a = sum(nf), sum(nb), sum(na)
    sum_t = sum_f + sum_b + sum_a
    pct_nb0 = float(np.mean(np.array(nb) == 0)) if nb else float("nan")
    rows.append({"metric": "event_share_f", "value": sum_f / sum_t if sum_t else float("nan")})
    rows.append({"metric": "event_share_b", "value": sum_b / sum_t if sum_t else float("nan")})
    rows.append({"metric": "event_share_a", "value": sum_a / sum_t if sum_t else float("nan")})
    rows.append({"metric": "pct_focal_nb_eq_0", "value": pct_nb0})

    # Depth-3 vs direct: mean N_A
    mean_na_d1 = float(np.mean(na)) if na else float("nan")
    mean_na_d3 = float(np.mean([c.n_a for c in sens_depth3])) if sens_depth3 else float("nan")
    mean_nt_d1 = float(np.mean(nt)) if nt else float("nan")
    mean_nt_d3 = float(np.mean([c.n_t for c in sens_depth3])) if sens_depth3 else float("nan")
    rows.append({"metric": "mean_n_a_direct", "value": mean_na_d1})
    rows.append({"metric": "mean_n_a_depth1to3", "value": mean_na_d3})
    rows.append({"metric": "mean_n_t_direct", "value": mean_nt_d1})
    rows.append({"metric": "mean_n_t_depth1to3", "value": mean_nt_d3})

    if sens_5yr:
        rows += dist_block("y5_n_t", [c.n_t for c in sens_5yr])
        sf = sum(c.n_f for c in sens_5yr)
        sb = sum(c.n_b for c in sens_5yr)
        sa = sum(c.n_a for c in sens_5yr)
        st = sf + sb + sa
        rows.append({"metric": "y5_pooled_p_f", "value": sf / st if st else float("nan")})
        rows.append({"metric": "y5_pooled_p_b", "value": sb / st if st else float("nan")})
        rows.append({"metric": "y5_pooled_p_a", "value": sa / st if st else float("nan")})
        rows.append(
            {
                "metric": "y5_pooled_disruption_d",
                "value": (sf - sb) / st if st else float("nan"),
            }
        )

    # Primary pooled
    rows.append({"metric": "pooled_p_f", "value": sum_f / sum_t if sum_t else float("nan")})
    rows.append({"metric": "pooled_p_b", "value": sum_b / sum_t if sum_t else float("nan")})
    rows.append({"metric": "pooled_p_a", "value": sum_a / sum_t if sum_t else float("nan")})
    rows.append(
        {
            "metric": "pooled_disruption_d",
            "value": (sum_f - sum_b) / sum_t if sum_t else float("nan"),
        }
    )
    defined = [r for r in eligible_rows if int(r["n_t"]) > 0]
    rows.append(
        {
            "metric": "mean_paper_p_f",
            "value": nan_safe_mean(r["p_f"] for r in defined),
        }
    )
    rows.append(
        {
            "metric": "mean_paper_disruption_d",
            "value": nan_safe_mean(r["disruption_d"] for r in defined),
        }
    )

    stats = {r["metric"]: r["value"] for r in rows}
    stats["sum_n_f"] = sum_f
    stats["sum_n_b"] = sum_b
    stats["sum_n_a"] = sum_a
    stats["sum_n_t"] = sum_t
    stats["n_eligible"] = len(eligible_rows)
    stats["n_defined"] = len(defined)
    stats["pct_focal_nb_eq_0"] = pct_nb0
    return rows, stats


def _write_dicts_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")
        return
    # Union of keys preserving first-row order then extras
    keys: List[str] = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in keys:
                v = r.get(k, "")
                if isinstance(v, float) and v != v:
                    out[k] = ""
                else:
                    out[k] = v
            w.writerow(out)


def write_analysis1_report(
    path: str,
    idx: CorpusIndexes,
    coverage: List[Dict[str, Any]],
    dist_stats: Dict[str, Any],
    by_year: List[Dict[str, Any]],
    eligible_rows: List[Dict[str, Any]],
    subgroup_paths: List[str],
    out_dir: str,
    runtime_s: float,
) -> None:
    cov = {r["metric"]: r["value"] for r in coverage}
    lines: List[str] = []
    a = lines.append

    a("# Citation-routing analysis (raw)\n")
    a("## 1. Objective\n")
    a(
        "Measure whether later papers route citations toward a focal paper instead of "
        "(or in addition to) its direct in-corpus reference lineage, using later **papers** "
        "as the unit of analysis — not citation-edge mass.\n"
    )
    a("## 2. Dataset description\n")
    a(f"- Field corpus papers: **{idx.n_papers:,}**")
    a(f"- In-corpus citation edges: **{idx.n_edges:,}**")
    a(f"- Publication years: **{idx.y_min}–{idx.y_max}**")
    a(
        "- Novelty/MeSH analysis cohort in this project is ~**317k** PMIDs "
        "(`standardized_pmid_term.csv` / Evans–Shi novelty CSVs), joined when present."
    )
    a("- No research-category taxonomy exists in the project; category subgroups omitted.\n")

    a("## 3. Citation-edge direction\n")
    a("`citing_pmid` → `cited_pmid` (directed). Only edges with both endpoints in the field corpus.\n")

    a("## 4. Eligibility criteria\n")
    a("A focal paper is eligible for the primary analysis when:")
    a("1. Publication year is known;")
    a(f"2. Complete {PRIMARY_WINDOW}-year follow-up exists (`t_i+{PRIMARY_WINDOW} ≤ Y_max`);")
    a("3. At least one valid in-corpus direct reference;")
    a("4. Routing can be evaluated on the in-corpus graph.")
    a("The focal paper is **not** required to receive any citation.\n")
    a("Exclusion counts (no silent drops):")
    a(f"- Unknown year: {cov.get('n_unknown_year', 0):,}")
    a(f"- Incomplete follow-up: {cov.get('n_incomplete_followup', 0):,}")
    a(f"- No direct in-corpus refs: {cov.get('n_no_direct_in_corpus_refs', 0):,}")
    a(f"- Eligible: {cov.get('n_eligible', 0):,}\n")

    a("## 5. Follow-up definition\n")
    a(
        f"Primary window: publication years `{{t_i+1, …, t_i+{PRIMARY_WINDOW}}}`. "
        "Same-year papers excluded. "
        f"Five-year sensitivity when `t_i+{SENSITIVITY_WINDOW} ≤ Y_max`.\n"
    )

    a("## 6. Ancestor definition\n")
    a("- **Primary:** direct references only (`A_i =` in-corpus papers cited by focal).")
    a("- **Sensitivity:** cumulative depth-1-to-3 BFS ancestry (cap 5,000).\n")

    a("## 7. Exact formulas\n")
    a("Relevant later papers cite the focal, at least one ancestor, or both.\n")
    a("- Focal-only: \(N_F\) — cites focal, cites no ancestor")
    a("- Both: \(N_B\) — cites focal and ≥1 ancestor")
    a("- Ancestor-only: \(N_A\) — cites ≥1 ancestor, not focal")
    a("- \(N_T = N_F + N_B + N_A\)")
    a("- When \(N_T > 0\): \(P_F = N_F/N_T\), \(P_B = N_B/N_T\), \(P_A = N_A/N_T\)")
    a("- Disruption: \(D = (N_F - N_B) / N_T\) (not rescaled to 0–100)")
    a("- Focal-only routing percentage: \(R_{raw} = 100 P_F\) (descriptive only)")
    a("- When \(N_T = 0\): proportions / \(D\) / \(R_{raw}\) are **NaN**, not zero.")
    a("- **No additive smoothing** in primary formulas.\n")

    a("## 8. Counting unit\n")
    a(
        "Each later paper is classified **exactly once**. Citing multiple ancestors does not "
        "create multiple events.\n"
    )

    a("## 9. Coverage statistics\n")
    a(f"- Candidates: {cov.get('n_candidate_focal', 0):,}")
    a(f"- Eligible: {cov.get('n_eligible', 0):,}")
    a(f"- \(N_T = 0\): {cov.get('n_eligible_nt_eq_0', 0):,}")
    a(f"- \(N_T ≥ 1\): {cov.get('n_eligible_nt_ge_1', 0):,}")
    a(f"- \(N_T ≥ 3\): {cov.get('n_eligible_nt_ge_3', 0):,}")
    a(f"- \(N_T ≥ 5\): {cov.get('n_eligible_nt_ge_5', 0):,}")
    a(f"- \(N_T ≥ 10\): {cov.get('n_eligible_nt_ge_10', 0):,}\n")

    a("## 10. Main aggregate results\n")
    a(
        f"- Pooled event shares: F={dist_stats.get('pooled_p_f', float('nan')):.4f}, "
        f"B={dist_stats.get('pooled_p_b', float('nan')):.4f}, "
        f"A={dist_stats.get('pooled_p_a', float('nan')):.4f}"
    )
    a(f"- Pooled disruption \(D\): {dist_stats.get('pooled_disruption_d', float('nan')):.4f}")
    a(
        f"- Mean paper-level \(P_F\) (defined only): "
        f"{dist_stats.get('mean_paper_p_f', float('nan')):.4f}"
    )
    a(
        f"- Mean paper-level \(D\): "
        f"{dist_stats.get('mean_paper_disruption_d', float('nan')):.4f}"
    )
    a(
        "Mean paper-level and pooled event proportions are **not** interchangeable "
        "(see `citation_routing_by_year.csv`).\n"
    )

    a("## 11. Distribution and evidence strength\n")
    a(f"- Mean \(N_T\): {dist_stats.get('n_t_mean', float('nan')):.3f}")
    a(f"- Median \(N_T\): {dist_stats.get('n_t_median', float('nan')):.3f}")
    a(f"- Share of focals with \(N_B = 0\): {100 * dist_stats.get('pct_focal_nb_eq_0', float('nan')):.1f}%")
    a(
        "Sparse \(N_T\) creates **high variance** at the paper level but does **not** make "
        "observed routing classifications invalid.\n"
    )

    a("## 12. Direct vs depth-1-to-3 ancestors\n")
    a(f"- Mean \(N_A\) (direct): {dist_stats.get('mean_n_a_direct', float('nan')):.3f}")
    a(f"- Mean \(N_A\) (depth 1–3): {dist_stats.get('mean_n_a_depth1to3', float('nan')):.3f}")
    a(f"- Mean \(N_T\) (direct): {dist_stats.get('mean_n_t_direct', float('nan')):.3f}")
    a(f"- Mean \(N_T\) (depth 1–3): {dist_stats.get('mean_n_t_depth1to3', float('nan')):.3f}")
    a(
        "Increasing ancestor depth mechanically expands the ancestor-only pool and typically "
        "raises \(N_A\) and \(N_T\); primary results use **direct** ancestors only.\n"
    )

    a("## 13. Three-year vs five-year sensitivity\n")
    if "y5_pooled_p_f" in dist_stats:
        a(
            f"- 5yr pooled: F={dist_stats['y5_pooled_p_f']:.4f}, "
            f"B={dist_stats['y5_pooled_p_b']:.4f}, "
            f"A={dist_stats['y5_pooled_p_a']:.4f}, "
            f"D={dist_stats['y5_pooled_disruption_d']:.4f}"
        )
        a(f"- 5yr mean \(N_T\): {dist_stats.get('y5_n_t_mean', float('nan')):.3f}\n")
    else:
        a("Five-year complete follow-up was not available for sensitivity aggregates.\n")

    a("## 14. Important limitations\n")
    a("- In-corpus graph is sparse; most bibliography links fall outside the field.")
    a("- Country/journal metadata come from legacy `papers_238k.csv` when available.")
    a("- Scores measure **observed citation routing**, not causal replacement.")
    a("- No OpenAlex enrichment; missing citations are not inferred.\n")

    a("## 15. Interpretation guidance\n")
    a("- High \(P_F\): later relevant papers cite the focal without citing its direct lineage.")
    a("- High \(P_B\): focal appears alongside its lineage (complementary citation).")
    a("- High \(P_A\): lineage remains preferred among relevant later papers.")
    a("- Low \(N_T\): weak evidence regardless of the numeric score.")
    a("- \(R_{raw}\) is a **focal-only routing percentage**, not a causal probability.\n")

    a("## 16. Conclusion on supported analysis levels\n")
    n_def = int(dist_stats.get("n_defined", 0))
    n_elig = int(dist_stats.get("n_eligible", 0))
    med_nt = dist_stats.get("n_t_median", float("nan"))
    if n_def >= 1000 and (med_nt == med_nt) and med_nt >= 1:
        verdict = (
            "**Both** aggregate and paper-level analysis are supportable, with the caveat that "
            "paper-level scores have high variance when \(N_T\) is small — prefer thresholds "
            "(\(N_T ≥ 3\) or \(≥ 5\)) for paper-level claims."
        )
    elif n_def >= 1000:
        verdict = (
            "**Aggregate analysis is well supported**; paper-level analysis is exploratory only "
            "because median evidence \(N_T\) is low."
        )
    else:
        verdict = (
            "Evidence is limited; prioritize descriptive aggregate summaries over paper-level ranks."
        )
    a(verdict)
    a(f"\n(Eligible focals={n_elig:,}; with \(N_T>0\)={n_def:,}; runtime={runtime_s:.1f}s.)\n")

    a("## 17. Output files\n")
    for name in (
        "citation_routing_paper_level.csv",
        "citation_routing_by_year.csv",
        "citation_routing_coverage.csv",
        "citation_routing_distributions.csv",
        "citation_routing_analysis.md",
        "analysis1_routing_checkpoint.npz",
    ):
        a(f"- `{os.path.join(out_dir, name)}`")
    for p in subgroup_paths:
        a(f"- `{p}`")
    a("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
