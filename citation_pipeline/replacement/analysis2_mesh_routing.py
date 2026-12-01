#!/usr/bin/env python3
"""Analysis 2: MeSH-aware citation-routing (semantic dimension + weighted sensitivity)."""

from __future__ import annotations

import csv
import math
import os
import random
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from analysis1_raw_routing import _write_dicts_csv, load_checkpoint
from routing_indexes import (
    OUTPUT_DIR,
    RNG_SEED,
    TERM_PATH,
    CorpusIndexes,
    nan_safe_mean,
)


def load_term_sets(path: str = TERM_PATH) -> Tuple[Dict[str, Set[str]], Dict[str, float], int]:
    """
    Load standardized MeSH-like terms (term_1..term_k).

    Normalization: strip whitespace, casefold for matching, drop empties, dedupe per paper.
    Returns pmid→term set, term→IDF (natural log), N papers with ≥1 term.
    """
    print(f"  Loading MeSH-like terms from {path} ...")
    pmid_terms: Dict[str, Set[str]] = {}
    df: Counter = Counter()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        term_idx = [i for i, c in enumerate(header) if c.startswith("term_")]
        for row in reader:
            if not row:
                continue
            pmid = str(row[0]).strip()
            terms: Set[str] = set()
            for i in term_idx:
                if i >= len(row):
                    break
                t = row[i].strip()
                if not t:
                    continue
                terms.add(t.casefold())
            if terms:
                pmid_terms[pmid] = terms
                for t in terms:
                    df[t] += 1
    n_docs = len(pmid_terms)
    idf = {t: math.log(n_docs / c) for t, c in df.items() if c > 0}
    print(f"  papers with ≥1 term: {n_docs:,}; unique terms: {len(idf):,}")
    return pmid_terms, idf, n_docs


def jaccard(a: Set[str], b: Set[str]) -> Optional[float]:
    if not a or not b:
        return None
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return None
    return inter / union


def idf_jaccard(a: Set[str], b: Set[str], idf: Dict[str, float]) -> Optional[float]:
    if not a or not b:
        return None
    inter = a & b
    union = a | b
    if not union:
        return None
    num = sum(idf.get(m, 0.0) for m in inter)
    den = sum(idf.get(m, 0.0) for m in union)
    if den <= 0:
        return None
    return num / den


def similarity_pair(
    x: str,
    y: str,
    terms: Dict[str, Set[str]],
    idf: Dict[str, float],
) -> Tuple[Optional[float], Optional[float], str]:
    """Return (S_Jaccard, S_IDF, missingness_reason)."""
    mx = terms.get(x)
    my = terms.get(y)
    if not mx and not my:
        return None, None, "both_missing_terms"
    if not mx:
        return None, None, "focal_or_x_missing_terms"
    if not my:
        return None, None, "later_or_y_missing_terms"
    sj = jaccard(mx, my)
    si = idf_jaccard(mx, my, idf)
    return sj, si, ""


def ancestor_sims(
    later: str,
    ancestors: Set[str],
    terms: Dict[str, Set[str]],
    idf: Dict[str, float],
) -> Tuple[Optional[float], Optional[float], int]:
    """Max and mean IDF similarity to ancestors with valid terms."""
    vals: List[float] = []
    for a in ancestors:
        _, si, reason = similarity_pair(a, later, terms, idf)
        if si is not None and not reason:
            vals.append(si)
    if not vals:
        return None, None, 0
    return max(vals), float(np.mean(vals)), len(vals)


def run_analysis2(
    idx: CorpusIndexes,
    routing_events: Dict[str, Dict[str, Any]],
    paper_level_rows: Optional[List[Dict[str, Any]]] = None,
    out_dir: str = OUTPUT_DIR,
    seed: int = RNG_SEED,
    progress_every: int = 2000,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print("\n=== Analysis 2: MeSH-aware citation-routing ===\n")
    rng = random.Random(seed)

    terms, idf, n_term_docs = load_term_sets(TERM_PATH)

    # Term-count diagnostics
    term_counts = [len(v) for v in terms.values()]
    papers_with_terms = set(terms)
    n_focal = len(routing_events)
    n_focal_with_terms = sum(1 for f in routing_events if f in terms)

    event_path = os.path.join(out_dir, "mesh_aware_citation_routing_events.csv")
    paper_path = os.path.join(out_dir, "mesh_aware_citation_routing_paper_level.csv")

    event_fields = [
        "focal_pmid",
        "later_pmid",
        "focal_year",
        "later_year",
        "routing_group",
        "later_cites_focal",
        "n_ancestors_cited",
        "focal_term_count",
        "later_term_count",
        "n_ancestors_with_terms",
        "s_jaccard_focal",
        "s_idf_focal",
        "s_idf_ancestor_max",
        "s_idf_ancestor_mean",
        "w_lineage_relevance",
        "missingness_reason",
    ]

    paper_rows: List[Dict[str, Any]] = []
    # For validation / distributions
    obs_s_f: List[float] = []
    obs_s_amax: List[float] = []
    rnd_s_f: List[float] = []
    rnd_s_amax: List[float] = []
    group_sims: Dict[str, List[float]] = {"F": [], "B": [], "A": []}
    group_lineage: Dict[str, List[float]] = {"F": [], "B": [], "A": []}

    n_events_total = 0
    n_events_valid_w = 0
    delta_cases: List[Tuple[float, str]] = []

    # Precompute papers by year for random draws
    by_year = idx.papers_by_year

    with open(event_path, "w", newline="", encoding="utf-8") as ef:
        ew = csv.DictWriter(ef, fieldnames=event_fields)
        ew.writeheader()

        for fi, (focal, ev) in enumerate(routing_events.items()):
            if progress_every and (fi + 1) % progress_every == 0:
                print(f"  focals {fi + 1:,}/{n_focal:,} ...")

            anc = ev["ancestors"]
            t_i = int(ev["publication_year"])
            n_anc_terms = sum(1 for a in anc if a in terms)
            focal_tc = len(terms.get(focal, ()))

            # Accumulators per group
            sum_sf = {"F": 0.0, "B": 0.0, "A": 0.0}
            n_sf = {"F": 0, "B": 0, "A": 0}
            sum_sa = {"F": 0.0, "B": 0.0, "A": 0.0}
            n_sa = {"F": 0, "B": 0, "A": 0}
            w_f = w_b = w_a = 0.0
            n_valid_sim_events = 0

            groups = (
                ("F", ev["later_f"], True),
                ("B", ev["later_b"], True),
                ("A", ev["later_a"], False),
            )

            for gname, laters, cites_focal_flag in groups:
                for later in laters:
                    n_events_total += 1
                    later_year = idx.pmid_to_year.get(later)
                    cites = idx.fwd.get(later, set())
                    n_anc_cited = len(cites & anc)
                    later_tc = len(terms.get(later, ()))

                    sj, si, miss = similarity_pair(focal, later, terms, idf)
                    sa_max, sa_mean, n_anc_valid = ancestor_sims(later, anc, terms, idf)

                    # W defined when at least one of S_F or S_A,max is available
                    w_candidates = [v for v in (si, sa_max) if v is not None]
                    if w_candidates:
                        w = max(w_candidates)
                        miss_out = ""
                        n_events_valid_w += 1
                        n_valid_sim_events += 1
                    else:
                        w = None
                        miss_out = miss or (
                            "no_valid_ancestor_or_focal_similarity"
                            if not miss
                            else miss
                        )

                    if si is not None:
                        sum_sf[gname] += si
                        n_sf[gname] += 1
                        group_sims[gname].append(si)
                        obs_s_f.append(si)
                    if sa_max is not None:
                        sum_sa[gname] += sa_max
                        n_sa[gname] += 1
                        group_lineage[gname].append(sa_max)
                        obs_s_amax.append(sa_max)

                    if w is not None:
                        if gname == "F":
                            w_f += w
                        elif gname == "B":
                            w_b += w
                        else:
                            w_a += w

                    ew.writerow(
                        {
                            "focal_pmid": focal,
                            "later_pmid": later,
                            "focal_year": t_i,
                            "later_year": later_year if later_year is not None else "",
                            "routing_group": gname,
                            "later_cites_focal": int(cites_focal_flag),
                            "n_ancestors_cited": n_anc_cited,
                            "focal_term_count": focal_tc,
                            "later_term_count": later_tc,
                            "n_ancestors_with_terms": n_anc_terms,
                            "s_jaccard_focal": "" if sj is None else f"{sj:.8f}",
                            "s_idf_focal": "" if si is None else f"{si:.8f}",
                            "s_idf_ancestor_max": "" if sa_max is None else f"{sa_max:.8f}",
                            "s_idf_ancestor_mean": "" if sa_mean is None else f"{sa_mean:.8f}",
                            "w_lineage_relevance": "" if w is None else f"{w:.8f}",
                            "missingness_reason": miss_out,
                        }
                    )

                    # Random same-year control (rejection sample; avoid rebuilding pool)
                    if later_year is not None and (si is not None or sa_max is not None):
                        pool = by_year.get(later_year, [])
                        rnd = None
                        if pool:
                            for _ in range(40):
                                cand = rng.choice(pool)
                                if cand != focal and cand != later and cand not in anc:
                                    rnd = cand
                                    break
                        if rnd is not None:
                            _, rsi, _ = similarity_pair(focal, rnd, terms, idf)
                            rsa, _, _ = ancestor_sims(rnd, anc, terms, idf)
                            if rsi is not None:
                                rnd_s_f.append(rsi)
                            if rsa is not None:
                                rnd_s_amax.append(rsa)

            n_f = int(ev["n_f"])
            n_b = int(ev["n_b"])
            n_a = int(ev["n_a"])
            n_t = int(ev["n_t"])
            if n_t > 0:
                p_f, p_b, p_a = n_f / n_t, n_b / n_t, n_a / n_t
                d_raw = (n_f - n_b) / n_t
            else:
                p_f = p_b = p_a = d_raw = float("nan")

            w_t = w_f + w_b + w_a
            if w_t > 0:
                p_fs, p_bs, p_as = w_f / w_t, w_b / w_t, w_a / w_t
                d_sem = (w_f - w_b) / w_t
                r_sem = 100.0 * p_fs
                # validate sum ≈ 1
                assert abs(p_fs + p_bs + p_as - 1.0) < 1e-9
            else:
                p_fs = p_bs = p_as = d_sem = r_sem = float("nan")

            delta = (p_fs - p_f) if (p_fs == p_fs and p_f == p_f) else float("nan")
            if delta == delta:
                delta_cases.append((delta, focal))

            nt_events = n_t
            pct_valid = (
                100.0 * n_valid_sim_events / nt_events if nt_events > 0 else float("nan")
            )

            def mean_or_nan(s: float, n: int) -> float:
                return s / n if n > 0 else float("nan")

            row = {
                "pmid": focal,
                "publication_year": t_i,
                "country": idx.country.get(focal, ""),
                "journal": idx.journal.get(focal, ""),
                "content_novelty_faithful_pct": idx.content_pct.get(focal, float("nan")),
                "context_novelty_faithful_pct": idx.context_pct.get(focal, float("nan")),
                "n_f": n_f,
                "n_b": n_b,
                "n_a": n_a,
                "n_t": n_t,
                "p_f": p_f,
                "p_b": p_b,
                "p_a": p_a,
                "disruption_d": d_raw,
                "focal_term_count": focal_tc,
                "n_ancestors_with_terms": n_anc_terms,
                "n_ancestors": len(anc),
                "n_routing_events_valid_similarity": n_valid_sim_events,
                "pct_routing_events_valid_similarity": pct_valid,
                "mean_s_f_group_f": mean_or_nan(sum_sf["F"], n_sf["F"]),
                "mean_s_f_group_b": mean_or_nan(sum_sf["B"], n_sf["B"]),
                "mean_s_f_group_a": mean_or_nan(sum_sf["A"], n_sf["A"]),
                "n_valid_s_f_group_f": n_sf["F"],
                "n_valid_s_f_group_b": n_sf["B"],
                "n_valid_s_f_group_a": n_sf["A"],
                "mean_s_amax_group_f": mean_or_nan(sum_sa["F"], n_sa["F"]),
                "mean_s_amax_group_b": mean_or_nan(sum_sa["B"], n_sa["B"]),
                "mean_s_amax_group_a": mean_or_nan(sum_sa["A"], n_sa["A"]),
                "n_valid_s_amax_group_f": n_sa["F"],
                "n_valid_s_amax_group_b": n_sa["B"],
                "n_valid_s_amax_group_a": n_sa["A"],
                "w_f": w_f,
                "w_b": w_b,
                "w_a": w_a,
                "w_t": w_t,
                "p_f_semantic": p_fs,
                "p_b_semantic": p_bs,
                "p_a_semantic": p_as,
                "disruption_d_semantic": d_sem,
                "r_semantic_focal_only_pct": r_sem,
                "delta_p_f": delta,
                "mesh_focal_missing": int(focal not in terms),
                "mesh_no_ancestor_terms": int(n_anc_terms == 0),
                "nt_ge_1": int(n_t >= 1),
                "nt_ge_3": int(n_t >= 3),
                "nt_ge_5": int(n_t >= 5),
                "nt_ge_10": int(n_t >= 10),
            }
            paper_rows.append(row)

    _write_dicts_csv(paper_path, paper_rows)
    print(f"  wrote {paper_path} ({len(paper_rows):,} rows)")
    print(f"  wrote {event_path} ({n_events_total:,} events)")

    # Aggregates
    by_year = _mesh_by_year(paper_rows)
    by_year_path = os.path.join(out_dir, "mesh_aware_citation_routing_by_year.csv")
    _write_dicts_csv(by_year_path, by_year)

    sim_dist = _similarity_distributions(
        obs_s_f, obs_s_amax, rnd_s_f, rnd_s_amax, group_sims, group_lineage, term_counts
    )
    sim_path = os.path.join(out_dir, "mesh_similarity_distributions.csv")
    _write_dicts_csv(sim_path, sim_dist)

    group_cmp = _group_comparison(group_sims, group_lineage)
    gcmp_path = os.path.join(out_dir, "mesh_routing_group_comparison.csv")
    _write_dicts_csv(gcmp_path, group_cmp)

    validation = _validation_table(obs_s_f, rnd_s_f, obs_s_amax, rnd_s_amax, seed)
    val_path = os.path.join(out_dir, "mesh_routing_validation.csv")
    _write_dicts_csv(val_path, validation)

    # Correlations
    corr_stats = _correlations(paper_rows)
    delta_cases.sort(key=lambda x: -abs(x[0]))
    top_delta = delta_cases[:20]

    report_path = os.path.join(out_dir, "mesh_aware_citation_routing_analysis.md")
    write_analysis2_report(
        report_path,
        idx=idx,
        n_term_docs=n_term_docs,
        n_focal=n_focal,
        n_focal_with_terms=n_focal_with_terms,
        n_events_total=n_events_total,
        n_events_valid_w=n_events_valid_w,
        term_counts=term_counts,
        corr_stats=corr_stats,
        validation=validation,
        group_cmp=group_cmp,
        top_delta=top_delta,
        paper_rows=paper_rows,
        out_dir=out_dir,
        runtime_s=time.time() - t0,
        seed=seed,
    )
    print(f"  wrote {report_path}")

    files = [
        paper_path,
        event_path,
        by_year_path,
        sim_path,
        gcmp_path,
        val_path,
        report_path,
    ]
    elapsed = time.time() - t0
    n_sem_defined = sum(1 for r in paper_rows if r["w_t"] > 0 and r["p_f_semantic"] == r["p_f_semantic"])
    print(
        f"\nAnalysis 2 done in {elapsed:.1f}s — events={n_events_total:,} "
        f"valid_W={n_events_valid_w:,} semantic_defined={n_sem_defined:,}"
    )

    return {
        "runtime_s": elapsed,
        "n_focal": n_focal,
        "n_focal_with_terms": n_focal_with_terms,
        "n_term_docs": n_term_docs,
        "n_events_total": n_events_total,
        "n_events_valid_w": n_events_valid_w,
        "n_sem_defined": n_sem_defined,
        "corr_stats": corr_stats,
        "files": files,
        "paper_rows": paper_rows,
    }


def _mesh_by_year(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["publication_year"]].append(r)
    out = []
    for y in sorted(groups):
        g = groups[y]
        defined_raw = [r for r in g if r["n_t"] > 0 and r["p_f"] == r["p_f"]]
        defined_sem = [r for r in g if r["w_t"] > 0 and r["p_f_semantic"] == r["p_f_semantic"]]
        out.append(
            {
                "publication_year": y,
                "n_focal": len(g),
                "mean_p_f_raw": nan_safe_mean(r["p_f"] for r in defined_raw),
                "mean_p_f_semantic": nan_safe_mean(r["p_f_semantic"] for r in defined_sem),
                "mean_d_raw": nan_safe_mean(r["disruption_d"] for r in defined_raw),
                "mean_d_semantic": nan_safe_mean(
                    r["disruption_d_semantic"] for r in defined_sem
                ),
                "mean_delta_p_f": nan_safe_mean(
                    r["delta_p_f"] for r in defined_sem if r["delta_p_f"] == r["delta_p_f"]
                ),
                "n_defined_raw": len(defined_raw),
                "n_defined_semantic": len(defined_sem),
            }
        )
    return out


def _percentile_block(name: str, vals: List[float]) -> List[Dict[str, Any]]:
    if not vals:
        return [{"metric": f"{name}_n", "value": 0}]
    a = np.array(vals, dtype=float)
    return [
        {"metric": f"{name}_n", "value": len(vals)},
        {"metric": f"{name}_mean", "value": float(a.mean())},
        {"metric": f"{name}_median", "value": float(np.median(a))},
        {"metric": f"{name}_p10", "value": float(np.percentile(a, 10))},
        {"metric": f"{name}_p90", "value": float(np.percentile(a, 90))},
    ]


def _similarity_distributions(
    obs_sf,
    obs_sa,
    rnd_sf,
    rnd_sa,
    group_sims,
    group_lineage,
    term_counts,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    rows += _percentile_block("obs_s_idf_focal", obs_sf)
    rows += _percentile_block("obs_s_idf_amax", obs_sa)
    rows += _percentile_block("rnd_s_idf_focal", rnd_sf)
    rows += _percentile_block("rnd_s_idf_amax", rnd_sa)
    for g in ("F", "B", "A"):
        rows += _percentile_block(f"group_{g}_s_idf_focal", group_sims[g])
        rows += _percentile_block(f"group_{g}_s_idf_amax", group_lineage[g])
    if term_counts:
        a = np.array(term_counts, dtype=float)
        rows.append({"metric": "terms_per_paper_mean", "value": float(a.mean())})
        rows.append({"metric": "terms_per_paper_median", "value": float(np.median(a))})
        rows.append({"metric": "terms_per_paper_max", "value": float(a.max())})
    return rows


def _group_comparison(group_sims, group_lineage) -> List[Dict[str, Any]]:
    rows = []
    for g in ("F", "B", "A"):
        rows.append(
            {
                "routing_group": g,
                "n_events_with_s_f": len(group_sims[g]),
                "mean_s_f": float(np.mean(group_sims[g])) if group_sims[g] else float("nan"),
                "median_s_f": float(np.median(group_sims[g])) if group_sims[g] else float("nan"),
                "n_events_with_s_amax": len(group_lineage[g]),
                "mean_s_amax": float(np.mean(group_lineage[g]))
                if group_lineage[g]
                else float("nan"),
                "median_s_amax": float(np.median(group_lineage[g]))
                if group_lineage[g]
                else float("nan"),
            }
        )
    return rows


def _bootstrap_ci(vals: List[float], seed: int, n_boot: int = 500) -> Tuple[float, float]:
    if not vals:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    a = np.array(vals, dtype=float)
    means = []
    n = len(a)
    for _ in range(n_boot):
        sample = a[rng.integers(0, n, size=n)]
        means.append(sample.mean())
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _cliffs_delta(x: List[float], y: List[float], max_n: int = 1500) -> float:
    """Cliff's delta effect size; subsample if large."""
    if not x or not y:
        return float("nan")
    rng = random.Random(RNG_SEED)
    xx = x if len(x) <= max_n else rng.sample(x, max_n)
    yy = y if len(y) <= max_n else rng.sample(y, max_n)
    more = less = 0
    # Vectorized-ish via numpy broadcasting in chunks
    xa = np.asarray(xx, dtype=float)
    ya = np.asarray(yy, dtype=float)
    for i in range(0, len(xa), 200):
        chunk = xa[i : i + 200][:, None]
        more += int(np.sum(chunk > ya))
        less += int(np.sum(chunk < ya))
    n = len(xx) * len(yy)
    return (more - less) / n if n else float("nan")


def _mannwhitney_approx(x: List[float], y: List[float]) -> float:
    """Two-sided asymptotic Mann–Whitney p-value (normal approx); NaN if empty."""
    if not x or not y:
        return float("nan")
    # Use scipy if available; else rank-sum approx
    try:
        from scipy.stats import mannwhitneyu

        res = mannwhitneyu(x, y, alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return float("nan")


def _validation_table(obs_sf, rnd_sf, obs_sa, rnd_sa, seed: int) -> List[Dict[str, Any]]:
    rows = []
    for label, obs, rnd in (
        ("s_idf_focal", obs_sf, rnd_sf),
        ("s_idf_ancestor_max", obs_sa, rnd_sa),
    ):
        o_ci = _bootstrap_ci(obs, seed)
        r_ci = _bootstrap_ci(rnd, seed + 1)
        rows.append(
            {
                "measure": label,
                "obs_n": len(obs),
                "obs_mean": float(np.mean(obs)) if obs else float("nan"),
                "obs_median": float(np.median(obs)) if obs else float("nan"),
                "obs_ci95_lo": o_ci[0],
                "obs_ci95_hi": o_ci[1],
                "rnd_n": len(rnd),
                "rnd_mean": float(np.mean(rnd)) if rnd else float("nan"),
                "rnd_median": float(np.median(rnd)) if rnd else float("nan"),
                "rnd_ci95_lo": r_ci[0],
                "rnd_ci95_hi": r_ci[1],
                "cliffs_delta_obs_minus_rnd": _cliffs_delta(obs, rnd),
                "mannwhitney_p": _mannwhitney_approx(obs, rnd),
            }
        )
    return rows


def _correlations(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    def corr(a: List[float], b: List[float]) -> float:
        if len(a) < 3:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])

    pf, pfs, d, ds, nt, ad = [], [], [], [], [], []
    for r in rows:
        if r["p_f"] == r["p_f"] and r["p_f_semantic"] == r["p_f_semantic"]:
            pf.append(float(r["p_f"]))
            pfs.append(float(r["p_f_semantic"]))
            if r["delta_p_f"] == r["delta_p_f"]:
                nt.append(float(r["n_t"]))
                ad.append(abs(float(r["delta_p_f"])))
        if r["disruption_d"] == r["disruption_d"] and r["disruption_d_semantic"] == r[
            "disruption_d_semantic"
        ]:
            d.append(float(r["disruption_d"]))
            ds.append(float(r["disruption_d_semantic"]))

    # Spearman via rank
    def spearman(a, b):
        if len(a) < 3:
            return float("nan")
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])

    return {
        "pearson_p_f": corr(pf, pfs),
        "spearman_p_f": spearman(pf, pfs),
        "pearson_d": corr(d, ds),
        "spearman_d": spearman(d, ds),
        "pearson_nt_abs_delta": corr(nt, ad),
        "n_paired_p_f": len(pf),
        "n_paired_d": len(d),
        "mean_abs_delta_p_f": float(np.mean(ad)) if ad else float("nan"),
    }


def write_analysis2_report(
    path: str,
    idx: CorpusIndexes,
    n_term_docs: int,
    n_focal: int,
    n_focal_with_terms: int,
    n_events_total: int,
    n_events_valid_w: int,
    term_counts: List[int],
    corr_stats: Dict[str, float],
    validation: List[Dict[str, Any]],
    group_cmp: List[Dict[str, Any]],
    top_delta: List[Tuple[float, str]],
    paper_rows: List[Dict[str, Any]],
    out_dir: str,
    runtime_s: float,
    seed: int,
) -> None:
    lines: List[str] = []
    a = lines.append
    val = {r["measure"]: r for r in validation}
    gmap = {r["routing_group"]: r for r in group_cmp}

    a("# MeSH-aware citation-routing analysis\n")
    a("## 1. Objective\n")
    a(
        "Assess whether focal-only / both / ancestor-only citation routing occurs among "
        "conceptually similar papers, treating MeSH-like similarity as a **second dimension** "
        "and as a separate semantically weighted sensitivity metric.\n"
    )

    a("## 2. Rationale\n")
    a(
        "Raw routing groups are unchanged. Semantic similarity asks whether apparent "
        "replacement happens within the same conceptual space or across topical diffusion.\n"
    )

    a("## 3. Dataset and MeSH-term coverage\n")
    a(f"- Field corpus: {idx.n_papers:,} papers; edges: {idx.n_edges:,}")
    a(f"- Papers with ≥1 standardized term: **{n_term_docs:,}** (`standardized_pmid_term.csv`)")
    a(
        f"- Eligible focals (from Analysis 1): {n_focal:,}; "
        f"with terms: {n_focal_with_terms:,} ({100 * n_focal_with_terms / max(n_focal, 1):.1f}%)"
    )
    a(f"- Routing events: {n_events_total:,}; with valid \(W\): {n_events_valid_w:,} "
      f"({100 * n_events_valid_w / max(n_events_total, 1):.1f}%)")
    if term_counts:
        a(
            f"- Terms/paper among term-bearing papers: mean={float(np.mean(term_counts)):.1f}, "
            f"median={float(np.median(term_counts)):.1f}, max={max(term_counts)}"
        )
    a("- No research-category field available; category matching omitted from random controls.\n")

    a("## 4. MeSH normalization\n")
    a(
        "Terms are **standardized MeSH-like headings** from `term_*` columns: strip whitespace, "
        "**casefold** for matching, drop empties, dedupe within paper. No fuzzy merging.\n"
    )

    a("## 5. IDF calculation\n")
    a(
        r"\(\mathrm{IDF}(m) = \ln(N / n_m)\) with natural logarithm; "
        r"\(N\) = papers with ≥1 term; \(n_m\) = papers containing term \(m\)."
        "\n"
    )

    a("## 6. Similarity formulas\n")
    a(r"- Unweighted Jaccard: \(S_J = |M_x \cap M_y| / |M_x \cup M_y|\)")
    a(
        r"- IDF-weighted Jaccard (primary): "
        r"\(S_{\mathrm{IDF}} = \sum_{m \in \cap} \mathrm{IDF}(m) / \sum_{m \in \cup} \mathrm{IDF}(m)\)"
    )
    a(r"- Focal similarity: \(S_F(i,j) = S_{\mathrm{IDF}}(i,j)\)")
    a(r"- Lineage (primary): \(S_{A,\max}(i,j) = \max_{a \in A_i} S_{\mathrm{IDF}}(a,j)\)")
    a(r"- Lineage (sensitivity): mean over ancestors with valid terms")
    a(
        "If either paper lacks terms, similarity is **missing** (reason recorded), never coerced to 0.\n"
    )

    a("## 7. Semantically weighted routing\n")
    a(r"\(W(i,j) = \max(S_F(i,j), S_{A,\max}(i,j))\) when defined.")
    a(r"\(W_F, W_B, W_A\) sum weights within raw groups; \(W_T = W_F+W_B+W_A\).")
    a(r"When \(W_T>0\): \(P^{\mathrm{sem}} = W_\cdot / W_T\), "
      r"\(D^{\mathrm{sem}} = (W_F-W_B)/W_T\), \(R_{\mathrm{sem}} = 100 P_F^{\mathrm{sem}}\).")
    a("These **do not replace** raw routing values.\n")

    a("## 8. Raw groups unchanged\n")
    a(
        "MeSH terms never reassign a later paper among F / B / A. Semantic weights are a "
        "second axis and sensitivity overlay.\n"
    )

    a("## 9. Semantic validation vs random same-year pairs\n")
    a(f"Fixed random seed: **{seed}**. One random same-year paper per event (excluding focal/later/ancestors).")
    for measure in ("s_idf_focal", "s_idf_ancestor_max"):
        r = val.get(measure, {})
        a(
            f"- **{measure}**: obs mean={r.get('obs_mean', float('nan')):.4f} "
            f"(95% CI {r.get('obs_ci95_lo', float('nan')):.4f}–{r.get('obs_ci95_hi', float('nan')):.4f}); "
            f"random mean={r.get('rnd_mean', float('nan')):.4f}; "
            f"Cliff's δ={r.get('cliffs_delta_obs_minus_rnd', float('nan')):.3f}; "
            f"MW p={r.get('mannwhitney_p', float('nan'))}"
        )
    a("")

    a("## 10. Similarity across F / B / A\n")
    for g in ("F", "B", "A"):
        r = gmap.get(g, {})
        a(
            f"- Group {g}: mean \(S_F\)={r.get('mean_s_f', float('nan')):.4f} "
            f"(n={r.get('n_events_with_s_f', 0):,}); "
            f"mean \(S_{{A,\\max}}\)={r.get('mean_s_amax', float('nan')):.4f}"
        )
    a("")

    a("## 11. Raw versus weighted results\n")
    a(
        f"- Pearson \(P_F\) raw vs semantic: {corr_stats.get('pearson_p_f', float('nan')):.4f} "
        f"(n={corr_stats.get('n_paired_p_f', 0):,})"
    )
    a(f"- Spearman \(P_F\): {corr_stats.get('spearman_p_f', float('nan')):.4f}")
    a(f"- Pearson \(D\): {corr_stats.get('pearson_d', float('nan')):.4f}")
    a(f"- Spearman \(D\): {corr_stats.get('spearman_d', float('nan')):.4f}")
    a(f"- Mean |ΔP_F|: {corr_stats.get('mean_abs_delta_p_f', float('nan')):.4f}\n")

    a("## 12. Correlation and ranking agreement\n")
    sp = corr_stats.get("spearman_p_f", float("nan"))
    if sp == sp and sp >= 0.9:
        a(
            "Raw and semantic \(P_F\) rankings agree closely (Spearman ≥ 0.9), suggesting "
            "raw routing is **robust** within this conceptually overlapping corpus.\n"
        )
    elif sp == sp and sp >= 0.7:
        a("Moderate rank agreement; semantic weighting shifts some paper-level interpretations.\n")
    else:
        a("Weaker rank agreement; inspect ΔP_F tails before relying on a single score.\n")

    a("## 13. Cases where semantic weighting changes interpretation\n")
    a("Largest |ΔP_F| focals (PMID, ΔP_F):")
    for delta, pmid in top_delta[:10]:
        a(f"- `{pmid}`: ΔP_F={delta:+.4f}")
    a("")

    a("## 14. Missing-data analysis\n")
    miss_focal = sum(1 for r in paper_rows if r["mesh_focal_missing"])
    miss_anc = sum(1 for r in paper_rows if r["mesh_no_ancestor_terms"])
    a(f"- Focals missing MeSH terms: {miss_focal:,} / {n_focal:,}")
    a(f"- Focals with no ancestor terms: {miss_anc:,}")
    a(
        f"- Events lacking valid \(W\): {n_events_total - n_events_valid_w:,} "
        f"({100 * (n_events_total - n_events_valid_w) / max(n_events_total, 1):.1f}%)"
    )
    a("Missing similarity is recorded per event; never imputed as zero.\n")

    a("## 15. Strengths\n")
    a("- Separates structural routing from conceptual proximity.")
    a("- IDF down-weights ubiquitous headings.")
    a("- Random same-year controls test whether MeSH similarity discriminates linked pairs.")
    a("- Checkpointing allows Analysis 2 to reuse Analysis 1 groups.\n")

    a("## 16. Limitations\n")
    a("- MeSH coverage is the ~317k standardized cohort, not the full ~392k field.")
    a("- Casefolding may collapse rare case-sensitive distinctions.")
    a("- Max-ancestor similarity favors any single close ancestor branch.")
    a("- Sparse \(N_T\) still dominates uncertainty; weighting cannot create evidence.\n")

    a("## 17. Recommendation\n")
    a("Evidence-based options for the final study (not auto-selected):")
    a("1. **Raw routing only** — if semantic validation shows little discrimination and Spearman≈1.")
    a("2. **Raw + semantic as two dimensions** — preferred default for interpretation panels.")
    a("3. **Semantically weighted routing as sensitivity** — report beside raw, not instead of it.")
    a("")
    a("Interpretation combinations:")
    a("- High raw \(P_F\) + high similarity → within-topic substitution signal.")
    a("- High raw \(P_F\) + low similarity → possible topical diffusion.")
    a("- High \(P_B\) + high similarity → complementary to lineage.")
    a("- High \(P_A\) + high similarity → lineage preferred in-topic.")
    a("- Low \(N_T\) → weak evidence regardless of score.\n")

    a("## 18. Output files\n")
    for name in (
        "mesh_aware_citation_routing_paper_level.csv",
        "mesh_aware_citation_routing_events.csv",
        "mesh_aware_citation_routing_by_year.csv",
        "mesh_similarity_distributions.csv",
        "mesh_routing_group_comparison.csv",
        "mesh_routing_validation.csv",
        "mesh_aware_citation_routing_analysis.md",
    ):
        a(f"- `{os.path.join(out_dir, name)}`")
    a(f"\nRuntime: {runtime_s:.1f}s.\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
