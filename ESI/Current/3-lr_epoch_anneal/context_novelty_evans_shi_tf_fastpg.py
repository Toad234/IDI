#!/usr/bin/env python
"""
Evans & Shi Hypergraph Novelty - CONTEXT VERSION (Cited Journals)
Hypothesis probe: stronger late LR anneal (θ-ceiling did not settle context).

Lives in 3-lr_epoch_anneal/. Same copy/no-grad-clip optimizer as the seed
convergence baseline, with one documented change:

  boundary = copy
  gradient_clip = none
  K = 20
  lr = 1/(100+r)/(epoch+1)   # was 1/(100+r); epoch 1 unchanged, late ~12× smaller
  theta floor only: THETA_FLOOR = 0.001 (no ceiling)

Default: single seed 42. Early stopping unchanged:
  max_epochs = 12, min_epochs = 5, patience = 2, batchsize = 500
  Fixed validation positives/negatives (RNG seed 10042).
  Paper-level holdout with no val hyperedge leakage into training.

Unchanged besides LR schedule: gradient formula, negative sampling,
temporal smoothing, prior-year novelty scoring, stop gates.
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import tensorflow as tf
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import scipy.sparse as ssp
from scipy.stats import spearmanr
import time
import pickle
import random
from pathlib import Path

# ============================================================
# HYPERPARAMETER PROFILES
# ============================================================

PROFILES = {
    # Default for this folder: convergence probe
    "convergence": dict(K=20, nepochs=12, subepochs=10, batchsize=500),
    "replication": dict(K=20, nepochs=5, subepochs=10, batchsize=1000),
    "adapted": dict(K=30, nepochs=7, subepochs=20, batchsize=3000),
}

RUN_CONFIGS = {
    "copy_lr_epoch_anneal": dict(boundary="copy", gradient_clip="none"),
}

DEFAULT_SEEDS = [42]
OUT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = str((OUT_DIR.parent / "standardized_pmid_journal.csv").resolve())

# Floor-only θ projection (ceiling removed; not under test here)
THETA_FLOOR = 0.001
LR_SCHEDULE = "1/(100+r)/(epoch+1)"

# Fixed validation / early-stop criteria (shared across training seeds)
VAL_FRAC = 0.10
VALIDATION_RNG_SEED = 10_042
MIN_EPOCHS = 5
PATIENCE = 2
VAL_PLATEAU_REL = 1e-3
VAL_IMPROVE_DELTA = 0.0  # any strict improvement in val LL (higher is better)
THETA_MEDIAN_MAX = 1e-3
THETA_MAX_DIVERGE = 1e-2  # "no year obviously diverging"
NOVELTY_WEIGHTED_MIN = 0.995
NOVELTY_YEARLY_MIN = 0.98
# Incomplete year: report always, but never use for stopping gates
EXCLUDE_YEARS_FROM_STOPPING = {2026}

# ============================================================
# 0. GPU CHECK
# ============================================================

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✓ Using GPU: {gpus}")
else:
    print("⚠ No GPU found — will use CPU")


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_reference_csv(path):
    print("Loading CSV...")
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df["year"] = df["year"].astype(int)

    ref_cols = [c for c in df.columns if c.startswith("ref_")]

    print("Extracting journal lists...")
    ref_data = df[ref_cols].values
    journals_list = []
    for i in range(len(ref_data)):
        row = ref_data[i]
        ts = [v.lower().strip() for v in row if isinstance(v, str) and v.strip()]
        journals_list.append(ts)

    return pd.DataFrame({
        "pmid": df["pmid"],
        "year": df["year"],
        "journals": journals_list
    })


# ============================================================
# 2. BUILD HYPERGRAPH
# ============================================================

def build_journal_index(df):
    all_journals = set()
    for js in df["journals"]:
        all_journals.update(js)

    journal_to_id = {j: i for i, j in enumerate(sorted(all_journals))}
    id_to_journal = {i: j for j, i in journal_to_id.items()}

    print(f"Total unique journals: {len(journal_to_id)}")
    return journal_to_id, id_to_journal


def build_edges_by_year(df, journal_to_id):
    """Build hyperedge counts by year, and track pmid->edge mapping.

    Node IDs are deduplicated within each hyperedge (set then sort), matching
    the original sparse incidence matrix which returns each column once.
    """
    edges_by_year = defaultdict(Counter)
    pmid_edges = []

    pmids = df["pmid"].values
    years = df["year"].values
    journals_col = df["journals"].values

    for i in range(len(pmids)):
        node_ids = tuple(sorted({journal_to_id[j] for j in journals_col[i]}))
        if len(node_ids) >= 2:
            edges_by_year[years[i]][node_ids] += 1
            pmid_edges.append((pmids[i], years[i], node_ids))

    print(f"Years: {min(edges_by_year)}–{max(edges_by_year)}")
    return edges_by_year, pmid_edges


def build_fixed_validation_pack(pmid_edges, all_edges_by_year, N,
                                val_frac=VAL_FRAC,
                                validation_rng_seed=VALIDATION_RNG_SEED):
    """
    Paper-level holdout with leakage-free train edges and fixed val negatives.

    - Split papers within each year (preserving multiplicity via paper counts)
    - Drop from training any hyperedge key that appears in that year's val set
    - Draw one negative per val positive once via validation_rng = Random(10042)
    - Reused across every epoch and every training seed
    """
    validation_rng = random.Random(validation_rng_seed)

    papers_by_year = defaultdict(list)
    for pmid, year, edge in pmid_edges:
        papers_by_year[year].append((str(pmid), edge))

    train_by_year = {}
    val_by_year = {}
    val_positives_by_year = {}
    fixed_negatives_by_year = {}
    split_stats_by_year = {}

    node_list = list(range(N))

    for year in sorted(papers_by_year.keys()):
        papers = sorted(papers_by_year[year], key=lambda x: (x[0], x[1]))
        validation_rng.shuffle(papers)
        n_total = len(papers)

        if n_total <= 1:
            n_val = 0
        else:
            n_val = max(1, int(round(n_total * val_frac)))
            n_val = min(n_val, n_total - 1)

        val_papers = papers[:n_val]
        train_papers = papers[n_val:]

        val_counter = Counter(edge for _, edge in val_papers)
        val_keys = set(val_counter.keys())
        actual_val_weight = int(sum(val_counter.values()))

        # Leakage-free: never train on a held-out positive hyperedge key
        train_counter = Counter()
        n_train_removed = 0
        n_train_kept = 0
        for _, edge in train_papers:
            if edge in val_keys:
                n_train_removed += 1
            else:
                train_counter[edge] += 1
                n_train_kept += 1

        train_by_year[year] = train_counter
        val_by_year[year] = val_counter

        positives = sorted(val_counter.keys())
        observed = set(all_edges_by_year[year].keys())
        negs = []
        for edge in positives:
            size = len(edge)
            while True:
                neg = tuple(sorted(validation_rng.sample(node_list, size)))
                if neg not in observed:
                    negs.append(neg)
                    break
        val_positives_by_year[year] = positives
        fixed_negatives_by_year[year] = negs

        selected_val_frac = n_val / n_total if n_total else float("nan")
        final_train_frac = n_train_kept / n_total if n_total else float("nan")
        effective_val_frac = 1.0 - final_train_frac if n_total else float("nan")
        split_stats_by_year[year] = {
            "n_papers_total": n_total,
            "selected_validation_papers": n_val,
            "actual_validation_weight": actual_val_weight,
            "training_papers_init": len(train_papers),
            "training_papers_removed_duplicate_val_keys": n_train_removed,
            "training_papers_final": n_train_kept,
            "selected_val_fraction": selected_val_frac,
            "final_training_fraction": final_train_frac,
            "effective_val_fraction": effective_val_frac,
        }

        print(
            f"  Year {year}: selected_val_papers={n_val:,}/{n_total:,} "
            f"({selected_val_frac:.1%}), val_weight={actual_val_weight:,}, "
            f"train_removed_dup_keys={n_train_removed:,}, "
            f"final_train_frac={final_train_frac:.1%}, "
            f"effective_val_frac={effective_val_frac:.1%}"
        )

    pack = {
        "validation_rng_seed": validation_rng_seed,
        "val_frac": val_frac,
        "exclude_years_from_stopping": sorted(EXCLUDE_YEARS_FROM_STOPPING),
        "train_edges_by_year": train_by_year,
        "val_edges_by_year": val_by_year,
        "val_positives_by_year": val_positives_by_year,
        "fixed_negatives_by_year": fixed_negatives_by_year,
        "split_stats_by_year": split_stats_by_year,
    }
    return pack


def evaluate_validation_ll(thetas_by_year, val_pack, exclude_years=None):
    """
    Weight-normalized validation logPG on the fixed pack.

    validation_ll_per_paper = total_validation_ll / total_validation_weight
    Returns overall (all years), stop-aggregate (excluding incomplete years),
    and per-year values (all years always reported).
    """
    exclude_years = set(exclude_years or [])
    val_edges_by_year = val_pack["val_edges_by_year"]
    val_positives_by_year = val_pack["val_positives_by_year"]
    fixed_negatives_by_year = val_pack["fixed_negatives_by_year"]

    total_ll = 0.0
    total_weight = 0.0
    stop_ll = 0.0
    stop_weight = 0.0
    per_year = {}

    for year in sorted(val_edges_by_year.keys()):
        if year not in thetas_by_year:
            continue
        edges = val_positives_by_year[year]
        if not edges:
            per_year[year] = float("nan")
            continue
        weights = np.array(
            [val_edges_by_year[year][e] for e in edges], dtype=np.float64
        )
        wsum = float(weights.sum())
        negs = fixed_negatives_by_year[year]
        ep, em = pad_edges_for_tf(edges)
        np_, nm = pad_edges_for_tf(negs)
        ll = float(compute_logPG_vectorized(
            thetas_by_year[year], ep, em, weights, np_, nm
        ))
        per_year[year] = ll / wsum if wsum > 0 else float("nan")
        total_ll += ll
        total_weight += wsum
        if year not in exclude_years:
            stop_ll += ll
            stop_weight += wsum

    overall = float(total_ll / total_weight) if total_weight > 0 else float("nan")
    stop_overall = float(stop_ll / stop_weight) if stop_weight > 0 else float("nan")
    return {
        "overall": overall,
        "stop_overall": stop_overall,
        "per_year": per_year,
        "total_ll": total_ll,
        "total_weight": total_weight,
        "stop_total_ll": stop_ll,
        "stop_total_weight": stop_weight,
    }


def theta_relative_change_stats(thetas_now, thetas_prev, exclude_years=None):
    """
    Per-year relative Frobenius change; median/max for stopping exclude incomplete years.

    theta_change = ||θ_t - θ_{t-1}|| / max(||θ_{t-1}||, 1e-12)
    """
    exclude_years = set(exclude_years or [])
    if thetas_prev is None:
        return {
            "by_year": {},
            "median": float("inf"),
            "max": float("inf"),
            "median_stop": float("inf"),
            "max_stop": float("inf"),
        }
    by_year = {}
    for year in sorted(thetas_now.keys()):
        if year not in thetas_prev:
            continue
        prev = thetas_prev[year]
        now = thetas_now[year]
        denom = max(float(np.linalg.norm(prev)), 1e-12)
        by_year[year] = float(np.linalg.norm(now - prev) / denom)
    vals = list(by_year.values())
    stop_vals = [by_year[y] for y in by_year if y not in exclude_years]
    return {
        "by_year": by_year,
        "median": float(np.median(vals)) if vals else float("inf"),
        "max": float(np.max(vals)) if vals else float("inf"),
        "median_stop": float(np.median(stop_vals)) if stop_vals else float("inf"),
        "max_stop": float(np.max(stop_vals)) if stop_vals else float("inf"),
    }


def novelty_rank_spearman_stats(results_a, results_b,
                                score_col="context_novelty_faithful_pct",
                                exclude_years_from_stopping=None):
    """
    Spearman of within-year percentile novelty ranks.

    Reports all years; weighted/min stopping aggregates exclude incomplete years.
    """
    exclude_years_from_stopping = set(exclude_years_from_stopping or [])
    empty = {
        "by_year": {},
        "n_by_year": {},
        "weighted_mean": float("nan"),
        "weighted_mean_stop": float("nan"),
        "minimum_yearly": float("nan"),
        "minimum_yearly_stop": float("nan"),
        "pooled": float("nan"),
        "pooled_stop": float("nan"),
    }
    if not results_a or not results_b:
        return empty

    da = pd.DataFrame(results_a)[["pmid", "year", score_col]]
    db = pd.DataFrame(results_b)[["pmid", "year", score_col]]
    merged = da.merge(db, on=["pmid", "year"], suffixes=("_a", "_b"))
    if len(merged) < 3:
        return empty

    by_year = {}
    n_by_year = {}
    for year, g in merged.groupby("year"):
        year = int(year)
        n_by_year[year] = int(len(g))
        if len(g) < 3:
            by_year[year] = float("nan")
        else:
            rho, _ = spearmanr(g[f"{score_col}_a"], g[f"{score_col}_b"])
            by_year[year] = float(rho) if rho == rho else float("nan")

    def _weighted(years):
        w, v = [], []
        for year in years:
            rho = by_year[year]
            if np.isfinite(rho):
                w.append(n_by_year[year])
                v.append(rho)
        return float(np.average(v, weights=w)) if v else float("nan")

    all_years = list(by_year.keys())
    stop_years = [y for y in all_years if y not in exclude_years_from_stopping]
    weighted_mean = _weighted(all_years)
    weighted_mean_stop = _weighted(stop_years)

    min_all = [by_year[y] for y in all_years if np.isfinite(by_year[y])]
    min_stop = [by_year[y] for y in stop_years if np.isfinite(by_year[y])]
    minimum_yearly = float(np.min(min_all)) if min_all else float("nan")
    minimum_yearly_stop = float(np.min(min_stop)) if min_stop else float("nan")

    pooled_rho, _ = spearmanr(merged[f"{score_col}_a"], merged[f"{score_col}_b"])
    pooled = float(pooled_rho) if pooled_rho == pooled_rho else float("nan")
    stop_merged = merged[~merged["year"].isin(exclude_years_from_stopping)]
    if len(stop_merged) >= 3:
        pr, _ = spearmanr(stop_merged[f"{score_col}_a"], stop_merged[f"{score_col}_b"])
        pooled_stop = float(pr) if pr == pr else float("nan")
    else:
        pooled_stop = float("nan")

    return {
        "by_year": by_year,
        "n_by_year": n_by_year,
        "weighted_mean": weighted_mean,
        "weighted_mean_stop": weighted_mean_stop,
        "minimum_yearly": minimum_yearly,
        "minimum_yearly_stop": minimum_yearly_stop,
        "pooled": pooled,
        "pooled_stop": pooled_stop,
    }


# ============================================================
# 3. CSR/CSC CONVERSION (Matching Original)
# ============================================================

def edges_to_csr(edges):
    """
    Convert list of hyperedges to CSR format.
    Returns: nodes (flat list), nodes_in (indptr)
    """
    nodes = []
    nodes_in = [0]
    for e in edges:
        nodes.extend(list(e))
        nodes_in.append(len(nodes))
    return np.array(nodes, dtype=np.int32), np.array(nodes_in, dtype=np.int32)


def csr_to_csc(nodes, nodes_in, num_nodes):
    """
    Convert edge-to-node CSR to node-to-edge CSC.
    Returns: edges (which edges contain each node), edges_in (indptr)
    """
    num_edges = len(nodes_in) - 1
    M = ssp.csr_matrix(
        (np.ones(len(nodes), dtype=np.int8), nodes, nodes_in),
        shape=(num_edges, num_nodes)
    )
    M_csc = M.tocsc()
    return M_csc.indices.astype(np.int32), M_csc.indptr.astype(np.int32)


# ============================================================
# 4. NEGATIVE SAMPLING (Matching Original)
# ============================================================

def sample_negative_edges(positive_edges, all_edges_set, node_range):
    """
    Sample negative edges matching original:
    - Same size as corresponding positive edge
    - Must NOT be in all_edges_set
    - Sample from node_range (active nodes for this year)
    """
    negative_edges = []
    node_list = list(node_range)

    for edge in positive_edges:
        size = len(edge)
        while True:
            neg_edge = tuple(sorted(random.sample(node_list, size)))
            if neg_edge not in all_edges_set:
                negative_edges.append(neg_edge)
                break

    return negative_edges


# ============================================================
# 5. GRADIENT COMPUTATION (Matching Original dtheta exactly)
# ============================================================

def compute_gradient_csc(theta, active_map, edges, edges_in, nodes, nodes_in,
                         weights, rand_edges, rand_edges_in, rand_nodes, rand_nodes_in, K):
    """
    Compute gradient matching original CUDA dtheta kernel exactly.
    """
    num_active = len(active_map)
    grad = np.zeros((num_active, K), dtype=np.float64)

    active_to_global = {v: k for k, v in active_map.items()}

    for i_active in range(num_active):
        i_global = active_to_global[i_active]

        for j in edges[edges_in[i_active]:edges_in[i_active + 1]]:
            edge_nodes = nodes[nodes_in[j]:nodes_in[j + 1]]

            p = np.float64(0.0)
            for k in range(K):
                prod = np.float64(1.0)
                for u_active in edge_nodes:
                    u_global = active_to_global[u_active]
                    prod *= np.float64(theta[u_global, k])
                p += prod
            p = max(p, 1e-8)

            for z in range(K):
                dlam = np.float64(1.0)
                for u_active in edge_nodes:
                    if u_active != i_active:
                        u_global = active_to_global[u_active]
                        dlam *= np.float64(theta[u_global, z])

                grad[i_active, z] += weights[j] * dlam / p - dlam

        for j in rand_edges[rand_edges_in[i_active]:rand_edges_in[i_active + 1]]:
            edge_nodes = rand_nodes[rand_nodes_in[j]:rand_nodes_in[j + 1]]

            for z in range(K):
                dlam = np.float64(1.0)
                for u_active in edge_nodes:
                    if u_active != i_active:
                        u_global = active_to_global[u_active]
                        dlam *= np.float64(theta[u_global, z])

                grad[i_active, z] -= dlam

    return grad


# ============================================================
# 6. TENSORFLOW VECTORIZED GRADIENT (GPU-accelerated)
# ============================================================

def pad_edges_for_tf(edges_list):
    """Pad edges to uniform size and create masks."""
    if not edges_list:
        return np.zeros((1, 1), dtype=np.int32), np.zeros((1, 1), dtype=np.float64)

    max_size = max(len(e) for e in edges_list)
    E = len(edges_list)

    edges_padded = np.zeros((E, max_size), dtype=np.int32)
    edges_mask = np.zeros((E, max_size), dtype=np.float64)

    for i, e in enumerate(edges_list):
        edges_padded[i, :len(e)] = e
        edges_mask[i, :len(e)] = 1.0

    return edges_padded, edges_mask


@tf.function(reduce_retracing=True)
def compute_gradient_tf_vectorized(theta_active,
                                   edges_padded, edges_mask, weights,
                                   neg_edges_padded, neg_edges_mask,
                                   num_active, K):
    """
    Fully vectorized TensorFlow gradient computation.
    Matches CUDA gradient structure:
      positive:  w * dlam/lam - dlam
      negative: -dlam
    dlam via leave-one-out cumprod (not divide-out).
    λ via log→sum→exp (intentional stability deviation from plain products).
    Non-finite gradients assert (deliberate deviation: fail loudly).
    """
    # -------------------- POSITIVE EDGES --------------------
    theta_edges = tf.gather(theta_active, edges_padded)
    theta_masked = tf.where(edges_mask[..., None] > 0.5, theta_edges, 1.0)

    # log-space products for stability (intentional deviation from CUDA)
    log_theta = tf.math.log(tf.maximum(theta_masked, 1e-300))
    log_prod = tf.reduce_sum(log_theta, axis=1)
    log_prod = tf.clip_by_value(log_prod, -700, 700)
    prod_full = tf.exp(log_prod)  # [E, K]

    lam = tf.reduce_sum(prod_full, axis=1)
    lam = tf.maximum(lam, 1e-8)

    fwd = tf.math.cumprod(theta_masked, axis=1, exclusive=True)
    rev = tf.reverse(theta_masked, axis=[1])
    bwd = tf.reverse(tf.math.cumprod(rev, axis=1, exclusive=True), axis=[1])
    dlam = fwd * bwd * edges_mask[..., None]

    pos_grad = (weights[:, None, None] * (dlam / lam[:, None, None])) - dlam

    flat_idx = tf.reshape(edges_padded, [-1])
    flat_grad = tf.reshape(pos_grad, [-1, K])
    grad_pos = tf.math.unsorted_segment_sum(flat_grad, flat_idx, num_active)

    # -------------------- NEGATIVE EDGES --------------------
    theta_edges_neg = tf.gather(theta_active, neg_edges_padded)
    theta_masked_neg = tf.where(neg_edges_mask[..., None] > 0.5, theta_edges_neg, 1.0)

    fwd_neg = tf.math.cumprod(theta_masked_neg, axis=1, exclusive=True)
    rev_neg = tf.reverse(theta_masked_neg, axis=[1])
    bwd_neg = tf.reverse(tf.math.cumprod(rev_neg, axis=1, exclusive=True), axis=[1])
    dlam_neg = fwd_neg * bwd_neg * neg_edges_mask[..., None]
    neg_grad = -dlam_neg

    flat_idx_neg = tf.reshape(neg_edges_padded, [-1])
    flat_grad_neg = tf.reshape(neg_grad, [-1, K])
    grad_neg = tf.math.unsorted_segment_sum(flat_grad_neg, flat_idx_neg, num_active)

    grad = grad_pos + grad_neg
    tf.debugging.assert_all_finite(
        grad, "Non-finite gradient encountered — investigate before continuing"
    )
    return grad


def train_model(num_nodes, K, edges_by_year,
                nepochs=12, subepochs=10, batchsize=500, discontinuity=1.0,
                use_tf=True, boundary="copy", gradient_clip="none",
                threshold_by_year=None, run_label="run",
                val_pack=None, all_edges_by_year=None, pmid_edges=None,
                score_col="context_novelty_faithful_pct"):
    """
    Train with fixed-validation early stopping.

    Optimizer: copy boundary, no grad-clip, θ≥THETA_FLOOR, LR=1/(100+r)/(epoch+1).
    After each epoch, monitor weight-normalized val LL, relative theta change,
    and novelty-rank Spearman. Stop after min_epochs when criteria hold for
    `patience` consecutive epochs.
    """
    if boundary not in ("copy", "alias"):
        raise ValueError(f"boundary must be 'copy' or 'alias', got {boundary!r}")
    if gradient_clip not in ("none", "global_norm"):
        raise ValueError(
            f"gradient_clip must be 'none' or 'global_norm', got {gradient_clip!r}"
        )
    if gradient_clip == "global_norm" and threshold_by_year is None:
        raise ValueError("threshold_by_year is required when gradient_clip='global_norm'")
    if val_pack is None:
        raise ValueError("val_pack is required")
    if all_edges_by_year is None:
        all_edges_by_year = edges_by_year
    if pmid_edges is None:
        raise ValueError("pmid_edges is required for novelty-rank early stopping")

    val_edges_by_year = val_pack["val_edges_by_year"]

    thetas = [np.random.dirichlet([0.5] * K, size=num_nodes).astype(np.float64)]
    thetas_by_year = {}
    years = sorted(edges_by_year.keys())

    raw_grad_norms_by_year = {y: [] for y in years}
    n_clipped_by_year = {y: 0 for y in years}
    n_batches_by_year = {y: 0 for y in years}
    final_subepoch_ll_by_year = {y: [] for y in years}
    last_batch_ll = None

    convergence_history = []
    prev_thetas_by_year = None
    prev_novelty_results = None
    prev_val_ll_stop = None
    consecutive_ok = 0
    stopped_early = False
    epochs_run = 0
    best_val_ll = -np.inf
    best_epoch = None
    best_thetas = None

    print(f"\n{'='*70}")
    print(f"TRAINING [{run_label}]: K={K}, max_epochs={nepochs}, "
          f"min_epochs={MIN_EPOCHS}, patience={PATIENCE}, "
          f"subepochs={subepochs}, batch={batchsize}")
    print(f"Boundary: {boundary}  |  Gradient clip: {gradient_clip}")
    print(f"Theta floor: {THETA_FLOOR}  |  LR schedule: {LR_SCHEDULE}")
    print(
        f"Early stop when (×{PATIENCE} consec, epoch≥{MIN_EPOCHS}): "
        f"val_relΔ<{VAL_PLATEAU_REL}, "
        f"median_thetaΔ<{THETA_MEDIAN_MAX}, max_thetaΔ<{THETA_MAX_DIVERGE}, "
        f"wSpearman≥{NOVELTY_WEIGHTED_MIN}, minYearSpearman≥{NOVELTY_YEARLY_MIN}"
    )
    print(f"Backend: {'TensorFlow (vectorized)' if use_tf else 'Python (original)'}")
    print(f"{'='*70}")

    for epoch in range(nepochs):
        print(f"\n=== EPOCH {epoch+1}/{nepochs} ===")
        epoch_final_ll = {y: [] for y in years}

        for t, year in enumerate(years):
            if len(thetas) <= t + 1:
                thetas.append(thetas[-1].copy())

            edges_dict = edges_by_year[year]
            edges_list = list(edges_dict.keys())
            weights_dict = {i: edges_dict[e] for i, e in enumerate(edges_list)}

            active_nodes_set = set()
            for edge in edges_list:
                active_nodes_set.update(edge)
            # Include val nodes so negative sampling / smoothing stay well-defined
            for edge in val_edges_by_year.get(year, {}):
                active_nodes_set.update(edge)
            active_nodes = sorted(active_nodes_set)
            num_active = len(active_nodes)

            global_to_active = {g: a for a, g in enumerate(active_nodes)}
            edges_remapped = [tuple(global_to_active[n] for n in e) for e in edges_list]

            # Reject negatives that are true edges in this year (train ∪ val)
            all_year_edges = set(all_edges_by_year[year].keys())
            all_edges_set = {tuple(global_to_active[n] for n in e)
                            for e in all_year_edges
                            if all(n in global_to_active for n in e)}

            n_edges = len(edges_list)
            start_time = time.time()
            active_nodes_arr = np.array(active_nodes, dtype=np.int32)

            for subepoch in range(subepochs):
                r = (epoch + 1) * (subepoch + 1)
                lr = 1.0 / (100.0 + r) / (epoch + 1)
                is_last_subepoch = (subepoch == subepochs - 1)

                for batch_start in range(0, n_edges, batchsize):
                    batch_indices = range(batch_start, min(batch_start + batchsize, n_edges))
                    batch_edges = [edges_remapped[i] for i in batch_indices]
                    batch_weights = np.array(
                        [weights_dict[i] for i in batch_indices], dtype=np.float64
                    )

                    neg_edges = sample_negative_edges(
                        batch_edges, all_edges_set, range(num_active)
                    )

                    thetas[t + 1] -= lr * (thetas[t + 1] - thetas[t]) / discontinuity

                    if use_tf:
                        edges_padded, edges_mask = pad_edges_for_tf(batch_edges)
                        neg_padded, neg_mask = pad_edges_for_tf(neg_edges)

                        theta_active = thetas[t + 1][active_nodes_arr]

                        theta_tf = tf.constant(theta_active, dtype=tf.float64)
                        edges_tf = tf.constant(edges_padded, dtype=tf.int32)
                        mask_tf = tf.constant(edges_mask, dtype=tf.float64)
                        weights_tf = tf.constant(batch_weights, dtype=tf.float64)
                        neg_tf = tf.constant(neg_padded, dtype=tf.int32)
                        neg_mask_tf = tf.constant(neg_mask, dtype=tf.float64)

                        grad_tf = compute_gradient_tf_vectorized(
                            theta_tf, edges_tf, mask_tf, weights_tf,
                            neg_tf, neg_mask_tf, num_active, K
                        )
                        grad = grad_tf.numpy()
                    else:
                        nodes, nodes_in = edges_to_csr(batch_edges)
                        edges_csc, edges_in = csr_to_csc(nodes, nodes_in, num_active)

                        rand_nodes, rand_nodes_in = edges_to_csr(neg_edges)
                        rand_edges_csc, rand_edges_in = csr_to_csc(
                            rand_nodes, rand_nodes_in, num_active
                        )

                        grad = compute_gradient_csc(
                            thetas[t + 1], global_to_active,
                            edges_csc, edges_in, nodes, nodes_in,
                            batch_weights.astype(np.int32),
                            rand_edges_csc, rand_edges_in, rand_nodes, rand_nodes_in,
                            K
                        )

                    raw_grad_norm = float(np.linalg.norm(grad))
                    raw_grad_norms_by_year[year].append(raw_grad_norm)
                    n_batches_by_year[year] += 1

                    if gradient_clip == "global_norm":
                        thr = threshold_by_year[year]
                        if raw_grad_norm > thr:
                            grad = grad * (thr / raw_grad_norm)
                            n_clipped_by_year[year] += 1

                    if use_tf:
                        thetas[t + 1][active_nodes_arr] += lr * grad
                    else:
                        for i_active, g in enumerate(active_nodes):
                            thetas[t + 1][g] += lr * grad[i_active]

                    thetas[t + 1][active_nodes_arr] = np.maximum(
                        thetas[t + 1][active_nodes_arr], THETA_FLOOR
                    )

                    ep, em = pad_edges_for_tf(batch_edges)
                    np_, nm = pad_edges_for_tf(neg_edges)
                    ll = compute_logPG_vectorized(
                        thetas[t + 1][active_nodes_arr], ep, em, batch_weights, np_, nm
                    )
                    batch_ll = float(ll / len(batch_edges))
                    last_batch_ll = batch_ll
                    if is_last_subepoch:
                        epoch_final_ll[year].append(batch_ll)

            elapsed = time.time() - start_time
            print(
                f"  Year {year}: {n_edges:,} train edges, {num_active:,} nodes, "
                f"log-lik={last_batch_ll:.2f} ({elapsed:.1f}s)"
            )

            thetas_by_year[year] = thetas[t + 1].copy()

        if boundary == "copy":
            thetas[0] = thetas[1].copy()
        else:
            thetas[0] = thetas[1]

        # ---- End-of-epoch convergence monitors ----
        epoch_num = epoch + 1
        val_stats = evaluate_validation_ll(
            thetas_by_year, val_pack, exclude_years=EXCLUDE_YEARS_FROM_STOPPING
        )
        val_ll_all = val_stats["overall"]
        val_ll_stop = val_stats["stop_overall"]
        val_ll_by_year = val_stats["per_year"]

        theta_stats = theta_relative_change_stats(
            thetas_by_year, prev_thetas_by_year,
            exclude_years=EXCLUDE_YEARS_FROM_STOPPING,
        )

        novelty_results = compute_novelty_scores(
            thetas_by_year, pmid_edges, K, quiet=True
        )
        nov_stats = novelty_rank_spearman_stats(
            prev_novelty_results,
            novelty_results,
            score_col=score_col,
            exclude_years_from_stopping=EXCLUDE_YEARS_FROM_STOPPING,
        )

        # Track best checkpoint by stopping-aggregate val LL (higher is better)
        is_best = bool(
            np.isfinite(val_ll_stop) and val_ll_stop > best_val_ll + VAL_IMPROVE_DELTA
        )
        if is_best:
            best_val_ll = float(val_ll_stop)
            best_epoch = epoch_num
            best_thetas = {y: thetas_by_year[y].copy() for y in thetas_by_year}

        if prev_val_ll_stop is None or not np.isfinite(prev_val_ll_stop):
            val_rel = float("inf")
            val_not_worse = True
        else:
            val_rel = abs(val_ll_stop - prev_val_ll_stop) / max(
                abs(prev_val_ll_stop), 1e-12
            )
            # Do not treat a stable-but-worse plateau as success
            det_tol = max(abs(prev_val_ll_stop) * VAL_PLATEAU_REL, 1e-12)
            val_not_worse = bool(val_ll_stop >= prev_val_ll_stop - det_tol)

        val_ok = bool(
            np.isfinite(val_rel)
            and val_rel < VAL_PLATEAU_REL
            and val_not_worse
        )
        theta_ok = bool(
            np.isfinite(theta_stats["median_stop"])
            and theta_stats["median_stop"] < THETA_MEDIAN_MAX
            and np.isfinite(theta_stats["max_stop"])
            and theta_stats["max_stop"] < THETA_MAX_DIVERGE
        )
        ranks_ok = bool(
            np.isfinite(nov_stats["weighted_mean_stop"])
            and nov_stats["weighted_mean_stop"] >= NOVELTY_WEIGHTED_MIN
            and np.isfinite(nov_stats["minimum_yearly_stop"])
            and nov_stats["minimum_yearly_stop"] >= NOVELTY_YEARLY_MIN
        )
        criteria_ok = val_ok and theta_ok and ranks_ok
        if epoch_num >= MIN_EPOCHS and criteria_ok:
            consecutive_ok += 1
        else:
            consecutive_ok = 0
        converged = consecutive_ok >= PATIENCE

        rec = {
            "epoch": epoch_num,
            "val_ll_per_paper": float(val_ll_all) if np.isfinite(val_ll_all) else None,
            "val_ll_per_paper_stop": (
                float(val_ll_stop) if np.isfinite(val_ll_stop) else None
            ),
            "val_ll_total": float(val_stats["total_ll"]),
            "val_total_weight": float(val_stats["total_weight"]),
            "val_ll_by_year": val_ll_by_year,
            "val_rel_change": float(val_rel) if np.isfinite(val_rel) else None,
            "val_not_worse": val_not_worse,
            "is_best_checkpoint": is_best,
            "best_epoch_so_far": best_epoch,
            "theta_rel_by_year": theta_stats["by_year"],
            "theta_rel_median": (
                float(theta_stats["median"]) if np.isfinite(theta_stats["median"]) else None
            ),
            "theta_rel_max": (
                float(theta_stats["max"]) if np.isfinite(theta_stats["max"]) else None
            ),
            "theta_rel_median_stop": (
                float(theta_stats["median_stop"])
                if np.isfinite(theta_stats["median_stop"]) else None
            ),
            "theta_rel_max_stop": (
                float(theta_stats["max_stop"])
                if np.isfinite(theta_stats["max_stop"]) else None
            ),
            "novelty_spearman_by_year": nov_stats["by_year"],
            "novelty_spearman_n_by_year": nov_stats["n_by_year"],
            "novelty_spearman_weighted": (
                float(nov_stats["weighted_mean"])
                if np.isfinite(nov_stats["weighted_mean"]) else None
            ),
            "novelty_spearman_weighted_stop": (
                float(nov_stats["weighted_mean_stop"])
                if np.isfinite(nov_stats["weighted_mean_stop"]) else None
            ),
            "novelty_spearman_min_yearly": (
                float(nov_stats["minimum_yearly"])
                if np.isfinite(nov_stats["minimum_yearly"]) else None
            ),
            "novelty_spearman_min_yearly_stop": (
                float(nov_stats["minimum_yearly_stop"])
                if np.isfinite(nov_stats["minimum_yearly_stop"]) else None
            ),
            "novelty_spearman_pooled": (
                float(nov_stats["pooled"]) if np.isfinite(nov_stats["pooled"]) else None
            ),
            "val_ok": val_ok,
            "theta_ok": theta_ok,
            "ranks_ok": ranks_ok,
            "criteria_ok": criteria_ok,
            "consecutive_ok": consecutive_ok,
            "converged": converged,
        }
        convergence_history.append(rec)
        print(
            f"  CONV epoch {epoch_num}: val_stop={val_ll_stop:.6g} "
            f"val_relΔ={val_rel if np.isfinite(val_rel) else float('nan'):.3g} "
            f"not_worse={val_not_worse} best={is_best} "
            f"theta_medΔ={theta_stats['median_stop'] if np.isfinite(theta_stats['median_stop']) else float('nan'):.3g} "
            f"theta_maxΔ={theta_stats['max_stop'] if np.isfinite(theta_stats['max_stop']) else float('nan'):.3g} "
            f"wSpearman={nov_stats['weighted_mean_stop'] if np.isfinite(nov_stats['weighted_mean_stop']) else float('nan'):.5f} "
            f"minSpearman={nov_stats['minimum_yearly_stop'] if np.isfinite(nov_stats['minimum_yearly_stop']) else float('nan'):.5f} "
            f"| ok={criteria_ok} streak={consecutive_ok}/{PATIENCE}"
        )

        prev_thetas_by_year = {y: thetas_by_year[y].copy() for y in thetas_by_year}
        prev_novelty_results = novelty_results
        prev_val_ll_stop = val_ll_stop
        final_subepoch_ll_by_year = epoch_final_ll
        epochs_run = epoch_num

        if converged:
            stopped_early = True
            print(
                f"\n✓ Early stop at epoch {epochs_run}: "
                f"criteria held for {PATIENCE} consecutive epochs "
                f"(min_epochs={MIN_EPOCHS})"
            )
            break

    # Restore best validation checkpoint (not necessarily the final patience epoch)
    if best_thetas is not None:
        thetas_by_year = best_thetas
        print(
            f"Restored best checkpoint from epoch {best_epoch} "
            f"(val_ll_stop={best_val_ll:.6g})"
        )
    else:
        print("⚠ No best checkpoint recorded; using final-epoch thetas")

    by_year = {}
    for year in years:
        norms = np.asarray(raw_grad_norms_by_year[year], dtype=np.float64)
        n_batches = int(n_batches_by_year[year])
        n_clipped = int(n_clipped_by_year[year]) if gradient_clip == "global_norm" else 0
        thr = None
        if gradient_clip == "global_norm":
            thr = float(threshold_by_year[year])

        theta = thetas_by_year[year]
        ll_list = final_subepoch_ll_by_year[year]
        ll_arr = np.asarray(ll_list, dtype=np.float64) if ll_list else np.array([], dtype=np.float64)
        if len(ll_arr):
            ll_mean = float(np.mean(ll_arr))
            ll_median = float(np.median(ll_arr))
            ll_min = float(np.min(ll_arr))
            ll_max = float(np.max(ll_arr))
            flare = bool(abs(ll_min) > 1000.0 * max(abs(ll_median), 1e-12))
        else:
            ll_mean = ll_median = ll_min = ll_max = float("nan")
            flare = False

        by_year[year] = {
            "raw_grad_norms": norms,
            "n_batches": n_batches,
            "n_clipped": n_clipped,
            "clipped_fraction": float(n_clipped / n_batches) if n_batches else 0.0,
            "threshold": thr,
            "theta_median": float(np.median(theta)),
            "theta_p99": float(np.percentile(theta, 99)),
            "theta_max": float(np.max(theta)),
            "final_subepoch_likelihoods": ll_list,
            "ll_mean": ll_mean,
            "ll_median": ll_median,
            "ll_min": ll_min,
            "ll_max": ll_max,
            "flare": flare,
        }

    diagnostics = {
        "run_label": run_label,
        "boundary": boundary,
        "gradient_clip": gradient_clip,
        "theta_floor": THETA_FLOOR,
        "lr_schedule": LR_SCHEDULE,
        "by_year": by_year,
        "forward_auc": {},
        "convergence": {
            "history": convergence_history,
            "epochs_run": epochs_run,
            "max_epochs": nepochs,
            "min_epochs": MIN_EPOCHS,
            "patience": PATIENCE,
            "stopped_early": stopped_early,
            "converged": bool(convergence_history and convergence_history[-1]["converged"]),
            "best_epoch": best_epoch,
            "best_val_ll_stop": (
                float(best_val_ll) if np.isfinite(best_val_ll) and best_thetas is not None
                else None
            ),
            "restored_best_checkpoint": best_thetas is not None,
            "criteria": {
                "val_plateau_rel": VAL_PLATEAU_REL,
                "val_improve_delta": VAL_IMPROVE_DELTA,
                "theta_median_max": THETA_MEDIAN_MAX,
                "theta_max_diverge": THETA_MAX_DIVERGE,
                "novelty_weighted_min": NOVELTY_WEIGHTED_MIN,
                "novelty_yearly_min": NOVELTY_YEARLY_MIN,
                "exclude_years_from_stopping": sorted(EXCLUDE_YEARS_FROM_STOPPING),
                "val_frac": VAL_FRAC,
                "validation_rng_seed": VALIDATION_RNG_SEED,
                "theta_floor": THETA_FLOOR,
                "lr_schedule": LR_SCHEDULE,
            },
        },
    }
    return thetas_by_year, diagnostics


def compute_logPG_vectorized(theta_active, edges_padded, edges_mask, weights,
                              neg_padded, neg_mask):
    """
    Vectorized NumPy logPG:
      sum_pos [ w log λ(e) - λ(e) ]  +  sum_neg [ -λ(e) ]

    Positive edges with lam < 1e-15 contribute 0 (original p_pos zero-guard).
    Negative branch has no floor/cap (matches original p_neg).
    """
    th_pos = theta_active[edges_padded]
    th_pos = np.where(edges_mask[..., None] > 0.5, th_pos, 1.0)
    log_th = np.log(np.maximum(th_pos, 1e-300))
    log_prod = np.sum(log_th, axis=1)
    log_prod = np.clip(log_prod, -700, 700)
    max_log = np.max(log_prod, axis=1, keepdims=True)
    lam_pos = np.exp(max_log[:, 0]) * np.sum(np.exp(log_prod - max_log), axis=1)

    valid = lam_pos >= 1e-15
    ll = np.sum(
        weights * np.where(valid, np.log(np.maximum(lam_pos, 1e-300)), 0.0)
        - np.where(valid, lam_pos, 0.0)
    )

    th_neg = theta_active[neg_padded]
    th_neg = np.where(neg_mask[..., None] > 0.5, th_neg, 1.0)
    log_th_neg = np.log(np.maximum(th_neg, 1e-300))
    log_prod_neg = np.sum(log_th_neg, axis=1)
    log_prod_neg = np.clip(log_prod_neg, -700, 700)
    max_log_neg = np.max(log_prod_neg, axis=1, keepdims=True)
    lam_neg = np.exp(max_log_neg[:, 0]) * np.sum(np.exp(log_prod_neg - max_log_neg), axis=1)

    ll -= np.sum(lam_neg)
    return ll


# ============================================================
# 7. FORWARD AUC
# ============================================================

def edge_propensity(theta, edge):
    """Model propensity used for forward AUC (product form, floor 1e-8)."""
    return max(theta[list(edge), :].prod(axis=0).sum(), 1e-8)


def compute_forward_auc(thetas_by_year, edges_by_year, N,
                        n_pos=1000, n_repeats=10, seed=42):
    """
    Annual forward AUC: score year y with theta from prior year.

    - Up to n_pos unique observed hyperedges (ignore Counter multiplicity)
    - Negatives same size from range(N), rejected if observed in year y
    - Win if positive_propensity >= negative_propensity
    - Mean/std over n_repeats
    """
    years = sorted(thetas_by_year.keys())
    forward_auc = {}
    rng = random.Random(seed)

    print("\nComputing annual forward AUC...")
    for i, year in enumerate(years):
        if i == 0:
            continue
        prev_year = years[i - 1]
        theta = thetas_by_year[prev_year]
        observed = list(edges_by_year[year].keys())
        observed_set = set(observed)
        if not observed:
            continue

        n_sample = min(n_pos, len(observed))
        node_list = list(range(N))

        aucs = []
        for _ in range(n_repeats):
            positives = rng.sample(observed, n_sample)
            wins = 0
            for edge in positives:
                size = len(edge)
                while True:
                    neg = tuple(sorted(rng.sample(node_list, size)))
                    if neg not in observed_set:
                        break
                pos_p = edge_propensity(theta, edge)
                neg_p = edge_propensity(theta, neg)
                if pos_p >= neg_p:
                    wins += 1
            aucs.append(wins / n_sample)

        forward_auc[year] = {
            "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs, ddof=0)),
            "n_pos": n_sample,
        }
        print(
            f"  Year {year} (theta from {prev_year}): "
            f"AUC={forward_auc[year]['mean']:.4f}±{forward_auc[year]['std']:.4f} "
            f"(n={n_sample})"
        )

    return forward_auc


def thresholds_from_baseline_diagnostics(diagnostics, percentile=99.5):
    """Per-year clipping thresholds from baseline raw gradient-norm distributions."""
    threshold_by_year = {}
    for year, yd in diagnostics["by_year"].items():
        norms = np.asarray(yd["raw_grad_norms"], dtype=np.float64)
        if len(norms) == 0:
            raise ValueError(f"No gradient norms recorded for year {year}")
        threshold_by_year[year] = float(np.percentile(norms, percentile))
    return threshold_by_year


# ============================================================
# 8. NOVELTY SCORING
# ============================================================

def _within_year_percentile(values):
    """Percentile rank in [0, 100] within the given 1-d array (ties averaged)."""
    s = pd.Series(values)
    return s.rank(method="average", pct=True).to_numpy() * 100.0


def compute_novelty_scores(thetas, pmid_edges, K, quiet=False):
    """
    Score papers with prior-year model (largest y < paper year).

    Returns list of dicts with raw and faithful novelty plus within-year
    percentile ranks. First year skipped (no prior model).
    """
    results = []
    years_sorted = sorted(thetas.keys())

    by_year = defaultdict(list)
    for pmid, year, edge in pmid_edges:
        by_year[year].append((pmid, edge))

    if not quiet:
        print("\nComputing novelty scores...")
        print("  (prior-year model; first year skipped — no out-of-sample prior)")

    for year in sorted(by_year.keys()):
        items = by_year[year]
        priors = [y for y in years_sorted if y < year]
        if not priors:
            if not quiet:
                print(f"  Year {year}: skipped ({len(items):,} papers; no prior model)")
            continue
        theta = thetas[max(priors)]

        edges = [edge for _, edge in items]
        pmids = [pmid for pmid, _ in items]
        sizes = [len(e) for e in edges]
        max_size = max(sizes)
        E = len(edges)

        padded = np.zeros((E, max_size), dtype=np.int32)
        mask = np.zeros((E, max_size), dtype=np.float64)
        for i, e in enumerate(edges):
            padded[i, :len(e)] = e
            mask[i, :len(e)] = 1.0

        th = theta[padded]
        th = np.where(mask[..., None] > 0.5, th, 1.0)
        log_th = np.log(np.maximum(th, 1e-300))
        log_prod = np.sum(log_th, axis=1)
        log_prod = np.clip(log_prod, -700, 700)
        max_log = np.max(log_prod, axis=1, keepdims=True)
        lam_unfloored = np.exp(max_log[:, 0]) * np.sum(np.exp(log_prod - max_log), axis=1)

        log_lambda = np.log(np.maximum(lam_unfloored, 1e-300))
        novelty_raw = -log_lambda

        lam_faithful = np.maximum(lam_unfloored, 1e-8)
        novelty_faithful = -np.log(lam_faithful)

        keep = np.isfinite(novelty_faithful)
        raw_kept = novelty_raw[keep]
        faith_kept = novelty_faithful[keep]
        raw_pct = _within_year_percentile(raw_kept)
        faith_pct = _within_year_percentile(faith_kept)

        kept_idx = np.where(keep)[0]
        for j, i in enumerate(kept_idx):
            results.append({
                "pmid": pmids[i],
                "year": year,
                "context_novelty_raw": float(novelty_raw[i]),
                "context_novelty_faithful": float(novelty_faithful[i]),
                "context_novelty": float(novelty_faithful[i]),
                "context_novelty_raw_pct": float(raw_pct[j]),
                "context_novelty_faithful_pct": float(faith_pct[j]),
                "num_journals": sizes[i],
            })

        if not quiet:
            print(f"  Year {year}: {keep.sum():,} papers scored (using model from {max(priors)})")

    if not quiet:
        print(f"  ✓ Scored {len(results):,} papers total")
    return results


# ============================================================
# 9. RUN ORCHESTRATION
# ============================================================

def set_seeds(seed: int) -> None:
    """Local reproducibility only — does not match original CUDA atomics."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.config.experimental.enable_op_determinism()


def save_run_outputs(run_label, out_df, thetas, diagnostics, j2i, i2j, K,
                     profile, seed, hp, boundary, gradient_clip):
    tag = f"{run_label}_seed{seed}"
    csv_path = OUT_DIR / f"context_novelty_evans_shi_{tag}.csv"
    theta_path = OUT_DIR / f"theta_context_evans_shi_{tag}.pkl"
    diag_path = OUT_DIR / f"diagnostics_context_{tag}.pkl"

    out_df.to_csv(csv_path, index=False)
    with open(theta_path, "wb") as f:
        pickle.dump({
            "thetas": thetas,
            "journal_to_id": j2i,
            "id_to_journal": i2j,
            "K": K,
            "profile": profile,
            "seed": seed,
            "hyperparams": hp,
            "run_label": run_label,
            "boundary": boundary,
            "gradient_clip": gradient_clip,
        }, f)
    with open(diag_path, "wb") as f:
        pickle.dump(diagnostics, f)

    print(f"\n→ {csv_path}")
    print(f"→ {theta_path}")
    print(f"→ {diag_path}")
    return csv_path, theta_path, diag_path


def run_one_config(run_label, N, K, val_pack, all_edges_by_year, pmid_edges,
                   j2i, i2j, hp, profile, seed):
    cfg = RUN_CONFIGS[run_label]
    boundary = cfg["boundary"]
    gradient_clip = cfg["gradient_clip"]
    train_edges_by_year = val_pack["train_edges_by_year"]

    print("\n" + "#" * 70)
    print(f"# RUN: {run_label}  seed={seed}")
    print(f"# boundary={boundary}  gradient_clip={gradient_clip}")
    print(f"# theta_floor={THETA_FLOOR}  lr={LR_SCHEDULE}")
    print("#" * 70)

    set_seeds(seed)

    thetas, diagnostics = train_model(
        N, K, train_edges_by_year,
        nepochs=hp["nepochs"],
        subepochs=hp["subepochs"],
        batchsize=hp["batchsize"],
        discontinuity=1.0,
        use_tf=True,
        boundary=boundary,
        gradient_clip=gradient_clip,
        threshold_by_year=None,
        run_label=f"{run_label}_seed{seed}",
        val_pack=val_pack,
        all_edges_by_year=all_edges_by_year,
        pmid_edges=pmid_edges,
        score_col="context_novelty_faithful_pct",
    )

    # Forward AUC on all observed edges (train ∪ val) for comparability
    diagnostics["forward_auc"] = compute_forward_auc(
        thetas, all_edges_by_year, N, n_pos=1000, n_repeats=10, seed=seed
    )
    diagnostics["profile"] = profile
    diagnostics["seed"] = seed
    diagnostics["hyperparams"] = hp

    results = compute_novelty_scores(thetas, pmid_edges, K, quiet=False)
    out = pd.DataFrame(results)
    col_order = [
        "pmid", "year",
        "context_novelty_raw", "context_novelty_faithful", "context_novelty",
        "context_novelty_raw_pct", "context_novelty_faithful_pct",
        "num_journals",
    ]
    out = out[col_order]

    save_run_outputs(
        run_label, out, thetas, diagnostics, j2i, i2j, K,
        profile, seed, hp, boundary, gradient_clip,
    )

    conv = diagnostics.get("convergence", {})
    print("\n" + "=" * 70)
    print(f"SUMMARY [{run_label} seed={seed}]")
    print("=" * 70)
    print(f"Papers scored: {len(out):,}")
    print(
        f"Epochs run: {conv.get('epochs_run')} / {conv.get('max_epochs')} "
        f"(stopped_early={conv.get('stopped_early')}, converged={conv.get('converged')})"
    )
    if len(out):
        print(f"Mean novelty (faithful):  {out['context_novelty_faithful'].mean():.4f}")
        print(f"Std novelty (faithful):   {out['context_novelty_faithful'].std():.4f}")
        flares = [y for y, yd in diagnostics["by_year"].items() if yd["flare"]]
        print(f"Years with likelihood flare: {flares if flares else 'none'}")

    return thetas, diagnostics, out


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Context novelty — stronger epoch LR anneal probe "
            f"(copy, no grad-clip, lr={LR_SCHEDULE})"
        )
    )
    ap.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="convergence",
        help="default=convergence (K=20, max_epochs=12, batch=500)",
    )
    ap.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=DEFAULT_SEEDS,
        help=f"Seeds to run (default: {DEFAULT_SEEDS})",
    )
    ap.add_argument("--input", default=DEFAULT_INPUT)
    args = ap.parse_args()

    hp = PROFILES[args.profile]
    start = time.time()
    run_label = "copy_lr_epoch_anneal"

    print("=" * 70)
    print("CONTEXT NOVELTY - stronger epoch LR anneal probe")
    print("=" * 70)
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"Profile: {args.profile}  {hp}")
    print(f"Seeds: {args.seeds}")
    print(
        f"Config: boundary=copy  gradient_clip=none  "
        f"theta_floor={THETA_FLOOR}  lr={LR_SCHEDULE}"
    )
    print(
        f"Early-stop: min_epochs={MIN_EPOCHS}, patience={PATIENCE}, "
        f"val_rel<{VAL_PLATEAU_REL}, median_thetaΔ<{THETA_MEDIAN_MAX}, "
        f"max_thetaΔ<{THETA_MAX_DIVERGE}, wSpearman≥{NOVELTY_WEIGHTED_MIN}, "
        f"minYearSpearman≥{NOVELTY_YEARLY_MIN}"
    )
    print(f"Validation RNG seed: {VALIDATION_RNG_SEED}")
    print(f"Output dir: {OUT_DIR}")

    df = load_reference_csv(args.input)
    j2i, i2j = build_journal_index(df)
    all_edges_by_year, pmid_edges = build_edges_by_year(df, j2i)

    N = len(j2i)
    K = hp["K"]

    print("\nFixed validation pack (shared across all seeds/epochs):")
    val_pack = build_fixed_validation_pack(
        pmid_edges, all_edges_by_year, N,
        val_frac=VAL_FRAC, validation_rng_seed=VALIDATION_RNG_SEED,
    )
    pack_path = OUT_DIR / "validation_pack_context.pkl"
    with open(pack_path, "wb") as f:
        pickle.dump(val_pack, f)
    print(f"→ {pack_path}")

    print(f"\nModel: N={N} nodes (journals), K={K} blocks")
    print("Dirichlet init, NO normalization, CSR/CSC, atomic max")

    for seed in args.seeds:
        run_one_config(
            run_label, N, K, val_pack, all_edges_by_year, pmid_edges,
            j2i, i2j, hp, args.profile, seed,
        )

    print(f"\n✓ Total runtime: {time.time() - start:.1f} seconds")
    print("Compare seeds with: python compare_context_evans_shi_runs.py")


if __name__ == "__main__":
    main()
