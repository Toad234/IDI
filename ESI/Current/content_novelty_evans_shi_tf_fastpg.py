#!/usr/bin/env python
"""
Evans & Shi Hypergraph Novelty - CONTENT VERSION (MeSH Terms)
TensorFlow port of the original CUDA estimate/evaluate pipeline.

Three controlled runs (replication profile by default):
  1. primary_baseline      — copy boundary, no gradient clip
  2. stability_test        — copy boundary, year-calibrated global-norm clip
  3. literal_reproduction  — alias boundary, no gradient clip

Unchanged from the faithful port:
- Gradient: w * dlam/p - dlam (pos), -dlam (neg); leave-one-out dlam
- LR = 1/(100+r); training negative sampling; theta floor 0.001
- Temporal smoothing; prior-year novelty scoring; novelty calculation
- Propensity floor 1e-8; logPG zeros edges with lam < 1e-15
- NO row normalization; CSR/CSC; hyperedge node-ID dedupe

Deliberate deviations:
- λ / edge products use log→sum→exp for stability (CUDA used plain float64
  running products)
- tf.debugging.assert_all_finite on gradients (original had no NaN handling;
  we fail loudly instead of silently zeroing)
- --profile adapted uses larger hyperparameters than the MeSH notebook
- TF/Python seeding makes *our* runs reproducible; it does NOT reproduce
  original CUDA atomic non-determinism or published paper numbers.

Default --profile replication: K=20, nepochs=5, subepochs=10, batchsize=1000
Adapted profile:               K=30, nepochs=7, subepochs=20, batchsize=3000

Reference: Evans & Shi hypergraph block model for MEDLINE terms
Input: standardized_pmid_term.csv (term_* columns)
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import tensorflow as tf
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import scipy.sparse as ssp
import time
import pickle
import random

# ============================================================
# HYPERPARAMETER PROFILES
# ============================================================

PROFILES = {
    "replication": dict(K=20, nepochs=5, subepochs=10, batchsize=1000),
    "adapted": dict(K=30, nepochs=7, subepochs=20, batchsize=3000),
}

RUN_CONFIGS = {
    "primary_baseline": dict(boundary="copy", gradient_clip="none"),
    "stability_test": dict(boundary="copy", gradient_clip="global_norm"),
    "literal_reproduction": dict(boundary="alias", gradient_clip="none"),
}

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

def load_terms_csv(path):
    print("Loading CSV...")
    df = pd.read_csv(path, dtype=str, low_memory=False)
    df["year"] = df["year"].astype(int)

    term_cols = [c for c in df.columns if c.startswith("term_")]

    print("Extracting term lists...")
    term_data = df[term_cols].values
    terms_list = []
    for i in range(len(term_data)):
        row = term_data[i]
        ts = [v.lower().strip() for v in row if isinstance(v, str) and v.strip()]
        terms_list.append(ts)

    return pd.DataFrame({
        "pmid": df["pmid"],
        "year": df["year"],
        "terms": terms_list
    })


# ============================================================
# 2. BUILD HYPERGRAPH
# ============================================================

def build_term_index(df):
    all_terms = set()
    for ts in df["terms"]:
        all_terms.update(ts)

    term_to_id = {t: i for i, t in enumerate(sorted(all_terms))}
    id_to_term = {i: t for t, i in term_to_id.items()}

    print(f"Total unique terms: {len(term_to_id)}")
    return term_to_id, id_to_term


def build_edges_by_year(df, term_to_id):
    """Build hyperedge counts by year, and track pmid->edge mapping.

    Node IDs are deduplicated within each hyperedge (set then sort), matching
    the original sparse incidence matrix which returns each column once.
    """
    edges_by_year = defaultdict(Counter)
    pmid_edges = []

    pmids = df["pmid"].values
    years = df["year"].values
    terms_col = df["terms"].values

    for i in range(len(pmids)):
        node_ids = tuple(sorted({term_to_id[t] for t in terms_col[i]}))
        if len(node_ids) >= 2:
            edges_by_year[years[i]][node_ids] += 1
            pmid_edges.append((pmids[i], years[i], node_ids))

    print(f"Years: {min(edges_by_year)}–{max(edges_by_year)}")
    return edges_by_year, pmid_edges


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
                nepochs=5, subepochs=10, batchsize=1000, discontinuity=1.0,
                use_tf=True, boundary="copy", gradient_clip="none",
                threshold_by_year=None, run_label="run"):
    """
    Train the hypergraph model.

    Matches original estimate() update structure:
    - thetas list, one array per year; seed by copy of previous year
    - updates and temporal smoothing on thetas[t] toward thetas[t-1]
    - epoch-end boundary: copy or alias of thetas[1] onto thetas[0]
    - logPG accumulated inside every batch
    - theta lower bound enforced with np.maximum (CUDA atomic max analogue)

    Optional year-calibrated global-norm gradient clipping for stability tests.
    Returns (thetas_by_year, diagnostics).
    """
    if boundary not in ("copy", "alias"):
        raise ValueError(f"boundary must be 'copy' or 'alias', got {boundary!r}")
    if gradient_clip not in ("none", "global_norm"):
        raise ValueError(
            f"gradient_clip must be 'none' or 'global_norm', got {gradient_clip!r}"
        )
    if gradient_clip == "global_norm" and threshold_by_year is None:
        raise ValueError("threshold_by_year is required when gradient_clip='global_norm'")

    # thetas[0] = temporal prior; year position t uses thetas[t+1]
    thetas = [np.random.dirichlet([0.5] * K, size=num_nodes).astype(np.float64)]
    thetas_by_year = {}
    years = sorted(edges_by_year.keys())

    # Per-year accumulators (across all epochs)
    raw_grad_norms_by_year = {y: [] for y in years}
    n_clipped_by_year = {y: 0 for y in years}
    n_batches_by_year = {y: 0 for y in years}
    final_subepoch_ll_by_year = {y: [] for y in years}
    last_batch_ll = None

    print(f"\n{'='*70}")
    print(f"TRAINING [{run_label}]: K={K}, epochs={nepochs}, "
          f"subepochs={subepochs}, batch={batchsize}")
    print(f"Boundary: {boundary}  |  Gradient clip: {gradient_clip}")
    print(f"Backend: {'TensorFlow (vectorized)' if use_tf else 'Python (original)'}")
    print(f"{'='*70}")

    for epoch in range(nepochs):
        print(f"\n=== EPOCH {epoch+1}/{nepochs} ===")

        for t, year in enumerate(years):
            if len(thetas) <= t + 1:
                thetas.append(thetas[-1].copy())

            edges_dict = edges_by_year[year]
            edges_list = list(edges_dict.keys())
            weights_dict = {i: edges_dict[e] for i, e in enumerate(edges_list)}

            active_nodes_set = set()
            for edge in edges_list:
                active_nodes_set.update(edge)
            active_nodes = sorted(active_nodes_set)
            num_active = len(active_nodes)

            global_to_active = {g: a for a, g in enumerate(active_nodes)}
            edges_remapped = [tuple(global_to_active[n] for n in e) for e in edges_list]

            n_edges = len(edges_list)
            start_time = time.time()

            all_edges_set = set(edges_remapped)
            active_nodes_arr = np.array(active_nodes, dtype=np.int32)

            for subepoch in range(subepochs):
                r = (epoch + 1) * (subepoch + 1)
                lr = 1.0 / (100.0 + r)
                is_final_subepoch = (
                    epoch == nepochs - 1 and subepoch == subepochs - 1
                )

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
                        thetas[t + 1][active_nodes_arr], 0.001
                    )

                    ep, em = pad_edges_for_tf(batch_edges)
                    np_, nm = pad_edges_for_tf(neg_edges)
                    ll = compute_logPG_vectorized(
                        thetas[t + 1][active_nodes_arr], ep, em, batch_weights, np_, nm
                    )
                    batch_ll = float(ll / len(batch_edges))
                    last_batch_ll = batch_ll
                    if is_final_subepoch:
                        final_subepoch_ll_by_year[year].append(batch_ll)

            elapsed = time.time() - start_time
            print(
                f"  Year {year}: {n_edges:,} edges, {num_active:,} nodes, "
                f"log-lik={last_batch_ll:.2f} ({elapsed:.1f}s)"
            )

            thetas_by_year[year] = thetas[t + 1].copy()

        if boundary == "copy":
            thetas[0] = thetas[1].copy()
        else:
            thetas[0] = thetas[1]

    # Assemble per-year diagnostics
    by_year = {}
    for year in years:
        norms = np.asarray(raw_grad_norms_by_year[year], dtype=np.float64)
        n_batches = int(n_batches_by_year[year])
        n_clipped = int(n_clipped_by_year[year]) if gradient_clip == "global_norm" else 0
        thr = None
        if gradient_clip == "global_norm":
            thr = float(threshold_by_year[year])
        elif threshold_by_year is not None and year in threshold_by_year:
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
        "by_year": by_year,
        "forward_auc": {},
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


def compute_novelty_scores(thetas, pmid_edges, K):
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

    print("\nComputing novelty scores...")
    print("  (prior-year model; first year skipped — no out-of-sample prior)")

    for year in sorted(by_year.keys()):
        items = by_year[year]
        priors = [y for y in years_sorted if y < year]
        if not priors:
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

        # Unfloored (diagnostics): 1e-300 only avoids log(0) crash
        log_lambda = np.log(np.maximum(lam_unfloored, 1e-300))
        novelty_raw = -log_lambda

        # Faithful: floor matches gradient / evaluate.py ph() at 1e-8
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
                "content_novelty_raw": float(novelty_raw[i]),
                "content_novelty_faithful": float(novelty_faithful[i]),
                "content_novelty": float(novelty_faithful[i]),
                "content_novelty_raw_pct": float(raw_pct[j]),
                "content_novelty_faithful_pct": float(faith_pct[j]),
                "num_terms": sizes[i],
            })

        print(f"  Year {year}: {keep.sum():,} papers scored (using model from {max(priors)})")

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


def save_run_outputs(run_label, out_df, thetas, diagnostics, t2i, i2t, K,
                     profile, seed, hp, boundary, gradient_clip):
    csv_path = f"content_novelty_evans_shi_{run_label}.csv"
    theta_path = f"theta_content_evans_shi_{run_label}.pkl"
    diag_path = f"diagnostics_content_{run_label}.pkl"

    out_df.to_csv(csv_path, index=False)
    with open(theta_path, "wb") as f:
        pickle.dump({
            "thetas": thetas,
            "term_to_id": t2i,
            "id_to_term": i2t,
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


def run_one_config(run_label, N, K, edges_by_year, pmid_edges, t2i, i2t,
                   hp, profile, seed, threshold_by_year=None):
    cfg = RUN_CONFIGS[run_label]
    boundary = cfg["boundary"]
    gradient_clip = cfg["gradient_clip"]

    print("\n" + "#" * 70)
    print(f"# RUN: {run_label}")
    print(f"# boundary={boundary}  gradient_clip={gradient_clip}")
    print("#" * 70)

    set_seeds(seed)

    thetas, diagnostics = train_model(
        N, K, edges_by_year,
        nepochs=hp["nepochs"],
        subepochs=hp["subepochs"],
        batchsize=hp["batchsize"],
        discontinuity=1.0,
        use_tf=True,
        boundary=boundary,
        gradient_clip=gradient_clip,
        threshold_by_year=threshold_by_year,
        run_label=run_label,
    )

    diagnostics["forward_auc"] = compute_forward_auc(
        thetas, edges_by_year, N, n_pos=1000, n_repeats=10, seed=seed
    )
    diagnostics["profile"] = profile
    diagnostics["seed"] = seed
    diagnostics["hyperparams"] = hp
    if threshold_by_year is not None and gradient_clip == "global_norm":
        diagnostics["threshold_by_year"] = {
            y: float(v) for y, v in threshold_by_year.items()
        }

    results = compute_novelty_scores(thetas, pmid_edges, K)
    out = pd.DataFrame(results)
    col_order = [
        "pmid", "year",
        "content_novelty_raw", "content_novelty_faithful", "content_novelty",
        "content_novelty_raw_pct", "content_novelty_faithful_pct",
        "num_terms",
    ]
    out = out[col_order]

    save_run_outputs(
        run_label, out, thetas, diagnostics, t2i, i2t, K,
        profile, seed, hp, boundary, gradient_clip,
    )

    print("\n" + "=" * 70)
    print(f"SUMMARY [{run_label}]")
    print("=" * 70)
    print(f"Papers scored: {len(out):,}")
    if len(out):
        print(f"Mean novelty (faithful):  {out['content_novelty_faithful'].mean():.4f}")
        print(f"Std novelty (faithful):   {out['content_novelty_faithful'].std():.4f}")
        flares = [y for y, yd in diagnostics["by_year"].items() if yd["flare"]]
        print(f"Years with likelihood flare: {flares if flares else 'none'}")

    return thetas, diagnostics, out


def main():
    ap = argparse.ArgumentParser(description="Content novelty — Evans & Shi TF port")
    ap.add_argument(
        "--profile",
        choices=list(PROFILES.keys()),
        default="replication",
        help="replication = notebook MeSH hypers; adapted = larger K/epochs/batch",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", default="standardized_pmid_term.csv")
    ap.add_argument(
        "--runs",
        choices=["all", "primary_baseline", "stability_test", "literal_reproduction"],
        default="all",
        help="Which controlled run(s) to execute (default: all three)",
    )
    args = ap.parse_args()

    hp = PROFILES[args.profile]
    start = time.time()

    print("=" * 70)
    print("CONTENT NOVELTY - Evans & Shi (TF port) — three-run experiment")
    print("=" * 70)
    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"Profile: {args.profile}  {hp}")
    print(f"Seed: {args.seed}  (local TF reproducibility only; not CUDA-bitmatch)")
    print(f"Runs: {args.runs}")

    df = load_terms_csv(args.input)
    t2i, i2t = build_term_index(df)
    edges_by_year, pmid_edges = build_edges_by_year(df, t2i)

    N = len(t2i)
    K = hp["K"]

    print(f"\nModel: N={N} nodes (terms), K={K} blocks")
    print("Dirichlet init, NO normalization, CSR/CSC, atomic max")

    want = (
        list(RUN_CONFIGS.keys())
        if args.runs == "all"
        else [args.runs]
    )

    baseline_diagnostics = None
    threshold_by_year = None

    if "stability_test" in want:
        # Need baseline norms for calibrated thresholds
        if "primary_baseline" not in want:
            diag_path = "diagnostics_content_primary_baseline.pkl"
            if not os.path.exists(diag_path):
                raise FileNotFoundError(
                    f"stability_test requires baseline diagnostics at {diag_path}. "
                    "Run primary_baseline first (or use --runs all)."
                )
            with open(diag_path, "rb") as f:
                baseline_diagnostics = pickle.load(f)
            threshold_by_year = thresholds_from_baseline_diagnostics(baseline_diagnostics)
            print("\nLoaded baseline diagnostics for calibrated thresholds:")
            for y in sorted(threshold_by_year):
                print(f"  year {y}: threshold={threshold_by_year[y]:.6g}")

    for run_label in want:
        thr = None
        if run_label == "stability_test":
            if threshold_by_year is None:
                if baseline_diagnostics is None:
                    raise RuntimeError("Internal error: missing baseline for thresholds")
                threshold_by_year = thresholds_from_baseline_diagnostics(
                    baseline_diagnostics
                )
            thr = threshold_by_year

        thetas, diagnostics, out = run_one_config(
            run_label, N, K, edges_by_year, pmid_edges, t2i, i2t,
            hp, args.profile, args.seed, threshold_by_year=thr,
        )

        if run_label == "primary_baseline":
            baseline_diagnostics = diagnostics
            threshold_by_year = thresholds_from_baseline_diagnostics(diagnostics)
            # Persist thresholds into baseline diagnostics for the comparison report
            diagnostics["threshold_by_year"] = {
                y: float(v) for y, v in threshold_by_year.items()
            }
            for year, thr_y in threshold_by_year.items():
                diagnostics["by_year"][year]["threshold"] = float(thr_y)
            with open("diagnostics_content_primary_baseline.pkl", "wb") as f:
                pickle.dump(diagnostics, f)
            print("\nCalibrated clipping thresholds (p99.5 of baseline raw norms):")
            for y in sorted(threshold_by_year):
                print(f"  year {y}: {threshold_by_year[y]:.6g}")

    print(f"\n✓ Total runtime: {time.time() - start:.1f} seconds")
    print("Compare runs with: python compare_content_evans_shi_runs.py")


if __name__ == "__main__":
    main()
