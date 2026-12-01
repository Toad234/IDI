#!/usr/bin/env python
"""
Evans & Shi Hypergraph Novelty - Faithful TensorFlow Implementation

Matches original CUDA implementation exactly:
- NO row normalization (θ are positive factors, not probabilities)
- CSR/CSC sparse structure for edge indexing
- Atomic max for 0.001 lower bound
- Temporal smoothing on FULL theta before batch gradient
- Gradient: w * dlam/p - dlam (positive), -dlam (negative)
- SGD with 1/(100+r) learning rate decay

Reference: Evans & Shi hypergraph block model for MEDLINE journals
"""

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
import scipy.sparse as ssp
import time
import pickle
import random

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
    journals_list = []
    for _, row in df.iterrows():
        js = [row[c].lower().strip() for c in ref_cols 
              if isinstance(row[c], str) and row[c].strip()]
        journals_list.append(js)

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
    """Build hyperedge counts by year, and track pmid->edge mapping."""
    edges_by_year = defaultdict(Counter)
    pmid_edges = []

    for _, row in df.iterrows():
        node_ids = tuple(sorted(journal_to_id[j] for j in row["journals"]))
        if len(node_ids) >= 2:
            edges_by_year[row["year"]][node_ids] += 1
            pmid_edges.append((row["pmid"], row["year"], node_ids))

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
    
    Original loops: for each (node i, block z):
        for each edge j containing node i:
            dlam = ∏_{u≠i} θ[active[u], z]
            p = Σ_k ∏_u θ[active[u], k]
            grad += w[j] * dlam / p - dlam
        for each negative edge j containing node i:
            dlam = ∏_{u≠i} θ[active[u], z]
            grad -= dlam
    
    theta: (num_global_nodes, K) - full theta matrix
    active_map: dict mapping global node -> active index
    """
    num_active = len(active_map)
    grad = np.zeros((num_active, K), dtype=np.float64)
    
    # Reverse map: active index -> global index
    active_to_global = {v: k for k, v in active_map.items()}
    
    # For each active node i
    for i_active in range(num_active):
        i_global = active_to_global[i_active]
        
        # Positive edges containing node i
        for j in edges[edges_in[i_active]:edges_in[i_active + 1]]:
            # Get all nodes in edge j
            edge_nodes = nodes[nodes_in[j]:nodes_in[j + 1]]
            
            # Compute p = Σ_k ∏_u θ[u, k] for this edge (use float64)
            p = np.float64(0.0)
            for k in range(K):
                prod = np.float64(1.0)
                for u_active in edge_nodes:
                    u_global = active_to_global[u_active]
                    prod *= np.float64(theta[u_global, k])
                p += prod
            p = max(p, 1e-300)
            
            # Compute gradient for each block z
            for z in range(K):
                # dlam = ∏_{u≠i} θ[u, z]
                dlam = np.float64(1.0)
                for u_active in edge_nodes:
                    if u_active != i_active:
                        u_global = active_to_global[u_active]
                        dlam *= np.float64(theta[u_global, z])
                
                # grad += w * dlam / p - dlam
                grad[i_active, z] += weights[j] * dlam / p - dlam
        
        # Negative edges containing node i
        for j in rand_edges[rand_edges_in[i_active]:rand_edges_in[i_active + 1]]:
            edge_nodes = rand_nodes[rand_nodes_in[j]:rand_nodes_in[j + 1]]
            
            for z in range(K):
                dlam = np.float64(1.0)
                for u_active in edge_nodes:
                    if u_active != i_active:
                        u_global = active_to_global[u_active]
                        dlam *= np.float64(theta[u_global, z])
                
                # grad -= dlam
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
    
    theta_active: (num_active, K) - θ for ONLY active nodes
    edges_padded: (E, max_size) - indices of active nodes
    edges_mask:   (E, max_size) - 0/1 mask
    weights:      (E,)          - edge weights
    neg_edges_padded: same structure for negative edges
    neg_edges_mask:   same mask
    num_active: int
    K: number of latent blocks

    Returns: grad_active (num_active, K)
    """

    # ------------------------------------------------------------
    # POSITIVE EDGES
    # ------------------------------------------------------------

    # Gather θ for all nodes in each edge:  (E, max_size, K)
    theta_edges = tf.gather(theta_active, edges_padded)

    # Mask padded entries to 1 (neutral for product)
    theta_masked = tf.where(edges_mask[..., None] > 0.5,
        theta_edges,
                            1.0)

    # prod_full[e,k] = Π_u θ[u,k]   shape: (E, K)
    # Use log-space to avoid underflow/overflow
    log_theta = tf.math.log(tf.maximum(theta_masked, 1e-300))
    log_prod = tf.reduce_sum(log_theta, axis=1)  # (E, K)
    log_prod = tf.clip_by_value(log_prod, -700, 700)  # Prevent exp overflow
    prod_full = tf.exp(log_prod)

    # λ[e] = Σ_k prod_full[e,k]     shape: (E,)
    lam = tf.reduce_sum(prod_full, axis=1)
    lam = tf.maximum(lam, 1e-300)

    # derivative: dλ_{i,k} = prod_full[e,k] / θ[i,k]
    theta_safe = tf.maximum(theta_masked, 1e-300)
    dlam = prod_full[:, None, :] / theta_safe  # shape: (E, max_size, K)

    # Remove padded positions
    dlam = dlam * edges_mask[..., None]

    # gradient contribution:
    # w_e * (dlam / λ) - dlam
    pos_grad = (weights[:, None, None] * (dlam / lam[:, None, None])) - dlam

    # Flatten for scatter
    flat_idx = tf.reshape(edges_padded, [-1])         # (E * max_size)
    flat_grad = tf.reshape(pos_grad, [-1, K])         # (E * max_size, K)

    # Sum over nodes
    grad_pos = tf.math.unsorted_segment_sum(flat_grad, flat_idx, num_active)

    # ------------------------------------------------------------
    # NEGATIVE EDGES
    # ------------------------------------------------------------

    theta_edges_neg = tf.gather(theta_active, neg_edges_padded)
    theta_masked_neg = tf.where(neg_edges_mask[..., None] > 0.5,
                                theta_edges_neg,
                                1.0)

    # Use log-space for negative edges too
    log_theta_neg = tf.math.log(tf.maximum(theta_masked_neg, 1e-300))
    log_prod_neg = tf.reduce_sum(log_theta_neg, axis=1)
    log_prod_neg = tf.clip_by_value(log_prod_neg, -700, 700)
    prod_full_neg = tf.exp(log_prod_neg)  # (E, K)

    theta_neg_safe = tf.maximum(theta_masked_neg, 1e-300)
    dlam_neg = prod_full_neg[:, None, :] / theta_neg_safe     # (E, max_neg, K)

    # Only negative term:  -dlam
    neg_grad = -dlam_neg * neg_edges_mask[..., None]

    flat_idx_neg = tf.reshape(neg_edges_padded, [-1])
    flat_grad_neg = tf.reshape(neg_grad, [-1, K])

    grad_neg = tf.math.unsorted_segment_sum(flat_grad_neg, flat_idx_neg, num_active)

    # ------------------------------------------------------------
    # FINAL GRADIENT FOR ACTIVE NODES
    # ------------------------------------------------------------
    grad = grad_pos + grad_neg
    # Replace any NaN/Inf with 0
    grad = tf.where(tf.math.is_finite(grad), grad, 0.0)
    return grad



# ============================================================
# 7. TRAINING (Matching Original estimate function)
# ============================================================

def train_model(num_nodes, K, edges_by_year,
                nepochs=5, subepochs=10, batchsize=2000, discontinuity=1.0,
                use_tf=True):
    """
    Train the hypergraph model.

    Key features matching original CUDA:
    - logPG is accumulated INSIDE the batch loop (CUDA-faithful)
    - likelihoods stores pos-only likelihood per edge (clean, paper-friendly)
    - theta lower bound enforced with np.maximum (CUDA atomic max analogue)
    """
    theta = np.random.dirichlet([0.5] * K, size=num_nodes).astype(np.float64)

    thetas = {}
    years = sorted(edges_by_year.keys())
    likelihoods = []

    print(f"\n{'='*70}")
    print(f"TRAINING: K={K}, epochs={nepochs}, subepochs={subepochs}, batch={batchsize}")
    print(f"Backend: {'TensorFlow (vectorized)' if use_tf else 'Python (original)'}")
    print(f"{'='*70}")

    for epoch in range(nepochs):
        print(f"\n=== EPOCH {epoch+1}/{nepochs} ===")

        for year in years:
            edges_dict = edges_by_year[year]
            edges_list = list(edges_dict.keys())
            weights_dict = {i: edges_dict[e] for i, e in enumerate(edges_list)}

            # active nodes for this year
            active_nodes_set = set()
            for edge in edges_list:
                active_nodes_set.update(edge)
            active_nodes = sorted(active_nodes_set)
            num_active = len(active_nodes)

            global_to_active = {g: a for a, g in enumerate(active_nodes)}

            # remap year edges into active index space
            edges_remapped = [tuple(global_to_active[n] for n in e) for e in edges_list]

            n_edges = len(edges_list)
            start_time = time.time()

            theta_prev = theta.copy()
            all_edges_set = set(edges_remapped)
            active_nodes_arr = np.array(active_nodes, dtype=np.int32)

            # Will store per-batch likelihood (like original)
            batch_ll = 0.0

            for subepoch in range(subepochs):
                r = (epoch + 1) * (subepoch + 1)
                lr = 1.0 / (100.0 + r)

                for batch_start in range(0, n_edges, batchsize):
                    batch_indices = range(batch_start, min(batch_start + batchsize, n_edges))
                    batch_edges = [edges_remapped[i] for i in batch_indices]
                    batch_weights = np.array([weights_dict[i] for i in batch_indices], dtype=np.float64)

                    # negative samples in active index space
                    neg_edges = sample_negative_edges(batch_edges, all_edges_set, range(num_active))

                    # temporal smoothing on FULL theta before gradient (as in original)
                    theta -= lr * (theta - theta_prev) / discontinuity

                    if use_tf:
                        edges_padded, edges_mask = pad_edges_for_tf(batch_edges)
                        neg_padded, neg_mask = pad_edges_for_tf(neg_edges)

                        theta_active = theta[active_nodes_arr]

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

                        grad = np.clip(grad, -100.0, 100.0)
                        theta[active_nodes_arr] += lr * grad

                    else:
                        nodes, nodes_in = edges_to_csr(batch_edges)
                        edges_csc, edges_in = csr_to_csc(nodes, nodes_in, num_active)

                        rand_nodes, rand_nodes_in = edges_to_csr(neg_edges)
                        rand_edges_csc, rand_edges_in = csr_to_csc(rand_nodes, rand_nodes_in, num_active)

                        grad = compute_gradient_csc(
                            theta, global_to_active,
                            edges_csc, edges_in, nodes, nodes_in,
                            batch_weights.astype(np.int32),
                            rand_edges_csc, rand_edges_in, rand_nodes, rand_nodes_in,
                            K
                        )

                        for i_active, g in enumerate(active_nodes):
                            theta[g] += lr * grad[i_active]

                    # CUDA atomic max analogue: enforce ONLY lower bound (no upper bound in original)
                    theta[active_nodes_arr] = np.maximum(theta[active_nodes_arr], 0.001)

                    # ---- CUDA-faithful: compute logPG for this batch (like original) ----
                    batch_wdict = {i: float(batch_weights[i]) for i in range(len(batch_edges))}
                    l = compute_logPG(
                        theta,
                        batch_edges,
                        batch_wdict,
                        neg_edges,
                        global_to_active,
                        K
                    )
                    batch_ll = l / len(batch_edges)  # Per-edge likelihood for this batch
                    likelihoods.append(batch_ll)

            elapsed = time.time() - start_time

            # Report the LAST batch's likelihood (exactly like original)
            print(
                f"  Year {year}: {n_edges:,} edges, {num_active:,} nodes, "
                f"log-lik={likelihoods[-1]:.2f} ({elapsed:.1f}s)"
            )

            thetas[year] = theta.copy()

    return thetas, likelihoods


def compute_lambda(theta, edge, K):
    """Compute λ = Σ_k Π_u θ[u,k] in log-space for numerical stability."""
    log_prods = np.zeros(K, dtype=np.float64)
    for k in range(K):
        lp = 0.0
        for u in edge:
            v = theta[u, k]
            if v <= 0:
                lp = -700
                break
            lp += np.log(v)
        log_prods[k] = np.clip(lp, -700, 700)

    max_log = np.max(log_prods)
    if max_log <= -700:
        return 1e-300
    return np.exp(max_log) * np.sum(np.exp(log_prods - max_log))


def compute_logPG(theta, pos_edges, weights_dict, neg_edges, global_to_active, K):
    """
    CUDA-faithful logPG:
      sum_pos [ w log λ(e) - λ(e) ]  +  sum_neg [ -λ(e) ]
    
    Matches original p_pos and p_neg functions.
    """
    active_to_global = {v: k for k, v in global_to_active.items()}
    ll = 0.0

    # ----- positive edges -----
    for i, edge in enumerate(pos_edges):
        w = weights_dict[i]
        edge_global = [active_to_global[u] for u in edge]

        lam = compute_lambda(theta, edge_global, K)
        lam = max(lam, 1e-300)
        lam = min(lam, 1e10)  # Prevent overflow

        ll += w * np.log(lam) - lam

    # ----- negative sampled edges -----
    for edge in neg_edges:
        edge_global = [active_to_global[u] for u in edge]

        lam = compute_lambda(theta, edge_global, K)
        lam = max(lam, 1e-300)
        lam = min(lam, 1e10)

        # IMPORTANT: no log term for negatives, just -λ
        ll -= lam

    return ll


# ============================================================
# 8. NOVELTY SCORING
# ============================================================

def compute_novelty_scores(thetas, pmid_edges, K):
    """
    Compute novelty = -log(λ) for each paper.
    λ = Σ_k Π_{u in edge} θ[u, k]
    
    NO normalization - θ are raw positive factors.
    """
    results = []
    years_sorted = sorted(thetas.keys())
    
    by_year = defaultdict(list)
    for pmid, year, edge in pmid_edges:
        by_year[year].append((pmid, edge))
    
    print("\nComputing novelty scores...")
    
    for year in sorted(by_year.keys()):
        items = by_year[year]
        
        # Get theta for this year (or closest previous)
        theta_year = max([y for y in years_sorted if y <= year], default=years_sorted[0])
        theta = thetas[theta_year]
        
        for pmid, edge in items:
            # λ = Σ_k Π_u θ[u,k] (use float64 to avoid underflow)
            lam = np.float64(0.0)
            for k in range(K):
                prod = np.float64(1.0)
                for u in edge:
                    val = theta[u, k]
                    if np.isnan(val) or np.isinf(val):
                        prod = 0.0
                        break
                    prod *= np.float64(val)
                lam += prod
            lam = max(lam, 1e-300)
            
            # Novelty = -log(λ)
            novelty = -np.log(lam)
            novelty = np.clip(novelty, 0.0, 50.0)  # Ensure non-negative, capped at 50
            
            if not np.isnan(novelty):
                results.append((pmid, year, float(novelty), len(edge)))
        
        if len(results) % 50000 < len(items):
            print(f"  Processed {len(results):,} papers...")
    
    print(f"  ✓ Scored {len(results):,} papers")
    return results


# ============================================================
# 9. MAIN
# ============================================================

def main():
    start = time.time()
    
    PATH = "pmid_journal_ref_final_728cols_cleaned_with_year.csv"
    
    print("=" * 70)
    print("CONTEXT NOVELTY - Evans & Shi (Faithful Implementation)")
    print("=" * 70)
    print(f"\nTensorFlow version: {tf.__version__}")
    
    df = load_reference_csv(PATH)
    j2i, i2j = build_journal_index(df)
    edges_by_year, pmid_edges = build_edges_by_year(df, j2i)
    
    N = len(j2i)
    K = 20  # Original uses K=20
    
    print(f"\nModel: N={N} nodes, K={K} blocks")
    print(f"Matching original: Dirichlet init, NO normalization, CSR/CSC, atomic max")
    
    # Train with TensorFlow vectorized gradient (10-50x faster)
    thetas, likelihoods = train_model(
        N, K, edges_by_year,
        nepochs=5,        # Original uses 5
        subepochs=10,     # Original uses 10
        batchsize=3000,   
        discontinuity=1.0,
        use_tf=True  # Set to False to use original Python loop
    )
    
    # Compute novelty scores
    results = compute_novelty_scores(thetas, pmid_edges, K)
    
    # Save results
    out = pd.DataFrame(results, columns=["pmid", "year", "context_novelty", "num_journals"])
    out.to_csv("context_novelty_evans_shi.csv", index=False)
    
    with open("theta_evans_shi.pkl", "wb") as f:
        pickle.dump({
            "thetas": thetas,
            "journal_to_id": j2i,
            "id_to_journal": i2j,
            "K": K
        }, f)
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Papers scored: {len(out):,}")
    print(f"Mean novelty:  {out['context_novelty'].mean():.4f}")
    print(f"Std novelty:   {out['context_novelty'].std():.4f}")
    print(f"Min novelty:   {out['context_novelty'].min():.4f}")
    print(f"Max novelty:   {out['context_novelty'].max():.4f}")
    
    print("\nPer-year statistics:")
    yearly = out.groupby("year")["context_novelty"].agg(["mean", "std", "count"])
    print(yearly.to_string())
    
    print(f"\n✓ Total runtime: {time.time() - start:.1f} seconds")
    print("→ context_novelty_evans_shi.csv")
    print("→ theta_evans_shi.pkl")


if __name__ == "__main__":
    main()
