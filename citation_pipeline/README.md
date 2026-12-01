# Citation Pipeline — Measures & Formulas

This document defines the **equations** used for Evans & Shi novelty and the citation metrics that feed `integrated_evans_shi_analysis.csv`.

**Timing**

| When measured | Metrics |
|---------------|---------|
| At publication (“birth”) | Context novelty, content novelty |
| After publication (follow-up in corpus) | Citations in corpus, persistence, replacement |

**Corpus**

- **Field:** ~392,290 PMIDs in `merged_pmid_to_cited_pmid.csv` (PubMed XML bibliographies + Europe PMC / OpenAlex backfill).
- **Analysis cohort:** 317,779 PMIDs in `standardized_pmid_journal.csv` / `standardized_pmid_term.csv` (Evans & Shi novelty + integrated table).
- **In-corpus edge:** both citing and cited PMIDs must be field rows (`citation_edges.csv`).

---

## 1. Context novelty

**Idea.** How surprising a paper’s **reference-journal mix** is under a hypergraph block model trained on earlier years (Evans & Shi).

**Hyperedge.** Paper \(i\) in year \(t\) is an edge \(e_i\): the set of journals in its `ref_*` slots (\(|e_i| \ge 2\)). Nodes are journals; \(K = 30\) blocks; parameters \(\theta_{j,k} > 0\).

**Mixture intensity** (using \(\theta\) from the latest trained year \(\le t\)):

$$
\lambda_i = \sum_{k=1}^{K} \prod_{j \in e_i} \theta_{j,k}
$$

(Implementation uses log-sum-exp for numerical stability.)

**Score** (clipped to \([0, 100]\)):

$$
\text{context\_novelty}_i = \mathrm{clip}\bigl(-\log \lambda_i,\; 0,\; 100\bigr)
$$

**Auxiliary:** `num_journals` \(= |e_i|\).

Low \(\lambda\) (unusual journal combination) \(\Rightarrow\) high novelty.

---

## 2. Content novelty

**Same formulas as context**, but the hyperedge is the paper’s standardized **terms** (not journals):

$$
\lambda_i = \sum_{k=1}^{K} \prod_{u \in e_i} \theta_{u,k},
\qquad
\text{content\_novelty}_i = \mathrm{clip}\bigl(-\log \lambda_i,\; 0,\; 100\bigr)
$$

**Auxiliary:** `num_terms` \(= |e_i|\).

---

## 3. Total citations in corpus

**Idea.** In-field impact volume: how often other **field** papers cite this paper.

Let \(\mathcal{E}\) be rows of `citation_edges.csv`. For paper \(p\):

$$
\text{total\_citations\_in\_corpus}_p
= \#\{\text{edges with cited\_pmid} = p\}
$$

(Each in-corpus citing event counts once; years of those events are stored for the metrics below.)

---

## 4. Persistence fraction

**Idea.** Share of calendar years (after publication) in which the paper received **at least one** in-corpus citation — sustained attention vs a one-year spike.

Let:

- \(Y_{\max}\) = maximum `citing_year` in the edge file  
- \(y_0\) = publication year of \(p\)  
- \(Y_p\) = set of distinct years with \(\ge 1\) in-corpus cite to \(p\)  
- \(\text{eligible} = Y_{\max} - y_0\) (require \(\text{eligible} > 0\))

$$
\text{persistence\_fraction}_p = \frac{|Y_p|}{\text{eligible}}
$$

**Undefined (NaN)** if never cited or eligible \(\le 0\).

**Related (not in composite):**

$$
\begin{aligned}
\text{citations\_last\_3\_years}_p
&= \sum_{y=Y_{\max}-2}^{Y_{\max}} c_p(y) \\
\text{citations\_last\_5\_years}_p
&= \sum_{y=Y_{\max}-4}^{Y_{\max}} c_p(y)
\end{aligned}
$$

where \(c_p(y)\) is the number of in-corpus cites to \(p\) in year \(y\).

---

## 5. Citation replacement

**Idea.** Whether the field cites **this paper** more than the papers **it cites** (its in-corpus reference neighborhood). Not “cited alone,” and not shock/discontinuity — a **share** of citation mass.

### Ancestry (depth \(d\))

Walk **outgoing** in-corpus citations from the focal paper (who it cites), cumulative BFS, capped at 5{,}000 PMIDs:

- **Depth 1:** corpus PMIDs the focal paper directly cites  
- **Depth 2 / 3:** that set plus further reference hops  

Only papers with \(\ge 1\) in-corpus outgoing cite get a score; otherwise NaN.

### Yearly counts

For each follow-up year \(y\) (from publication / first cite through \(Y_{\max}\)):

- \(F_y\) = in-corpus cites **to the focal** in year \(y\)  
- \(A_y\) = in-corpus cites **to any ancestry PMID** in year \(y\)  

### Score (smoothing \(k = 5\))

Over a window \(W\) (last 3 years, last 5 years, or full follow-up):

$$
F = \sum_{y \in W} F_y,
\qquad
A = \sum_{y \in W} A_y
$$

$$
\text{replacement\_score} = 100 \times \frac{F}{F + A + k}
$$

**Composite uses:** `replacement_score_full_depth1` (full window, depth 1).

Also stored: `_3yr` / `_5yr` × depths 1–3. Annual series in `replacement_annual.csv` include the same yearly score and \(F_y / A_y\) when \(A_y > 0\).

**Interpretation:** high \(\approx\) citation mass concentrates on the focal paper relative to its reference neighborhood; low \(\approx\) the field still cites the references more (relative to that pool).

---

## 6. Composite (equal-weight, top-normalized)

Five raw pillars:

1. `context_novelty`  
2. `content_novelty`  
3. `total_citations_in_corpus`  
4. `persistence_fraction`  
5. `replacement_score_full_depth1`  

### Top-normalization

Missing values are treated as \(0\) before scaling. For each pillar \(x\):

$$
x^{\mathrm{norm}} =
\begin{cases}
x / \max(x) & \text{if } \max(x) > 0 \\
0 & \text{otherwise}
\end{cases}
$$

(\(\max\) is over the 317{,}779-row integrated table.)

### Equal-weight mean

$$
\text{composite\_equal\_weight}
= \frac{1}{5}\sum_{p=1}^{5} x_p^{\mathrm{norm}}
$$

This is an **exploratory** ranking, not an official Evans & Shi index.

---

## Missing data (persistence & replacement)

| Situation | Raw value | Effect on composite |
|-----------|-----------|---------------------|
| Never cited / no eligible years | `persistence_fraction` = NaN | Treated as **0** after `fillna` |
| No in-corpus outgoing refs (no ancestry) | replacement = NaN | Treated as **0** after `fillna` |
| Valid score | finite | Scaled by cohort max |

There is no separate complete-case composite or missingness flag in the integrated CSV.

---

## Key outputs

| File | Contents |
|------|----------|
| `output/integrated_evans_shi_analysis.csv` | Raw pillars, `*_norm`, `composite_equal_weight` |
| `output/integrated_evans_shi_summary.txt` | Maxima, top 25, Pearson on raw pillars |
| `../ESI/Current/results/context_novelty_evans_shi.csv` | Context novelty |
| `../ESI/Current/results/content_novelty_evans_shi.csv` | Content novelty |
| `output/citation_relevance_evans_shi.csv` | Citations, persistence, recency (317k) |
| `output/replacement_summary_evans_shi.csv` | Replacement scores (317k) |
| `output/coverage_report.txt` | Corpus / edge / coverage counts |

---

## Pipeline map (sources)

```
PubMed XML (field) ──► XML cited PMIDs + metadata
Europe PMC + OpenAlex ──► backfill cited PMIDs where XML empty
                         └──► merged_pmid_to_cited_pmid.csv
                                  │
                                  ├─ Step 2: in-corpus citation_edges
                                  ├─ Step 3: relevance / persistence
                                  └─ Step 4: replacement vs ancestry

Standardized journal / term tables (317k)
  └─ Evans & Shi TF scripts ──► context + content novelty

analyze_integrated_results.py ──► five pillars + composite
```

---

## Code references

| Measure | Primary code |
|---------|----------------|
| Context novelty \(\lambda\), \(-\log\lambda\) | `ESI/Current/context_novelty_evans_shi_tf_fastpg.py` |
| Content novelty | `ESI/Current/content_novelty_evans_shi_tf_fastpg.py` |
| Persistence, citation totals | `step3_citation_relevance.py` |
| Replacement \(100\,F/(F+A+k)\) | `step4_citation_replacement.py` (`K_SMOOTH = 5`) |
| Top-norm + composite | `analyze_integrated_results.py` |
