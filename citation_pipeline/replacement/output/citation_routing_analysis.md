# Citation-routing analysis (raw)

## 1. Objective

Measure whether later papers route citations toward a focal paper instead of (or in addition to) its direct in-corpus reference lineage, using later **papers** as the unit of analysis — not citation-edge mass.

## 2. Dataset description

- Field corpus papers: **392,290**
- In-corpus citation edges: **668,452**
- Publication years: **2000–2026**
- Novelty/MeSH analysis cohort in this project is ~**317k** PMIDs (`standardized_pmid_term.csv` / Evans–Shi novelty CSVs), joined when present.
- No research-category taxonomy exists in the project; category subgroups omitted.

## 3. Citation-edge direction

`citing_pmid` → `cited_pmid` (directed). Only edges with both endpoints in the field corpus.

## 4. Eligibility criteria

A focal paper is eligible for the primary analysis when:
1. Publication year is known;
2. Complete 3-year follow-up exists (`t_i+3 ≤ Y_max`);
3. At least one valid in-corpus direct reference;
4. Routing can be evaluated on the in-corpus graph.
The focal paper is **not** required to receive any citation.

Exclusion counts (no silent drops):
- Unknown year: 0
- Incomplete follow-up: 74,088
- No direct in-corpus refs: 157,316
- Eligible: 160,886

## 5. Follow-up definition

Primary window: publication years `{t_i+1, …, t_i+3}`. Same-year papers excluded. Five-year sensitivity when `t_i+5 ≤ Y_max`.

## 6. Ancestor definition

- **Primary:** direct references only (`A_i =` in-corpus papers cited by focal).
- **Sensitivity:** cumulative depth-1-to-3 BFS ancestry (cap 5,000).

## 7. Exact formulas

Relevant later papers cite the focal, at least one ancestor, or both.

- Focal-only: \(N_F\) — cites focal, cites no ancestor
- Both: \(N_B\) — cites focal and ≥1 ancestor
- Ancestor-only: \(N_A\) — cites ≥1 ancestor, not focal
- \(N_T = N_F + N_B + N_A\)
- When \(N_T > 0\): \(P_F = N_F/N_T\), \(P_B = N_B/N_T\), \(P_A = N_A/N_T\)
- Disruption: \(D = (N_F - N_B) / N_T\) (not rescaled to 0–100)
- Focal-only routing percentage: \(R_{raw} = 100 P_F\) (descriptive only)
- When \(N_T = 0\): proportions / \(D\) / \(R_{raw}\) are **NaN**, not zero.
- **No additive smoothing** in primary formulas.

## 8. Counting unit

Each later paper is classified **exactly once**. Citing multiple ancestors does not create multiple events.

## 9. Coverage statistics

- Candidates: 392,290
- Eligible: 160,886
- \(N_T = 0\): 24,188
- \(N_T ≥ 1\): 136,698
- \(N_T ≥ 3\): 103,546
- \(N_T ≥ 5\): 84,446
- \(N_T ≥ 10\): 59,431

## 10. Main aggregate results

- Pooled event shares: F=0.0297, B=0.0177, A=0.9526
- Pooled disruption \(D\): 0.0119
- Mean paper-level \(P_F\) (defined only): 0.1272
- Mean paper-level \(D\): 0.0848
Mean paper-level and pooled event proportions are **not** interchangeable (see `citation_routing_by_year.csv`).

## 11. Distribution and evidence strength

- Mean \(N_T\): 23.609
- Median \(N_T\): 5.000
- Share of focals with \(N_B = 0\): 79.2%
Sparse \(N_T\) creates **high variance** at the paper level but does **not** make observed routing classifications invalid.

## 12. Direct vs depth-1-to-3 ancestors

- Mean \(N_A\) (direct): 22.490
- Mean \(N_A\) (depth 1–3): 115.061
- Mean \(N_T\) (direct): 23.609
- Mean \(N_T\) (depth 1–3): 116.179
Increasing ancestor depth mechanically expands the ancestor-only pool and typically raises \(N_A\) and \(N_T\); primary results use **direct** ancestors only.

## 13. Three-year vs five-year sensitivity

- 5yr pooled: F=0.0366, B=0.0203, A=0.9431, D=0.0163
- 5yr mean \(N_T\): 34.600

## 14. Important limitations

- In-corpus graph is sparse; most bibliography links fall outside the field.
- Country/journal metadata come from legacy `papers_238k.csv` when available.
- Scores measure **observed citation routing**, not causal replacement.
- No OpenAlex enrichment; missing citations are not inferred.

## 15. Interpretation guidance

- High \(P_F\): later relevant papers cite the focal without citing its direct lineage.
- High \(P_B\): focal appears alongside its lineage (complementary citation).
- High \(P_A\): lineage remains preferred among relevant later papers.
- Low \(N_T\): weak evidence regardless of the numeric score.
- \(R_{raw}\) is a **focal-only routing percentage**, not a causal probability.

## 16. Conclusion on supported analysis levels

**Both** aggregate and paper-level analysis are supportable, with the caveat that paper-level scores have high variance when \(N_T\) is small — prefer thresholds (\(N_T ≥ 3\) or \(≥ 5\)) for paper-level claims.

(Eligible focals=160,886; with \(N_T>0\)=136,698; runtime=138.2s.)

## 17. Output files

- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_paper_level.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_by_year.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_coverage.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_distributions.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_analysis.md`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/analysis1_routing_checkpoint.npz`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_by_country.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_by_journal.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/citation_routing_by_novelty_bin.csv`
