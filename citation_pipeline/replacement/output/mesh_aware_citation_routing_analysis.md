# MeSH-aware citation-routing analysis

## 1. Objective

Assess whether focal-only / both / ancestor-only citation routing occurs among conceptually similar papers, treating MeSH-like similarity as a **second dimension** and as a separate semantically weighted sensitivity metric.

## 2. Rationale

Raw routing groups are unchanged. Semantic similarity asks whether apparent replacement happens within the same conceptual space or across topical diffusion.

## 3. Dataset and MeSH-term coverage

- Field corpus: 392,290 papers; edges: 668,452
- Papers with ≥1 standardized term: **317,779** (`standardized_pmid_term.csv`)
- Eligible focals (from Analysis 1): 160,886; with terms: 155,581 (96.7%)
- Routing events: 3,798,360; with valid \(W\): 3,665,257 (96.5%)
- Terms/paper among term-bearing papers: mean=12.1, median=12.0, max=258
- No research-category field available; category matching omitted from random controls.

## 4. MeSH normalization

Terms are **standardized MeSH-like headings** from `term_*` columns: strip whitespace, **casefold** for matching, drop empties, dedupe within paper. No fuzzy merging.

## 5. IDF calculation

\(\mathrm{IDF}(m) = \ln(N / n_m)\) with natural logarithm; \(N\) = papers with ≥1 term; \(n_m\) = papers containing term \(m\).

## 6. Similarity formulas

- Unweighted Jaccard: \(S_J = |M_x \cap M_y| / |M_x \cup M_y|\)
- IDF-weighted Jaccard (primary): \(S_{\mathrm{IDF}} = \sum_{m \in \cap} \mathrm{IDF}(m) / \sum_{m \in \cup} \mathrm{IDF}(m)\)
- Focal similarity: \(S_F(i,j) = S_{\mathrm{IDF}}(i,j)\)
- Lineage (primary): \(S_{A,\max}(i,j) = \max_{a \in A_i} S_{\mathrm{IDF}}(a,j)\)
- Lineage (sensitivity): mean over ancestors with valid terms
If either paper lacks terms, similarity is **missing** (reason recorded), never coerced to 0.

## 7. Semantically weighted routing

\(W(i,j) = \max(S_F(i,j), S_{A,\max}(i,j))\) when defined.
\(W_F, W_B, W_A\) sum weights within raw groups; \(W_T = W_F+W_B+W_A\).
When \(W_T>0\): \(P^{\mathrm{sem}} = W_\cdot / W_T\), \(D^{\mathrm{sem}} = (W_F-W_B)/W_T\), \(R_{\mathrm{sem}} = 100 P_F^{\mathrm{sem}}\).
These **do not replace** raw routing values.

## 8. Raw groups unchanged

MeSH terms never reassign a later paper among F / B / A. Semantic weights are a second axis and sensitivity overlay.

## 9. Semantic validation vs random same-year pairs

Fixed random seed: **42**. One random same-year paper per event (excluding focal/later/ancestors).
- **s_idf_focal**: obs mean=0.0462 (95% CI 0.0461–0.0463); random mean=0.0065; Cliff's δ=0.466; MW p=0.0
- **s_idf_ancestor_max**: obs mean=0.0913 (95% CI 0.0913–0.0914); random mean=0.0183; Cliff's δ=0.606; MW p=0.0

## 10. Similarity across F / B / A

- Group F: mean \(S_F\)=0.0897 (n=106,994); mean \(S_{A,\max}\)=0.0906
- Group B: mean \(S_F\)=0.1216 (n=64,082); mean \(S_{A,\max}\)=0.1520
- Group A: mean \(S_F\)=0.0434 (n=3,395,252); mean \(S_{A,\max}\)=0.0902

## 11. Raw versus weighted results

- Pearson \(P_F\) raw vs semantic: 0.9417 (n=132,407)
- Spearman \(P_F\): 0.9244
- Pearson \(D\): 0.9331
- Spearman \(D\): 0.8714
- Mean |ΔP_F|: 0.0323

## 12. Correlation and ranking agreement

Raw and semantic \(P_F\) rankings agree closely (Spearman ≥ 0.9), suggesting raw routing is **robust** within this conceptually overlapping corpus.

## 13. Cases where semantic weighting changes interpretation

Largest |ΔP_F| focals (PMID, ΔP_F):
- `35330751`: ΔP_F=+0.9444
- `33101038`: ΔP_F=+0.9412
- `36720561`: ΔP_F=+0.9091
- `35903086`: ΔP_F=+0.8571
- `34744860`: ΔP_F=+0.8512
- `15534397`: ΔP_F=+0.8333
- `28955719`: ΔP_F=+0.8333
- `33439381`: ΔP_F=+0.8333
- `36672465`: ΔP_F=+0.8084
- `20052563`: ΔP_F=+0.8000

## 14. Missing-data analysis

- Focals missing MeSH terms: 5,305 / 160,886
- Focals with no ancestor terms: 9,281
- Events lacking valid \(W\): 133,103 (3.5%)
Missing similarity is recorded per event; never imputed as zero.

## 15. Strengths

- Separates structural routing from conceptual proximity.
- IDF down-weights ubiquitous headings.
- Random same-year controls test whether MeSH similarity discriminates linked pairs.
- Checkpointing allows Analysis 2 to reuse Analysis 1 groups.

## 16. Limitations

- MeSH coverage is the ~317k standardized cohort, not the full ~392k field.
- Casefolding may collapse rare case-sensitive distinctions.
- Max-ancestor similarity favors any single close ancestor branch.
- Sparse \(N_T\) still dominates uncertainty; weighting cannot create evidence.

## 17. Recommendation

Evidence-based options for the final study (not auto-selected):
1. **Raw routing only** — if semantic validation shows little discrimination and Spearman≈1.
2. **Raw + semantic as two dimensions** — preferred default for interpretation panels.
3. **Semantically weighted routing as sensitivity** — report beside raw, not instead of it.

Interpretation combinations:
- High raw \(P_F\) + high similarity → within-topic substitution signal.
- High raw \(P_F\) + low similarity → possible topical diffusion.
- High \(P_B\) + high similarity → complementary to lineage.
- High \(P_A\) + high similarity → lineage preferred in-topic.
- Low \(N_T\) → weak evidence regardless of score.

## 18. Output files

- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_aware_citation_routing_paper_level.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_aware_citation_routing_events.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_aware_citation_routing_by_year.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_similarity_distributions.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_routing_group_comparison.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_routing_validation.csv`
- `/Users/oliver/Desktop/McGill/IDI/total/citation_pipeline/replacement/output/mesh_aware_citation_routing_analysis.md`

Runtime: 419.3s.
