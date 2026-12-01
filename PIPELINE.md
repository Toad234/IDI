# Pipeline documentation

A narrative walkthrough of every stage, from the raw PubMed download to the final scores. Technical terms are explained in plain language the first time they appear. Formulas are shown only where the formula *is* the idea.

---

## 1. Purpose and reading guide

The project measures two different things about each paper, at two different moments in its life.

**At publication ("birth"), how unusual was it?** This is *novelty*. We look at the combination of subjects a paper covers, or the combination of journals it cites, and ask how surprising that combination was given everything published before it. A paper that bundles together topics nobody had bundled before scores high.

**After publication, how did the field respond?** This is the citation side. Did anyone cite it, for how long, and — the central question of the later stages — when papers cited it, did they *stop* citing the older work it was built on, or did they cite both?

Those two halves are computed by two largely independent code bases that meet at the very end:

- `ESI/` builds the novelty scores using a hypergraph model.
- `citation_pipeline/` builds the citation graph and the citation-behaviour measures.

Both start from the same 7.8 GB PubMed XML export. Everything downstream is derived from that single file plus two web APIs used to patch gaps in reference lists.

One recurring caveat worth internalising before reading further: the whole project operates on a **fixed set of papers**, and every citation measure only counts links where *both* ends are inside that set. A reference to a paper outside the corpus is invisible to these measures. That constraint shapes nearly every number reported later.

---

## 2. The end-to-end flow

```mermaid
flowchart TD
  XML["Raw_data/results_complex.xml (7.8 GB)"]
  XML --> Terms["MeSH terms, wide CSV"]
  XML --> Refs["cited PMIDs, wide CSV"]
  XML --> Meta["papers_metadata.csv"]
  Refs --> Backfill["Europe PMC + OpenAlex backfill"]
  Backfill --> Merged["merged_pmid_to_cited_pmid.csv"]
  Merged --> Journals["cited PMID to journal name"]
  Terms --> Std["standardize_pmid_corpus"]
  Journals --> Std
  Std --> StdTerm["standardized_pmid_term.csv"]
  Std --> StdJour["standardized_pmid_journal.csv"]
  StdTerm --> Content["content novelty"]
  StdJour --> Context["context novelty"]
  Merged --> Graph["citation_edges.csv"]
  Meta --> Graph
  Graph --> Relevance["relevance and persistence"]
  Graph --> MassShare["replacement, mass share"]
  Graph --> Routing["replacement, later-paper routing"]
  Routing --> MeshAware["MeSH-aware routing"]
  Content --> Composite["five-pillar composite"]
  Context --> Composite
  Relevance --> Composite
  MassShare --> Composite
```

---

## 3. Stage 0 — reading the raw XML

Everything begins with `Raw_data/results_complex.xml`, a single PubMed export of roughly 392,000 articles.

The file is too large to load into memory and, in places, not strictly valid XML — stray ampersands, control characters, broken entity references. So every script that touches it uses the same defensive pattern: read the file line by line, buffer one `<PubmedArticle>` block at a time, clean up the known malformations, and parse that block on its own. If a single article still fails to parse, it is counted and reported at the end of the run and then skipped, rather than crashing the whole extraction.

Three separate extractions pull different things out of the same file.

**Paper metadata.** [`citation_pipeline/step1_extract_csv.py`](citation_pipeline/step1_extract_csv.py) pulls the PMID, publication year, country, article title, and journal name. Publication year is fussier than it sounds: the script tries the structured `PubDate/Year` first, then digs a four-digit year out of the free-text `MedlineDate`, then falls back to the electronic article date, then to the record completion date. It writes `output/papers_metadata.csv`.

**Subject terms.** [`ESI/Current/Intermediary/build_pmid_terms_wide_from_xml.py`](ESI/Current/Intermediary/build_pmid_terms_wide_from_xml.py) collects each paper's MeSH descriptors followed by its author-supplied keywords, deduplicating case-insensitively. MeSH (Medical Subject Headings) is the controlled vocabulary that indexers assign to every PubMed article — terms like `Anesthesia, General` or `Treatment Outcome`. Qualifiers and supplementary concepts are deliberately ignored; only the main descriptor is kept. The output is a *wide* CSV: one row per paper, with the terms spread across columns `term_1`, `term_2`, and so on.

**Reference lists.** The cited PMIDs of each paper are extracted into a similar wide file, one column per reference. This is the raw material for the citation graph.

---

## 4. Stage 1 — completing the bibliographies

PubMed XML is inconsistent about reference lists. Many records carry none at all, even for papers that obviously have bibliographies. Left alone, that would silently remove those papers from every citation measure.

[`ESI/Current/Intermediary/backfill_cited_pmids_epmc_openalex.py`](ESI/Current/Intermediary/backfill_cited_pmids_epmc_openalex.py) fills the gaps. For each paper flagged as missing references, it asks two external services:

- **Europe PMC**, whose `/references` endpoint returns the reference list with PubMed identifiers, paginated a thousand at a time.
- **OpenAlex**, looked up by PMID (or by DOI when the PMID lookup fails), whose `referenced_works` are then resolved back to PMIDs in batches.

The two answers are merged into one deduplicated list, Europe PMC first. Results are cached to disk so a re-run does not repeat thousands of API calls.

[`ESI/Current/Intermediary/merge_pmid_cited_pmids.py`](ESI/Current/Intermediary/merge_pmid_cited_pmids.py) then combines the XML-derived references with the backfilled ones under a simple precedence rule: **if the XML had any references, use them; otherwise use the API result.** The two sources are never blended for the same paper, which keeps provenance clean.

The product is `citation_pipeline/merged_pmid_to_cited_pmid.csv`, the single most important intermediate file in the project:

- **392,290 rows** — one per paper. This row set *defines the corpus*.
- **3,965 `cited_pmid_*` columns**, sized to the largest bibliography encountered.
- **336,011 papers (85.7%) have at least one reference.** The remaining 14% have no bibliography from either source.

That widest row is worth noting as a sanity anchor. Exactly one paper fills all 3,965 slots — PMID 39866113, the American Heart Association's *2025 Heart Disease and Stroke Statistics* report — which is an annual statistical compendium, not a normal research article. Bibliography length in this corpus is extremely skewed, and the widest cases are reference works rather than the papers the analysis is really about.

---

## 5. Stage 2 — building the shared vocabulary cohort

The novelty model needs two clean, parallel views of each paper: its subject terms and the journals it cites. Several small scripts get there.

**Terms.** [`filter_pmid_terms_ge2.py`](ESI/Current/Intermediary/filter_pmid_terms_ge2.py) keeps only papers with at least two distinct terms. The reason is structural, not arbitrary: the novelty model scores *combinations*, and a paper with one term has no combination to score.

**Journals.** The reference lists give cited PMIDs, not journal names, so [`build_pmid_epmc_journal.py`](ESI/Current/Intermediary/build_pmid_epmc_journal.py) queries NCBI's `esummary` service in batches to translate each cited PMID into its journal title, caching results as it goes. [`clean_pmid_epmc_journal.py`](ESI/Current/Intermediary/clean_pmid_epmc_journal.py) then drops placeholders such as `Not Found`, deduplicates journal names case-insensitively, and repacks the columns. [`merge_pmid_journal.py`](ESI/Current/Intermediary/merge_pmid_journal.py) unions this with an older standardized journal file and again enforces the "at least two distinct journals" rule.

**Alignment.** Finally [`standardize_pmid_corpus.py`](ESI/Current/Intermediary/standardize_pmid_corpus.py) performs an inner join on PMID, so the terms file and the journals file describe **exactly the same papers**. Without this step, content novelty and context novelty would be computed on different populations and could not be compared paper by paper.

The two canonical model inputs are:

- [`ESI/Current/standardized_pmid_term.csv`](ESI/Current/standardized_pmid_term.csv) — `pmid`, `year`, `term_1 … term_258`
- [`ESI/Current/standardized_pmid_journal.csv`](ESI/Current/standardized_pmid_journal.csv) — `pmid`, `year`, `ref_1 … ref_726`

Both contain **317,779 papers**, the "analysis cohort" referenced throughout the rest of the project. That is about 81% of the 392,290-paper field corpus; the missing fifth failed the two-terms or two-journals requirement.

Some texture on the term data, since it drives both content novelty and the semantic stage much later:

| | |
|---|---:|
| Unique term strings, as written | 375,580 |
| Unique terms after case/whitespace normalisation | 313,818 |
| Total term assignments | 3,838,738 |
| Mean terms per paper | 12.1 |
| Most terms on one paper | 258 |
| Terms appearing in only one paper | 270,769 (72.1%) |
| Terms appearing in two or more papers | 104,811 (27.9%) |

The two unique-term counts are worth distinguishing, because both appear in the outputs: 375,580 is the number of distinct strings as written, while 313,818 is what remains once case and whitespace are normalised — the figure the semantic stage reports.

So most *distinct* terms are one-offs, but reused terms carry nearly all the weight: terms appearing in at least two papers account for 93% of all assignments, and the 385 terms appearing in a thousand or more papers alone account for 45%. The top of that list is exactly what you would expect — `Humans` (220,216 papers), `Female`, `Male`, `Middle Aged`, `Adult`. This lopsidedness is why the semantic stage later down-weights common terms rather than treating all terms equally.

---

## 6. Stage 3 — novelty from a hypergraph model

This is the most mathematically involved stage. The code lives in [`ESI/Current/content_novelty_evans_shi_tf_fastpg.py`](ESI/Current/content_novelty_evans_shi_tf_fastpg.py) (subject terms) and [`ESI/Current/context_novelty_evans_shi_tf_fastpg.py`](ESI/Current/context_novelty_evans_shi_tf_fastpg.py) (cited journals). The two files share identical mathematics and differ only in which columns they read and what they name their outputs. The approach follows Evans and Shi's hypergraph formulation.

### The representation

An ordinary network connects things in pairs. A **hypergraph** allows one connection to join any number of things at once — and that is the right shape here, because a paper is not a series of pairwise term relationships, it is *one* simultaneous combination of all its terms.

So each paper becomes a **hyperedge**: the set of distinct term identifiers (or journal identifiers) it carries. The individual terms are the **nodes**. Duplicates within a paper collapse, hyperedges smaller than two nodes are dropped, and the surviving hyperedges are bucketed by publication year. When two papers in the same year happen to carry the identical term set, that hyperedge is stored once with a weight of two.

### The model

Every node gets a vector of `K = 20` numbers, called **theta**. Think of the 20 slots as unnamed thematic groupings — **latent blocks** — that the model discovers rather than being told. "Latent" simply means never observed directly; the model infers them from which terms co-occur. A term's theta vector says how strongly it belongs to each of those 20 groupings.

Theta starts as a random draw from a **Dirichlet distribution**, which is just a convenient way to draw a vector of positive numbers that sum to one.

The model then assigns every possible combination an expected intensity:

\[
\lambda(e) = \sum_{k=1}^{K} \prod_{u \in e} \theta_{u,k}
\]

In words: for each of the 20 latent blocks, multiply together the block-memberships of every term in the paper, then add up across blocks. A combination scores high when its terms all belong strongly to *the same* block — that is, when the combination is thematically ordinary. A combination scores low when its terms come from blocks that do not overlap.

Multiplying twelve small numbers together underflows to zero in floating-point arithmetic, so the implementation does the multiplication as a sum of logarithms and then exponentiates — **log-sum-exp**, a standard numerical-stability trick that changes nothing mathematically.

### Training

The model learns theta so that combinations which actually occurred get high intensity and combinations which did not get low intensity.

Training proceeds year by year, in nested loops the code calls epochs, subepochs, and batches. An **epoch** is one complete pass over all the data; a **batch** is a small chunk processed at a time; subepochs are an intermediate grouping. The settings come from a named profile: the `convergence` profile used for the current results allows up to 12 epochs of 10 subepochs with batches of 500, while the older `replication` profile ran a fixed 5 epochs with batches of 1,000. For each real hyperedge in a batch, the code samples one **negative** hyperedge — a same-size combination of randomly chosen terms that does *not* appear in that year. Without negatives the model could trivially declare every combination likely.

The update itself uses a **gradient**, the direction in which each theta value should move to improve the fit. Its form is elegant: for one node on one edge, the derivative of \(\lambda\) with respect to that node's theta is simply the product of the *other* nodes' thetas — a leave-one-out product. Real edges push theta up in proportion to that quantity divided by the current intensity; negative edges push it down.

Several guards keep the process stable:

- The **learning rate** — how big a step each update takes — shrinks as training proceeds, following `1/(100 + r)`. The convergence-oriented variant divides this further by the epoch number, so later passes make progressively finer adjustments.
- Theta values are **floored at 0.001** so no term can be driven to exactly zero and become permanently unlearnable.
- Each year's theta is nudged gently toward the previous year's, a **temporal smoothing** term that stops adjacent years from drifting apart implausibly.
- The intensity itself is floored at `1e-8` inside the gradient, so dividing by \(\lambda\) can never blow up.
- At the boundary between epochs, the previous-year slot is refreshed with an explicit **copy** rather than an alias. This sounds like a triviality but it is not: aliasing would let one year's updates silently mutate its own prior, and the project tested both and kept the copy.

### Knowing when to stop

The newer trainers in [`ESI/Current/6-more_seeds/`](ESI/Current/6-more_seeds/) and `5-lr-comparion-converge/` stop on a criterion tuned to what the scores are actually used for. Rather than watching the likelihood, they check whether the **ranking of papers has stopped moving**.

After each epoch, the code recomputes every paper's novelty percentile and compares it to the previous epoch using **Spearman correlation** — a measure of whether two lists put items in the same order, ignoring the exact values, where 1.0 means identical ordering. Training stops once, for two consecutive epochs past a minimum of seven, the paper-weighted Spearman exceeds 0.999, the worst individual year exceeds 0.99, and theta itself has stopped moving appreciably. The final answer is rolled back to the last epoch that satisfied those gates. The incomplete final year (2026) is reported but excluded from the stopping decision, since its partial data would never stabilise.

The older replication trainer in `ESI/Current/` has no early stopping and simply runs a fixed five epochs.

### Turning the model into a score

The scoring step contains the design decision that makes these numbers meaningful. A paper published in year *Y* is scored using **theta trained on the years before *Y***. It is judged against what was known before it existed, not against a world that already contains it. Papers in the earliest year have no prior and are skipped.

Novelty is then the negative logarithm of the intensity:

\[
\text{novelty} = -\log \lambda(e)
\]

Low intensity — an unlikely combination — becomes a high novelty score.

Because \(\lambda\) can be vanishingly small, a floor is needed before taking the log, and the choice of floor matters enough that the pipeline reports two versions. The `_raw` column floors at `1e-300`, effectively no floor at all. The `_faithful` column floors at `1e-8`, matching the floor used during training, which caps novelty near 18.42. Under the faithful floor, thousands of papers hit that ceiling and tie; under the raw floor almost nothing ties. Alongside both, the code reports a **within-year percentile** for each: a paper's rank among that year's papers rescaled to 0–100, which makes years comparable despite differing volumes and differing model maturity.

Each run writes a novelty CSV, a pickle of the trained thetas, and a pickle of diagnostics. The live results are [`ESI/Current/content_novelty_evans_shi.csv`](ESI/Current/content_novelty_evans_shi.csv) and [`ESI/Current/context_novelty_evans_shi.csv`](ESI/Current/context_novelty_evans_shi.csv), each roughly 316,000 rows with columns for raw, faithful, and percentile variants plus the hyperedge size (`num_terms` or `num_journals`).

### Seeds and ensembling

Because training involves random initialisation and random negative sampling, a single run is one sample from a distribution of possible answers. The project therefore repeats the same configuration under different random seeds and averages the within-year percentiles.

The context (cited-journal) side has the fuller ensemble: **ten seeds, 42 through 51** — seeds 42–44 in `5-lr-comparion-converge/` and 45–51 in `6-more_seeds/`, at roughly an hour per seed. The content (term) side has three seeds, 42–44, plus a variant run with a different intensity floor. `compare_context_evans_shi_runs.py` tests the ensemble honestly rather than just reporting a mean: it splits the ten seeds into random five-versus-five halves, twenty times, and measures the Spearman agreement between the two independent five-seed rankings, and it holds out single seeds against the mean of the rest.

A separate diagnostic, **forward AUC**, asks whether the model has learned anything predictive at all. For each year it takes real hyperedges and randomly generated fake ones of the same size, scores both with the prior year's theta, and measures how often the real one scores higher. Fifty percent would mean the model is guessing.

---

## 7. Stage 4 — the citation graph

[`citation_pipeline/step2_build_citation_graph.py`](citation_pipeline/step2_build_citation_graph.py) converts the merged bibliography file into a list of directed citation links.

The rule is strict and consequential: **an edge is kept only when both the citing and the cited paper are rows in the corpus.** References pointing to anything outside the 392,290 papers are counted and discarded. Self-citations are removed, and duplicate citing–cited pairs are collapsed so that one paper citing another counts once regardless of how many times it appears in the bibliography.

Two files result:

- `output/papers_corpus.csv` — one row per corpus paper with year and, when metadata was supplied, country, title, and journal.
- `output/citation_edges.csv` — `citing_pmid`, `citing_year`, `citing_country`, `cited_pmid`, `cited_year`, `match_method`.

The graph is **668,452 edges over 392,290 papers**, spanning publication years **2000 to 2026**. Every edge matched by PMID; no title-based fuzzy matching was used or needed.

That edge count is small relative to the number of papers, and it is worth being explicit about why. The merged file holds **11,652,131 references** in total — an average of about 35 per paper among the papers that have any — yet only 668,452 of them, roughly **5.7%**, connect two corpus members. The other 94% point outside and are dropped. What survives is a sparse graph: on average 1.7 edges per paper, 210,023 papers with at least one outgoing in-corpus link, and 167,699 papers ever cited from inside.

One practical wrinkle for anyone reading the outputs: the country, title, and journal columns in the current `papers_corpus.csv` are empty, because the metadata file was not passed on the run that produced it. The populated legacy copy at `output/old/papers_238k.csv` is what the routing stage reads for those fields.

---

## 8. Stage 5 — relevance and persistence

[`citation_pipeline/step3_citation_relevance.py`](citation_pipeline/step3_citation_relevance.py) answers the simplest post-publication question: was this paper cited, and did the citations keep coming?

For each paper it records the total number of in-corpus citations received, the first and last year it was cited, how many distinct years contained at least one citation, the span between first and last, years since the most recent citation, and citation counts in the trailing three- and five-year windows.

The distinctive measure here is **persistence**:

\[
\text{persistence\_fraction} = \frac{\text{number of distinct years with at least one citation}}{\text{number of eligible years since publication}}
\]

This separates sustained attention from a single burst. Ten citations spread over ten different years and ten citations all arriving in one year produce the same total but very different persistence. Papers that were never cited, or that have no eligible follow-up years, get a missing value rather than a zero — a distinction that matters, because "not yet observable" is not the same as "observed to be zero."

Outputs are `output/citation_relevance.csv` (one row per corpus paper) and `output/annual_citations.csv` (one row per paper-year with at least one citation).

Of the 392,290 papers, **167,699 (42.7%) were cited at least once** within the corpus. Among those that were cited, the median is 2 citations and the mean is about 4 — with a long tail reaching 1,560.

---

## 9. Stage 6 — replacement, first formulation: citation mass share

The project has **two** distinct measures both called "replacement." They ask related questions in genuinely different ways, and conflating them would be a mistake. This is the first.

[`citation_pipeline/step4_citation_replacement.py`](citation_pipeline/step4_citation_replacement.py) asks: *of all the citation traffic flowing to this paper and to the papers it built on, what share goes to this paper?*

**Ancestry.** The paper's lineage is found by walking *outward* along its own references — the papers it cites, then the papers those cite, and so on. This is a **breadth-first walk**, meaning it explores one full hop before starting the next. Depth 1 is the direct references; depths 2 and 3 progressively widen the net. The accumulated set is capped at 5,000 papers so that a hub paper cannot make the walk explode; the same cap is used in the routing stage.

**Score.** For a follow-up window, let *F* be the number of citations the focal paper received and *A* the number received by everything in its ancestry. Then:

\[
\text{replacement score} = 100 \times \frac{F}{F + A + 5}
\]

The `+5` is a smoothing constant. It prevents a paper with one citation and an ancestry with none from scoring a perfect 100 on the strength of a single event. It also means the score never quite reaches 100.

The score is computed for three windows — the last three years, the last five years, and the full follow-up — at each of the three ancestry depths, giving nine columns per paper.

Outputs are `output/replacement_annual.csv` (one row per paper, depth, and year) and `output/replacement_summary.csv` (one row per corpus paper). **210,023 papers (53.5%) receive a score**; the rest have no in-corpus outgoing references, so they have no lineage to compare against and are left missing rather than zero.

The resulting distribution is heavily concentrated near zero. On the full-window depth-1 score the median is 0.29, the mean 7.0, the maximum 94.9, and only 113 papers exceed 80. On the three-year window the median is exactly 0, since most papers receive no citations at all in any given three-year stretch. In other words, for most papers the field still cites the ancestry far more than the paper itself — which is unsurprising, since ancestry pools are typically much larger than any single paper.

---

## 10. Stage 7 — replacement, second formulation: later-paper routing

The second formulation lives in [`citation_pipeline/replacement/`](citation_pipeline/replacement/) and reframes the question around *decisions made by individual later papers* rather than aggregate citation mass.

The motivating idea: when a later paper sits down to cite this area, does it cite the focal paper *instead of* the older work, or does it cite both? Aggregate mass cannot answer that, because it never looks at who is doing the citing. Counting later papers can.

### Eligibility

A paper can serve as a focal paper only if four things hold: its publication year is known; a complete three-year follow-up window exists in the data (`t+3` must not exceed the last year present); it has at least one direct in-corpus reference, so it has a lineage at all; and its relationships are evaluable on the graph. Critically, the focal paper is **not** required to have been cited — "nobody cited it" is a legitimate finding, not an exclusion.

Every exclusion is counted, and nothing is dropped silently. `citation_routing_paper_level.csv` deliberately carries **all 392,290 papers**, with an `exclusion_reason` column and missing scores for the ineligible ones, rather than shrinking to the eligible set:

| | Papers |
|---|---:|
| Candidates | 392,290 |
| Excluded: unknown year | 0 |
| Excluded: incomplete three-year follow-up | 74,088 |
| Excluded: no direct in-corpus references | 157,316 |
| **Eligible** | **160,886** |

### Classification

Ancestors here are **direct references only** — the papers the focal actually cites. The deeper walk is retained as a sensitivity check but never as the headline, for a reason the results make plain.

Within the follow-up window, every paper that cites the focal, or any ancestor, or both, is examined and placed in **exactly one** of three groups:

- **F, focal-only** — cites the focal and none of its ancestors.
- **B, both** — cites the focal *and* at least one ancestor.
- **A\*, ancestor-only** — cites ancestors but not the focal.

The unit is deliberately the later paper, not the citation link. A later paper that cites six of the focal's ancestors is one event in group A\*, not six. Assertions in the code verify that the three groups partition the relevant set exactly.

From the counts \(N_F, N_B, N_A\) and their total \(N_T\) come the shares \(P_F, P_B, P_A\) and a disruption score:

\[
D = \frac{N_F - N_B}{N_T}
\]

\(D\) is positive when later papers tend to cite the focal *instead of* its lineage and negative when they tend to cite them together. It is left on its natural −1 to +1 scale rather than rescaled. When \(N_T = 0\) — nobody relevant appeared in the window — every proportion is **missing, not zero**, and no smoothing constant is added anywhere in this stage.

### What the results showed

| | |
|---|---:|
| Eligible focals | 160,886 |
| With any evidence (\(N_T > 0\)) | 136,698 |
| With \(N_T \geq 3\) / \(\geq 5\) / \(\geq 10\) | 103,546 / 84,446 / 59,431 |
| Pooled event shares, F / B / A | 0.030 / 0.018 / 0.953 |
| Pooled disruption \(D\) | 0.012 |
| Mean per-paper \(P_F\) | 0.127 |
| Mean \(N_T\) (median) | 23.6 (5) |
| Focals with \(N_B = 0\) | 79.2% |

Two features stand out. First, **ancestor-only routing dominates overwhelmingly** — 95% of all events. Later papers overwhelmingly cite the lineage without citing the focal, which is the arithmetically expected outcome when a lineage contains many papers and the focal is one. Second, the **both** group is very thin: four-fifths of focal papers are never once co-cited with any of their own references, which sharply limits how much signal \(D\) can carry at the paper level.

The two sensitivity analyses behave as theory predicts. Widening ancestry from direct references to three hops inflates mean \(N_A\) from 22.5 to 115.1 — the ancestor-only pool grows mechanically with depth, so deeper ancestry does not reveal more replacement, it just dilutes \(P_F\). This is precisely why direct references are the primary definition. Extending the window from three to five years raises mean \(N_T\) from 23.6 to 34.6 and shifts the pooled shares only slightly (F rises from 0.030 to 0.037), suggesting the three-year window captures most of the pattern.

One reporting subtlety the outputs handle explicitly: the **mean of per-paper proportions** and the **pooled proportion across all events** are different quantities and differ substantially here (0.127 versus 0.030). The per-paper mean gives every paper equal weight regardless of evidence, so papers with a single event count as much as papers with hundreds. The pooled figure weights by events. Both appear in `citation_routing_by_year.csv`; neither is a substitute for the other.

---

## 11. Stage 8 — adding a conceptual dimension

Raw routing establishes *that* later papers bypassed the lineage. It cannot say whether they were working on the same topic. A later paper might cite the focal instead of its ancestors because it genuinely supersedes them, or because it wandered in from an unrelated field and happened to need one reference.

[`analysis2_mesh_routing.py`](citation_pipeline/replacement/analysis2_mesh_routing.py) adds subject-term similarity as a **second, independent dimension**. It never relabels a single routing group — the F/B/A assignments from Stage 7 are used exactly as they came.

### Measuring conceptual similarity

Comparing term lists naively would be dominated by terms every paper carries. Sharing `Humans` says nothing; sharing `Cricothyrotomy` says a great deal. So each term is weighted by **inverse document frequency**:

\[
\text{IDF}(m) = \ln\!\left(\frac{N}{n_m}\right)
\]

where *N* is the number of papers with terms and \(n_m\) the number carrying term *m*. A term in nearly every paper gets a weight near zero; a rare term gets a large one. The logarithm is natural.

Similarity between two papers is then a **weighted Jaccard index** — the shared terms' total weight divided by the combined terms' total weight. The unweighted version (a plain count-based overlap ratio) is computed alongside for comparison.

For each routing event the code measures two similarities: between the later paper and the focal, and between the later paper and the *closest* of the focal's ancestors. The maximum over ancestors is used rather than the average, deliberately — a later paper typically continues one specific thread of a lineage, so resembling one ancestor closely is the meaningful signal, and averaging across a dozen unrelated ancestors would wash it out. The mean is retained as a sensitivity measure.

A combined weight, \(W = \max(S_F, S_{A,\max})\), captures how conceptually connected a later paper is to this neighbourhood at all. Re-weighting the three groups by \(W\) yields semantic counterparts to every raw quantity. When either paper has no usable terms, the similarity is recorded as **missing with a stated reason** — never silently set to zero, which would falsely assert dissimilarity.

### Does the similarity measure work?

Before trusting semantic weights, the stage tests whether they discriminate at all. For every observed routing event it draws a **random paper from the same publication year** and computes the same similarities. If real citation-linked pairs are no more similar than random same-year pairs, the whole dimension is noise. The random seed is fixed at 42 so the check reproduces.

| Measure | Linked pairs | Random same-year | Cliff's delta |
|---|---:|---:|---:|
| Similarity to focal | 0.046 | 0.007 | 0.466 |
| Similarity to closest ancestor | 0.091 | 0.018 | 0.606 |

**Cliff's delta** is a rank-based effect size: pick one pair from each group at random and it reports how much more often the first exceeds the second, on a −1 to +1 scale. Values around 0.47 and 0.61 are large. Citation-linked papers are genuinely, substantially more alike than chance — the measure works.

Similarity also separates the routing groups in an interpretable way. The **both** group is the most conceptually tight (0.122 to the focal, 0.152 to the nearest ancestor), which fits: papers citing a focal *and* its lineage are working squarely inside that topic. Focal-only papers are intermediate (0.090), and ancestor-only papers are the loosest (0.043) — consistent with a large, diffuse pool of papers touching the lineage tangentially.

### Does weighting change the answer?

Mostly no, at the population level; noticeably yes, at the extremes.

| | |
|---|---:|
| Eligible focals carrying terms | 155,581 of 160,886 (96.7%) |
| Routing events processed | 3,798,360 |
| Events with a usable weight | 3,665,257 (96.5%) |
| Papers with a defined semantic score | 132,407 |
| Spearman, raw vs semantic \(P_F\) | 0.907 – 0.925 |
| Top-100 papers shared between the two rankings | **61 of 100** |

The rank correlation above 0.9 says semantic weighting does not overturn the broad ordering. But only 61 of the top 100 papers are common to both lists, so the extreme tail — precisely where one would go looking for exemplar cases — is genuinely reshuffled. The honest reading is that raw routing is robust as a population measure, while any specific "most disruptive papers" list should be reported under both weightings.

---

## 12. Stage 9 — joining everything together

[`citation_pipeline/step5_join_evans_shi.py`](citation_pipeline/step5_join_evans_shi.py) restricts the relevance and mass-share replacement tables to the 317,779-paper novelty cohort and writes `output/coverage_report.txt`, the single best place to check corpus-level counts.

[`citation_pipeline/analyze_integrated_results.py`](citation_pipeline/analyze_integrated_results.py) then assembles five pillars per paper — `context_novelty`, `content_novelty`, `total_citations_in_corpus`, `persistence_fraction`, and `replacement_score_full_depth1`, that last being the full-window depth-1 mass-share score from Stage 6. Each is **top-normalised** — divided by the maximum observed in the cohort, so every pillar lands on 0 to 1 with the leader at exactly 1 — and the five are averaged with equal weight into `composite_equal_weight`.

Two properties of that composite deserve flagging whenever it is used. Missing values are **filled with zero before normalising**, so a paper with no replacement score is treated as having the worst possible replacement rather than as unmeasured — and 36% of the cohort has no replacement score. And top-normalisation is dominated by whichever paper holds the maximum, making the scale sensitive to a single outlier. The code's own summary calls the composite exploratory, which is the right posture.

Note that the script's default paths point at `ESI/Current/results/`, while the live novelty CSVs sit one level up in `ESI/Current/`. Pass the paths explicitly when re-running.

---

## 13. Reading the results honestly

Some numbers in these outputs are structural and trustworthy; others are noisy and easy to over-read.

**Structural and reliable.** Coverage counts, exclusion counts, edge counts, and the pooled event shares rest on the whole corpus. If the pooled ancestor-only share is 95%, that is simply what the graph contains.

**Noisy at the paper level.** A paper with \(N_T = 2\) can score \(P_F = 1.0\) on the strength of two events. Nothing about that classification is wrong — those two papers really did cite the focal without its lineage — but the *score* is a two-sample estimate and should not be ranked against a paper with two hundred events. The median \(N_T\) is 5. For paper-level claims, filter to \(N_T \geq 3\) or \(N_T \geq 5\); the outputs carry those flags precomputed.

**Two things called replacement.** Stage 6 is a share of citation mass with a smoothing constant, computed over three ancestry depths and three windows. Stage 7 is a partition of later papers with no smoothing, over direct ancestors in a three-year window. They will disagree, and they should. Cite whichever you mean by name.

**Two ways to average.** Per-paper means and pooled event proportions answer different questions and differ by a factor of four here. State which one a figure uses.

**Depth is not free.** Deeper ancestry does not find more replacement; it mechanically enlarges the ancestor-only pool and pushes \(P_F\) down. Direct references are the primary definition for exactly this reason.

**Routing is not causation.** A high focal-only share means later papers cited this paper without citing its references. It does not establish that the paper *caused* them to stop. Authors cite for many reasons — convenience, recency, review articles standing in for primary sources. The measure is observational and the reports say so.

**Novelty depends on a floor.** The choice between the raw and faithful floors changes which papers sit at the ceiling and therefore who wins the extreme tail. The faithful floor creates thousands of ties near 18.42; the raw floor creates almost none. Report which one a ranking used.

---

## 14. Signals of a self-contained corpus

These measures work best when a corpus is reasonably self-contained: when papers mostly cite each other rather than reaching outside. That is a desirable property to know about, not a requirement the pipeline enforces — and every diagnostic needed to assess it is already produced.

**How much bibliography stays inside.** Compare the 11.65 million references in the merged file against the 668,452 surviving edges — a retention rate of 5.7%. When the great majority of references leave the corpus, the lineages the routing stage reasons about are small fragments of each paper's actual intellectual debt. This single ratio is the most direct measure of how self-contained the corpus is.

**How lopsided the routing groups are.** A pooled ancestor-only share of 95% and a both-share under 2% tell you the corpus is wide relative to any individual lineage. `citation_routing_distributions.csv` reports these directly.

**How often a paper is co-cited with its own references.** The \(N_B = 0\) share — 79.2% here — is a compact indicator. In a tight community you would expect substantially more co-citation of a paper alongside the work it built on.

**How much ancestry inflates with depth.** The jump in mean \(N_A\) from 22.5 to 115.1 between depth 1 and depth 3 measures how quickly the reachable neighbourhood balloons. Modest growth suggests contained lineages; steep growth suggests the graph opens onto everything.

**Whether the most-cited papers are field-core.** This is the most diagnostic check and it requires reading titles, not just counts. In the present corpus the top of the in-degree list interleaves genuine field anchors with shared infrastructure that any biomedical literature cites — complication classification systems, sepsis definitions, frailty scales, cancer staging manuals, and in one case an R package for ROC curves. Heavy borrowing of general-purpose methodology at the top of the citation ranking is a sign that the corpus boundary encloses a topic area rather than a citing community.

**How thin the evidence per paper is.** A median \(N_T\) of 5 sets a hard ceiling on paper-level precision no amount of modelling can lift.

A worthwhile note on ranking by raw in-degree: it is tempting to take "the top *N* most cited" as a proxy for "most central to the field," and in this corpus that fails badly. Only 167,699 papers are cited at all, and citation counts collapse fast — rank 100 has 133 citations, rank 1,000 has 44, rank 10,000 has 11, and by rank 100,000 the count is 1. A "top 100,000" cut is therefore almost the entire cited set plus an arbitrary slice of a seventy-thousand-paper tie at one citation. If the goal is topical coherence, select on content or on citation to a curated core, not on in-degree.

---

## 15. Glossary

**Hypergraph, hyperedge** — A network where one connection can join many items at once. Here each paper is one hyperedge joining all of its subject terms simultaneously, which preserves the fact that a paper is a single combination rather than a set of pairs.

**Node** — An individual item in the hypergraph: one MeSH term, or one cited journal.

**Latent block** — One of `K = 20` unnamed thematic groupings the model infers from co-occurrence patterns. "Latent" means never directly observed; nobody labels them.

**Theta** — Each node's vector of 20 numbers describing how strongly it belongs to each latent block. This is what training adjusts.

**Dirichlet distribution** — A standard way to randomly draw a vector of positive numbers that sum to one. Used only to initialise theta.

**Lambda (intensity)** — The model's expected propensity for a given combination. High means ordinary, low means surprising.

**Log-sum-exp** — Doing a product as a sum of logarithms and then exponentiating, to avoid tiny numbers rounding to zero. Numerically safer, mathematically identical.

**Epoch, subepoch, batch** — Nested training loops. An epoch is one full pass over the data; a batch is one small chunk processed at a time; subepochs group batches in between.

**Negative sampling** — Generating combinations that did *not* occur, so the model has counter-examples to push down. Without them it would call everything likely.

**Gradient, learning rate** — The gradient is the direction each parameter should move to fit better; the learning rate is how large a step to take. A shrinking learning rate makes early passes coarse and later ones fine.

**Percentile rank** — A paper's position among its own publication year, rescaled to 0–100. Makes years with different volumes comparable.

**Spearman correlation** — Agreement between two orderings, ignoring exact values. 1.0 means identical ranking. Used both to declare convergence and to compare raw against semantic scores.

**Forward AUC** — A validation check: how often the model scores a real combination above a randomly generated one. 0.5 means guessing.

**Breadth-first walk, ancestry depth** — Exploring a graph one full hop at a time. Depth 1 is a paper's direct references; depth 2 adds their references; depth 3 adds one more layer.

**Focal paper** — The paper currently under analysis, whose lineage and later citers are being examined.

**Routing groups F / B / A\*** — Later papers that cite the focal only, both the focal and its lineage, or the lineage only.

**Disruption score** — \((N_F - N_B)/N_T\). Positive when later papers cite the focal instead of its lineage; negative when they cite both together.

**IDF (inverse document frequency)** — A weight that makes rare terms count more than ubiquitous ones. `Humans` gets almost no weight; a rare procedure term gets a lot.

**Jaccard index** — Overlap between two sets: what they share divided by what they cover together. The weighted version substitutes IDF weights for plain counts.

**Bootstrap confidence interval** — An uncertainty range built by repeatedly resampling the observed data and re-computing the statistic.

**Cliff's delta** — A rank-based effect size on a −1 to +1 scale: how much more often a value drawn from one group exceeds one drawn from the other.

---

## 16. File map

### Novelty side (`ESI/`)

| Script | Reads | Writes |
|---|---|---|
| `Intermediary/build_pmid_terms_wide_from_xml.py` | Raw XML | `pmid_terms_wide_from_xml.csv` |
| `Intermediary/filter_pmid_terms_ge2.py` | terms wide | `pmid_terms_ge_2.csv` |
| `Intermediary/backfill_cited_pmids_epmc_openalex.py` | backfill queue | `pmid_cited_pmids_wide_epmc_openalex.csv` |
| `Intermediary/merge_pmid_cited_pmids.py` | XML + API refs | `merged_pmid_to_cited_pmid.csv` |
| `Intermediary/build_pmid_epmc_journal.py` | cited PMIDs | `pmid_epmc_journal.csv` |
| `Intermediary/clean_pmid_epmc_journal.py` | journal names | `pmid_epmc_journal_cleaned.csv` |
| `Intermediary/merge_pmid_journal.py` | journal sources | `merged_pmid_to_journal.csv` |
| `Intermediary/standardize_pmid_corpus.py` | terms + journals | `standardized_pmid_term.csv`, `standardized_pmid_journal.csv` |
| `Current/content_novelty_evans_shi_tf_fastpg.py` | `standardized_pmid_term.csv` | `content_novelty_evans_shi*.csv`, theta + diagnostics pickles |
| `Current/context_novelty_evans_shi_tf_fastpg.py` | `standardized_pmid_journal.csv` | `context_novelty_evans_shi*.csv`, theta + diagnostics pickles |
| `Current/6-more_seeds/compare_context_evans_shi_runs.py` | seed CSVs | seed-agreement report |

### Citation side (`citation_pipeline/`)

| Script | Reads | Writes |
|---|---|---|
| `step1_extract_csv.py` | Raw XML | `papers_metadata.csv` |
| `step2_build_citation_graph.py` | merged refs, metadata | `papers_corpus.csv`, `citation_edges.csv` |
| `step3_citation_relevance.py` | edges, corpus | `citation_relevance.csv`, `annual_citations.csv` |
| `step4_citation_replacement.py` | edges, corpus | `replacement_annual.csv`, `replacement_summary.csv` |
| `step5_join_evans_shi.py` | steps 3–4 outputs | `*_evans_shi.csv`, `coverage_report.txt` |
| `analyze_integrated_results.py` | novelty + citation outputs | `integrated_evans_shi_analysis.csv`, summary |

### Routing side (`citation_pipeline/replacement/`)

| Module | Role |
|---|---|
| `step4_citation_routing.py` | Entry point; runs Analysis 1 then Analysis 2 |
| `routing_indexes.py` | Graph and year indexes, ancestry, eligibility, F/B/A classification |
| `analysis1_raw_routing.py` | Raw routing, aggregates, coverage, report |
| `analysis2_mesh_routing.py` | IDF similarity, semantic weighting, validation, report |
| `test_synthetic_routing.py` | Hand-built graph with known expected values |

Outputs land in `citation_pipeline/replacement/output/`. From Analysis 1: `citation_routing_paper_level.csv` (all 392,290 papers), by-year, by-country (51 groups), by-journal (top 50), by-novelty-bin (4 groups), plus coverage and distribution tables. From Analysis 2: a paper-level file over the 160,886 eligible focals, an event-level file with all 3,798,360 routing events, a by-year table, similarity distributions, and the group-comparison and validation tables. Three reports tie it together — `citation_routing_analysis.md`, `mesh_aware_citation_routing_analysis.md`, and `citation_routing_results_summary.md`.

### Re-running the routing stages

```bash
cd citation_pipeline/replacement
python step4_citation_routing.py                     # both analyses, ~9.5 minutes
python step4_citation_routing.py --analysis2-only    # reuse Analysis 1 checkpoint
python test_synthetic_routing.py                     # unit checks only
```

The entry point runs the synthetic tests first and refuses to continue if they fail. Analysis 1 then writes `analysis1_routing_checkpoint.npz`, a checkpoint of the F/B/A groups, so the semantic stage can be re-run under different similarity settings without recomputing the raw routing. On the last full run Analysis 1 took 138 seconds, Analysis 2 took 419 seconds, and the whole job 566 seconds. Everything it prints is also captured in `output/run_log.txt`.

The upstream stages are re-run individually from `citation_pipeline/` in numeric order, and require the merged bibliography file to be present.
