# What this project does — a plain-English guide

This guide assumes no background in statistics, machine learning, or bibliometrics. There are no formulas in it. If you want the technical version, read [`PIPELINE.md`](PIPELINE.md); if you want the raw equations, read [`citation_pipeline/README.md`](citation_pipeline/README.md).

---

## The two questions

We have a large collection of medical research papers. For each one, we try to answer two questions.

**Question 1: when this paper came out, was it doing something unusual?**

Every paper is about a combination of topics. Most combinations are ordinary — a paper about surgery, infection, and mortality is covering well-trodden ground together. Occasionally a paper connects topics nobody had connected before. We want to spot those automatically, across hundreds of thousands of papers, without anyone reading them.

**Question 2: after it came out, did the field start citing it instead of the older work it was built on?**

Here's the idea behind this one. No paper appears from nowhere. Every paper has a bibliography — the earlier papers it relied on. Think of that bibliography as the paper's **ancestry**, like a family tree of ideas.

Now imagine a new paper comes along a few years later, working in the same area. It has a choice about who to credit. It could cite our paper. It could cite the older ancestry papers. It could cite both. If, over time, new papers increasingly cite our paper *and stop citing its ancestry*, that looks like our paper has **absorbed** or **replaced** the older work — it became the thing you cite instead of the originals.

A real-world analogy: once a good textbook exists, people cite the textbook rather than the dozens of original articles it summarises. The textbook has replaced its own ancestry. We're looking for that pattern, automatically, at scale.

---

## The ingredients

Everything starts from one file: a 7.8-gigabyte download from PubMed, the main index of medical research. It contains about **392,290 papers** published between **2000 and 2026**.

For each paper, we pull out three things:

1. **Basic facts** — title, journal, year, country.
2. **Subject tags** — PubMed employs people to tag every paper with standardised subject labels, from a controlled list. A paper might be tagged `Anesthesia, General`, `Treatment Outcome`, `Humans`. These tags are how we tell what a paper is *about* without reading it.
3. **Its bibliography** — the list of earlier papers it cites.

That fixed set of 392,290 papers is what we call the **corpus**. It matters a great deal, and it's the first thing to understand about the whole project: **we only ever count citations where both papers are inside the corpus.** If one of our papers cites something outside the collection, we can't see it. More on why that matters at the end.

### A gap we had to fill

PubMed is inconsistent about bibliographies. Many records simply don't include one, even for papers that obviously have one. If we'd ignored that, those papers would have silently vanished from the analysis.

So for every paper missing a bibliography, we asked two other services — **Europe PMC** and **OpenAlex** — what that paper cites, and used their answer. The rule was simple: use PubMed's own list if it has one, otherwise use what the websites told us, never a blend of the two.

After that patching, **336,011 papers (86%)** have a bibliography. Together they contain about **11.7 million references**.

---

## Step by step, in plain words

### Step 1: Build a who-cites-whom map

We go through all 11.7 million references and keep only the ones that point from one corpus paper to another. We throw away self-citations and count a pair only once.

That leaves **668,452 citation links**.

Notice how small that is compared to 11.7 million. Only about **6%** of all references stay inside the collection; the other 94% point to papers we don't have. This is the single most important limitation of the whole project, and we'll come back to it.

### Step 2: Score how unusual each paper was ("novelty")

This is the most technical part, so here's an analogy.

Think of each paper as a **recipe**, and its subject tags as **ingredients**. We show a computer every recipe published before a given year and let it work out which ingredients normally go together. It isn't told anything in advance — no "this is Italian cooking." It invents **20 unnamed groupings** of its own and sorts ingredients into them based purely on what co-occurs.

Once it has done that, you can hand it a new recipe and it will tell you how expected that combination looks. All the ingredients from the same grouping? Ordinary. Ingredients pulled from groupings that never mix? Surprising. We flip that around so **surprising means a high novelty score**.

Two details make this trustworthy:

- **A paper is only ever judged against the past.** A paper from 2010 is scored using what the computer learned from papers before 2010. It is never judged against a world that already contains it. Otherwise everything would look unsurprising in hindsight.
- **We score papers in two ways.** Once on their subject tags (what the paper is *about*, which we call **content**), and once on the journals in their bibliography (what intellectual neighbourhood it's drawing from, which we call **context**). A paper can be ordinary in one sense and unusual in the other.

Because the computer starts from a random guess, we ran the whole thing repeatedly — ten separate runs for the journal version — and averaged the results, then checked that independent halves of those runs agreed about which papers were unusual. One run alone could be luck.

### Step 3: Check whether anyone cited the paper at all

Simple counting, with one wrinkle worth explaining.

Of our 392,290 papers, **167,699 (43%)** were cited at least once by another paper in the collection. Among those, the typical paper got just **2 citations**. The most-cited got **1,560**.

The wrinkle is **persistence**. Ten citations arriving in a single year and ten citations spread over ten years are very different things — a flash of attention versus lasting relevance — but they produce the same total. So we also record *how many separate years* a paper was cited in, as a fraction of the years it has been available.

### Step 4: The replacement question, first attempt

Our first approach asks: **of all the attention going to this paper and its ancestry combined, what share goes to the paper?**

Add up the citations our paper received. Add up the citations everything in its ancestry received. The score is the paper's share of that total.

We added a small cushion to the arithmetic so that a paper with a single citation and an ancestry with none doesn't score a perfect 100% off one event.

**210,023 papers** get a score. The rest cite nothing inside the collection, so they have no ancestry to be compared against — they're recorded as "not measurable," deliberately not as zero.

Results are low across the board: the typical score is well under 1%. That's not really a surprise. An ancestry is usually dozens of papers, and they're competing against one. The deck is stacked.

### Step 5: The replacement question, second attempt (the better one)

The problem with Step 4 is that it only counts *volume of attention*. It never looks at who is doing the citing, so it can't see individual choices being made.

So the second approach counts **later papers** instead. For each paper, we look at everything published in the next three years that cites it, its ancestry, or both, and sort each one into exactly three buckets:

- **Cites only our paper** — it credited us and skipped the older work entirely.
- **Cites both** — it credited us *and* the older work.
- **Cites only the ancestry** — it went straight to the older work and ignored us.

The important design choice: **we count later papers, not citations.** A paper that cites six of our ancestry papers counts as *one* vote for "only the ancestry," not six. We're measuring decisions, not volume.

From these three buckets we compute how often our paper got cited instead of its ancestry. A paper where later work consistently cites it *rather than* its sources looks like a replacement. A paper always cited *alongside* its sources does not.

**160,886 papers** qualify for this analysis. To qualify, a paper needs a known year, a full three years of follow-up in our data, and at least one reference inside the collection. Notably, it does *not* need to have been cited — "nobody cited this" is a real finding, not a reason to exclude it. Every exclusion is counted and reported; nothing disappears quietly.

### Step 6: Check they were even talking about the same thing

Step 5 can tell us a later paper cited our paper and skipped its ancestry. It can't tell us *why*. Maybe our paper genuinely superseded the older work. Or maybe the later paper was from a completely different field and just happened to need one reference.

So we check whether the papers involved are actually about the same topic, using their subject tags.

A naive overlap count would be useless here, because some tags are on nearly everything. The tag `Humans` appears on **220,216** of our papers — sharing it tells you almost nothing, like noting two books are both "books." A rare, specific tag is far more informative.

So we weight tags by how rare they are: common tags barely count, rare shared tags count heavily.

**Then we tested whether this measure works at all**, which matters more than the measure itself. For every real citation pair, we also compared our paper against a *randomly chosen* paper from the same year. If genuine citation pairs were no more similar than random pairs, the whole thing would be noise.

They weren't. Real citation-linked papers scored roughly **five to seven times** more similar than random pairs, depending on which comparison you make. The measure detects something real.

---

## What we found

**Later papers overwhelmingly cite the ancestry and ignore the focal paper.** About **95%** of all the "votes" fall in that bucket. This is mostly just arithmetic — an ancestry is many papers and the focal is one — but it means the replacement signal we're hunting for is rare.

**Papers are hardly ever cited alongside their own sources.** For **79%** of papers, not one single later paper cited both it and its ancestry. That's a striking amount of absence, and it limits how much the measure can tell us about any individual paper.

**There isn't much evidence per paper.** The typical paper has only **5** later papers to learn from. You can compute a precise-looking percentage from 5 observations, but you shouldn't trust it. This is why the analysis also reports results restricted to papers with more evidence.

**Adding the topic check reshuffles the extremes but not the overall picture.** The two methods broadly agree on ranking. But of the top 100 papers by the simple method, only **61** also appear in the top 100 once topic similarity is accounted for. So the headline list of "most disruptive papers" depends on which method you use — which is exactly why both are reported rather than blended into one number.

---

## What to be careful about

**This shows patterns, not causes.** If later papers cite our paper and not its sources, we have observed a pattern. We have *not* shown our paper caused anyone to stop citing anything. Researchers cite things for all sorts of mundane reasons — convenience, recency, or citing one review article instead of the twenty studies inside it.

**The collection is leaky.** Only 6% of references stay inside it. So the "ancestry" we reason about is a small fragment of what each paper actually drew on. Every number here describes this collection, not the whole of science.

**Small numbers look more precise than they are.** A paper with 2 later papers can score a flawless 100%. The classification is correct; the percentage is nearly meaningless. Always check how much evidence sits behind a score.

**"Most cited" is not "most important."** Citation counts collapse fast: the 100th-ranked paper has 133 citations, the 10,000th has 11, and by rank 100,000 it's down to a single citation. And the most-cited papers aren't always the field's defining works — they include general-purpose tools that any medical research cites, like surgical complication scoring systems, sepsis definitions, and in one case a piece of statistics software. Being cited a lot can mean a paper is useful infrastructure rather than central to a topic.

**One combined score exists, but treat it as exploratory.** There's a final step that squashes five measures (two novelty scores, citation count, persistence, replacement) into a single ranking. It's convenient, but it treats "we couldn't measure this" as "this scored zero," and roughly a third of papers are missing a replacement score. The code's own summary labels it exploratory, and that's the right way to read it.

---

## Words you'll see

**Corpus** — the fixed collection of 392,290 papers. Everything is measured inside it.

**Citation** — a paper formally crediting an earlier paper in its bibliography.

**Ancestry (or lineage)** — the earlier papers a given paper cites. Its family tree of ideas.

**Focal paper** — whichever paper we're currently examining.

**Subject tags (MeSH)** — standardised topic labels that PubMed staff assign to every paper, drawn from a fixed vocabulary.

**Novelty** — our score for how unusual a paper's combination of topics was, judged only against what came before it.

**Content vs context** — content novelty looks at a paper's subject tags; context novelty looks at the journals in its bibliography.

**Persistence** — whether citations kept arriving over many years, rather than all at once.

**Replacement / routing** — whether later papers cite a paper *instead of* the older work it was built on.

**Disruption score** — a single number summarising that: high when later work cites the paper rather than its sources, low or negative when it cites both together.

---

## Where to look next

| If you want | Read |
|---|---|
| The technical walkthrough, stage by stage | [`PIPELINE.md`](PIPELINE.md) |
| The actual equations | [`citation_pipeline/README.md`](citation_pipeline/README.md) |
| The findings, with tables | `citation_pipeline/replacement/output/citation_routing_results_summary.md` |
| Corpus and coverage counts | `citation_pipeline/output/coverage_report.txt` |
