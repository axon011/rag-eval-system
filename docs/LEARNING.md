# How the evaluation works, and how to read it

This file explains what the numbers in the README mean, where they come from,
and why the old ones were not worth quoting. Every number here is copied from a
file in `eval/results/`; the file is named next to it.

## 1. Why the old number was meaningless

The old README reported hit@5 = 0.94 (47 of 50). Three things made that number
say almost nothing:

1. **The answer was written into the corpus with the question on top.**
   `eval/build_corpus.py` built the corpus from the test set itself: for each of
   the 50 questions it wrote a section whose heading was the question text and
   whose body was the gold passage. A query then matched its own heading word
   for word. BM25 finds exact word overlap trivially, so retrieval "found" the
   gold passage because the question was printed above it.
2. **There were no distractors.** The corpus held only the 50 gold passages, one
   short section each. A retriever only has to pick the right one out of 50
   short, topically distinct sections.
3. **The hit test was a string match on truncated text.** A hit meant that the
   first 60 characters of the gold passage appeared in a retrieved source, and
   the sources were cut to 200 characters before the check.

It also ran with query rewrite off while the API default was on, so it did not
measure the configuration a user got.

A useful test for any eval: could a system that understands nothing still score
well? Here, yes. A keyword matcher scores near the ceiling.

## 2. The new benchmark

**Dataset.** BEIR SciFact, test split: 5,183 scientific abstracts, 300 queries,
339 relevance labels (`eval/results/scifact_retrieval.json`, `provenance.dataset`).
Each query is a scientific claim, for example "0-dimensional biomaterials lack
inductive properties.", and the labels say which abstracts hold the evidence.
Experts wrote the claims and the labels; nobody wrote the corpus around the
queries. Most queries have exactly one relevant abstract among 5,183.

`python -m eval.download_scifact` downloads the zip from the BEIR mirror and
refuses it unless its sha256 matches the pinned value. The data is CC BY-NC 2.0
and is not committed.

**What is measured.** `eval/bench.py` indexes every abstract (title + text) as
one point with the app's own `Retriever` and ranks each query three ways:

- **BM25**: `rank_bm25.BM25Okapi` with the app's tokenizer (lowercase,
  alphanumeric runs, no stemming, no stopword list).
- **dense**: `all-MiniLM-L6-v2` embeddings, cosine similarity in an in-memory
  Qdrant collection.
- **hybrid**: the app's `hybrid_retrieval`: the top 20 from each of the above,
  fused with reciprocal rank fusion (RRF, k = 60), top 10 kept.

So the benchmark exercises the same code the API runs, not a copy of it.

## 3. What each metric means

For one query, take the ranked list the system returns. Then:

- **recall@k**: of the relevant abstracts, what share is in the top k. With one
  relevant abstract this is 1 or 0: was it in the top k?
- **MRR@10** (mean reciprocal rank): 1 / the rank of the first relevant
  abstract, or 0 if none is in the top 10. Rank 1 gives 1.0, rank 2 gives 0.5,
  rank 10 gives 0.1. It rewards putting the answer first.
- **nDCG@10** (normalized discounted cumulative gain): each relevant abstract in
  the top 10 adds 1 / log2(rank + 1), and the sum is divided by the best
  possible sum. It rewards finding all relevant abstracts and ranking them high.
  It is the standard headline metric for BEIR, which is why the published
  baselines use it.

Each number in the tables is the mean over the 300 queries. The code is
`eval/metrics.py`, and `tests/test_eval_metrics.py` checks it against values
worked out by hand.

**Confidence intervals.** 300 queries is a sample. The interval in brackets is a
95% percentile bootstrap: draw 300 queries with replacement, compute the mean,
repeat 1,000 times (seed 0), and take the 2.5th and 97.5th percentiles. Read it
as: with another sample of similar queries, the mean would likely land in this
range. For BM25 nDCG@10 the interval is about ±0.05 wide, so differences of
0.01 between two systems mean nothing on their own.

**Paired differences.** To compare two systems, do not check whether their
intervals overlap. Both systems ran on the same queries, so compute the
difference per query and bootstrap that. Easy and hard queries are shared,
which removes most of the noise. If the interval of the difference excludes
zero, the difference is unlikely to be luck. These are in the second table of
`eval/results/scifact_retrieval.md`.

## 4. Checking the benchmark against a published number

If a reimplemented baseline is far from the published value, the harness
probably has a bug (wrong split, document ids mapped wrong, qrels misread), and
nothing it says about other systems can be trusted.

Published BM25 nDCG@10 on SciFact:

- BEIR paper (Thakur et al., 2021, arXiv 2104.08663, Table 2): **0.665**, BM25
  in Elasticsearch, title and text indexed as separate fields.
- Pyserini reference runs (Kamalloo et al., 2023, arXiv 2306.07471, Table 3):
  0.665 multifield, **0.679** flat (title and text as one field, like ours),
  0.672 flat with word-piece tokens.

Ours is **0.652 [0.604, 0.697]**: 0.013 below BEIR and 0.027 below Pyserini
flat. Both published values sit inside our interval, so the harness reads the
split, the qrels and the document ids correctly. The gap that remains has a
known cause: those systems use Lucene's BM25 with its own analyzers, while ours
is `rank_bm25` with its default parameters (k1 = 1.5, b = 0.75) and the app's
plain tokenizer, which does no stemming and keeps stopwords. Three published
BM25 variants differ from each other by up to 0.014 on the same data, so a
0.013 to 0.027 gap from a simpler tokenizer is the size you would expect.

## 5. How to read the ablation

From `eval/results/scifact_retrieval.md`, nDCG@10 with paired differences:

- **Hybrid beats either method alone.** hybrid 0.690 against BM25 0.652
  (difference +0.038 [+0.015, +0.061]) and dense 0.645 (+0.045 [+0.025, +0.069]).
  Both intervals exclude zero. Recall@10 gains more (+0.060 over BM25): fusion
  mostly rescues abstracts that one method ranks 11th to 20th.
- **BM25 and dense are tied.** dense - BM25 = -0.007 [-0.047, +0.029]. On
  scientific claims, exact term overlap (gene names, drug names) is worth as
  much as a small general-purpose embedding model.
- **The RRF constant barely matters.** k = 10 vs k = 60: +0.003 [-0.000, +0.007];
  k = 100 gives the same top 10 as k = 60 here. With two lists of 20, the
  constant only reorders documents that sit at similar ranks in both lists.
  This is a real result: k is not a knob worth tuning on this data.
- **Query rewrite hurts, a lot.** With llama3.2:3b rewriting each query first,
  hybrid nDCG@10 falls from 0.690 to 0.627 (-0.063 [-0.099, -0.032]) and BM25
  from 0.652 to 0.524. The cause is visible in
  `eval/results/scifact_rewrites_llama3.2-3b.json`: all 300 rewrites start with
  a preamble such as "Here is a rewritten version of the question", the median
  rewrite is 97 words against 12 for the original, and some invert the claim
  ("lack inductive properties" became "exhibit inductive properties"). The app
  sends that whole output to retrieval. Because of this the API now defaults to
  `rewrite_query = false`, which is also the setting the main table measures.

A negative or zero result is still a result: it tells you where not to spend
effort, and that the default needed changing.

## 6. Answer quality

`eval/answer_quality.py` takes 50 SciFact claims (seed 0) whose gold label is
SUPPORT or CONTRADICT, asks the pipeline (hybrid, top 5, no rewrite, generator
llama3.2:3b) whether each claim is supported, and scores three things:

- **verdict accuracy**: does the answer's first word (SUPPORTED, CONTRADICTED,
  NOT ENOUGH INFORMATION) match the gold label? No judge model is involved, so
  this number does not depend on anyone's opinion. It is also reported for the
  claims whose gold abstract was retrieved, which separates retrieval misses
  from reasoning misses.
- **faithfulness** (judged): Claude Sonnet, through the Claude CLI, splits the
  answer into statements and marks each as supported by the five retrieved
  abstracts or not. The score is the supported share, averaged over answers.
- **answer relevance** (judged): the judge's 1 to 5 rating of whether the answer
  addresses the claim.

The results, every judge prompt and every raw judge reply are in
`eval/results/scifact_answers.json`; `python -m eval.answer_quality rescore`
recomputes the numbers from that file without calling any model.

What a single judge on 50 answers cannot tell you:
- With 50 answers the intervals are wide; small differences are invisible.
- There is no human agreement check. Nobody has measured how often Sonnet's
  "supported" matches a careful human reading of these abstracts.
- One judge has its own biases (for example toward long or confident answers),
  and there is no second judge to compare with.
- Faithfulness says the answer sticks to the retrieved text. It does not say
  the answer is right: a faithful answer built on the wrong abstract is still
  wrong. That is what verdict accuracy is for.

## 7. The regression check

`python -m eval.regression` reruns BM25 and hybrid on all 300 queries and
compares them with `eval/baseline_scifact.json`. Any metric that drops more than
0.01 fails the run, and CI runs it on every push. Both rankings are
deterministic, so unchanged code reproduces the baseline exactly.

CI does not load the embedding model. The dense half of hybrid comes from
`eval/results/scifact_dense_top20.json`, the dense rankings recorded by the last
full run. So CI catches changes to BM25, tokenization, RRF and the hybrid
logic, but not a change to the embedding model or to Qdrant search; rerun
`python -m eval.run_benchmark` for those. When a change is meant to move the
numbers, rerun the benchmark, check the new numbers, and commit a new baseline
with `python -m eval.regression --write-baseline`.
