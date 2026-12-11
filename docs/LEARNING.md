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

## 8. RAGAs: a second measurement of the same answers

The answer-quality run in section 6 uses a judge prompt I wrote. RAGAs is the
standard open-source library for scoring RAG answers, so I scored the same 50
answers with it as a cross-check. Nothing was regenerated: `eval/ragas_run.py`
reads the answers, retrieved abstracts and retrieved ids from
`eval/results/scifact_answers.json` and only adds scores. The result is in
`eval/results/scifact_ragas.json` and `.md`.

The judge is the same model as in section 6, Claude Sonnet through the Claude
CLI, built the way the app's `claude` provider builds it. ragas 0.4 metrics talk
to an LLM through one method, `agenerate(prompt, response_model)`: it gets a
prompt string and a pydantic class, and must return an instance of that class.
`CachedJudge` implements that method. It sends the prompt to Claude, pulls the
JSON object out of the reply and validates it against the class. That is the
whole adapter. The embeddings for answer relevancy are all-MiniLM-L6-v2, the
same local model the retriever uses, through ragas' own `HuggingFaceEmbeddings`.

### What each metric measures and how it is computed

**Faithfulness** (`ragas.metrics.collections.Faithfulness`, 2 judge calls per
answer). Does the answer stick to the retrieved abstracts?
1. The judge rewrites the answer as a list of standalone statements (no
   pronouns, one fact each).
2. The judge gets all five abstracts joined together plus that list, and gives
   each statement a verdict: 1 if it can be inferred directly from the
   abstracts, 0 if not.
3. Score = statements with verdict 1 / all statements.

Result: 0.712 [0.634, 0.780] over the 50 answers.

**Answer relevancy** (`AnswerRelevancy`, STRICTNESS judge calls per answer, 2
here). Does the answer address the question that was asked?
1. The judge reads only the answer, not the question, and writes the question
   it thinks the answer is answering. It also flags the answer as
   noncommittal (vague or evasive) or not.
2. This is repeated STRICTNESS times.
3. Each generated question and the real question are embedded with
   all-MiniLM-L6-v2. Score = mean cosine similarity of the generated questions
   to the real one, or 0 if every repeat flagged the answer as noncommittal.

It is a similarity, not a probability. The real question here starts with a
fixed instruction ("Is the following claim supported or contradicted by the
sources? Start your answer with ..."), which a generated question never
contains, so even a perfect answer does not reach 1.0. Compare answers with each
other on this scale, not with 1.0. It also says nothing about correctness: a
confident wrong answer to the right question scores high. Here it is 0.661
[0.591, 0.721]. The five answers that say NOT ENOUGH INFORMATION score 0: the
judge marks them noncommittal.

The ragas default is 3 repeats. I ran 2, to stay inside the 400-call budget (see
"Calls, cache and budget" below).

**Context recall** (`ContextRecall`, 1 judge call per answer). Did retrieval
find the evidence needed for the right answer?
1. The reference is SciFact's gold rationale: the sentences of the gold
   abstract that annotators marked as the evidence for the claim
   (`build_references` recovers them from the BEIR files).
2. The judge marks each reference sentence 1 if it can be attributed to the
   retrieved abstracts, 0 if not.
3. Score = attributed / all reference sentences.

Because the gold abstract was in the top 5 for 48 of the 50 claims (section 6),
this should be close to 1 for those 48 and close to 0 for the other two. It is a
judged version of a fact we already know from the ids, which makes it a check on
the judge as much as on retrieval. The result, 0.960 [0.910, 1.000], fits: claim
619 missed its gold abstracts and scores 0.0; claims 597 and 1379 cite three or
four gold abstracts, two of them retrieved, and score 0.5. Claim 452 also missed
its gold abstracts but scores 1.0. Its two rationale sentences are general
("gene expression is a fundamentally stochastic process ...") and other retrieved
abstracts say similar things. The judge accepted the first one while noting in its
reason that the abstracts do not mention protein-level variation, so that 1.0 is
generous. Its reply is in the cache file.

**Context precision, ID-based** (`IDBasedContextPrecision`, no judge call). What
share of the retrieved abstracts are relevant?
Score = retrieved ids that are in SciFact's qrels for the claim / retrieved ids.
No LLM is involved, so it costs nothing and has no judge error. The catch: most
claims have one relevant abstract and the pipeline retrieves five, so the best
possible score is 0.2 for most claims. The result is 0.216 [0.192, 0.240]
against a mean ceiling of 0.248. ragas also has LLM variants that judge each
retrieved abstract (one call per abstract, 250 calls here); that did not fit the
budget.

### Why the two faithfulness numbers differ

Both numbers come from Claude Sonnet reading the same five abstracts. The
prompts differ, and on these answers one difference matters most.

The generator was told to start with a verdict, and it often repeats it in a
sentence: "The claim is supported by the sources." My own judge prompt says to
ignore the verdict word. ragas has no such rule. Its first step turns the verdict
sentence into one or more statements, and its second step asks whether the
abstracts directly imply each one. They usually do not: the abstracts never
mention the claim, so "the claim is supported" is a statement about the claim,
not a fact in the text. From `eval/results/scifact_ragas.md`:

- ragas made 249 statements; 57 of them only state the verdict.
- 38 of its 70 unsupported statements are verdict statements.
- Without them, ragas faithfulness is 0.819 [0.734, 0.888] instead of 0.712,
  and the paired difference to my judge shrinks from -0.137 [-0.192, -0.087]
  to -0.031 [-0.072, +0.006], an interval that includes zero.

So "ragas says 0.71, my judge says 0.85" is mostly a definition question: is
the verdict sentence part of what must be grounded? For a verdict task you could
argue either way. For the comparison it means the two numbers are not
interchangeable, and a README should say which definition it reports.

The remaining -0.031 is within noise on 50 answers, but single answers still
differ. ragas splits more finely (about 5 statements per answer) and is stricter
on paraphrase. On claim 1029 it
rejects "reduced IL-2 production underpins ... autoimmune diseases like Type 1
Diabetes", because the abstract describes a mouse model (Idd3), and my judge
accepted it. The rank correlation of 0.68 [0.48, 0.82] says the two mostly agree
on which answers are worse, even where the levels differ.

How to find these: the result file stores ragas' statement list with a verdict
and a reason for each, and the markdown lists, for the four largest
disagreements, the statements each judge rejected and one line on why.

### Calls, cache and budget

Every judge prompt and reply is appended to
`eval/results/scifact_ragas_cache.jsonl`, keyed by the sha256 of the prompt. A
rerun reads the reply from the cache instead of calling the judge, so
`python -m eval.ragas_run` on a fresh clone recomputes every number with zero
calls (it still needs the SciFact download for the reference sentences and the
embedding model). Answer relevancy sends the same prompt twice on purpose, to get
two different questions; the second gets `.1` added to its key, or the cache
would return the first reply twice.

Before each real call, the run appends an "attempt" line to the same file. The
400-call budget counts those lines over every run, so a crash or a killed run
still counts the calls it made. This run made 354 calls in total: 104 in a first attempt whose replies
were thrown away (next paragraph) and 250 in the run that produced the numbers
(50 answers x (2 faithfulness + 2 answer relevancy + 1 context recall)). A second
run from the cache made 0.

The first attempt at this run taught me something. claude-agent-sdk 0.2 loads
the local Claude settings and CLAUDE.md files into every session unless you pass
`setting_sources=[]`. The judge therefore saw my personal assistant
instructions next to the benchmark text, and many of its replies ended with a
line those instructions asked for. The scores were not affected (only the
JSON is parsed), but the judge must see the benchmark text and nothing else. I
threw those 104 replies away, kept their attempt lines so the budget still counts
them, added `JUDGE_OPTIONS = {"setting_sources": []}` with a test, and reran.
The section 6 judge ran in an older environment (claude-agent-sdk 0.1.65), and
none of its 50 saved replies shows the extra line.

### What this run cannot tell you

- One judge model. Both faithfulness numbers come from Claude Sonnet, so
  agreement between them says little about agreement with a human.
- 50 answers. The intervals are wide.
- Answer relevancy at 2 repeats is noisier than at the default 3.
- Context recall depends on the rationale sentences being recovered correctly
  from the BEIR text (a regex split; see the shortcut marker in the code).

## 9. Experiment tracking with MLflow

The JSON result files are the record of truth. MLflow is a way to browse and
compare them. Each eval command can log what it wrote as an MLflow run, and
`python -m eval.mlflow_backfill` logs the files that are already committed.

### What MLflow stores

A **run** is one execution of something you want to compare. It holds:
- **parameters**: settings that describe the run, stored as strings. Here:
  dataset and checksum, method, k, RRF constant, rewrite on or off, model
  names, judge, ragas version, git commit of the code that made the result.
- **metrics**: numbers. Here: every headline metric, plus `_ci_low`, `_ci_high`
  and `_n` next to each, so the interval travels with the mean. MLflow does not
  allow `@` in names, so `ndcg@10` becomes `ndcg_at_10`.
- **tags**: labels for filtering. `eval` (retrieval, answers or ragas),
  `source` (live or backfill) and `result_sha256`, the hash of the result file.
- **artifacts**: files attached to the run. Here the result JSON and markdown.

Runs belong to an **experiment** (`rag-eval-scifact`). A run can have child
runs: the retrieval result is one parent run, `scifact-retrieval`, with one
child per method (`bm25`, `dense`, `hybrid_rrf60`, the other RRF constants and
the rewrite variants). That is what lets the UI put BM25, dense and hybrid side
by side.

### Where it is stored, and when it is written

Logging is off unless you pass `--mlflow` to an eval command or set
`RAGEVAL_MLFLOW=1`. Without either, mlflow is not even imported, so tests and CI
cannot create runs by accident. A test checks that.

By default the store is `mlruns/` at the repo root, which is git-ignored. MLflow
3 refuses its old plain-folder format unless you opt in, so the store is a
SQLite file, `mlruns/mlflow.db`, with the artifacts in `mlruns/artifacts/`. If
`MLFLOW_TRACKING_URI` is set, runs go there instead, for example to the MLflow
server in docker-compose.

### The backfill

`python -m eval.mlflow_backfill` reads `scifact_retrieval.json`,
`scifact_answers.json` and `scifact_ragas.json` and logs each as a run. It
recomputes nothing: the metrics come from the files. It logs a file only once:
before logging, it searches for a backfill run with the same `result_sha256`.
Then it reads the runs back with `mlflow.search_runs` and writes
`eval/results/mlflow_runs.md`. CI runs the backfill into an empty store and
fails if the table it writes differs from the committed one, so that table is
always what the code produces.

### How to read a run

    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

Open http://127.0.0.1:5000, pick the `rag-eval-scifact` experiment, and expand
`scifact-retrieval` to see its child runs. Select `bm25`, `dense` and
`hybrid_rrf60` and click Compare: the parameter table shows what differs
(method, RRF k), the metric table shows nDCG@10 with its interval bounds. The
Artifacts tab of a run holds the exact file the numbers came from, and the
`git_commit` parameter says which code produced it.

The UI shows means. It does not tell you whether a difference is real. For that,
read the paired differences in the result file (section 5): hybrid minus BM25 is
+0.038 nDCG@10 with an interval that excludes zero; RRF k = 10 minus k = 60 is
+0.003 with one that touches it.

### Questions you may be asked

- *Why run ragas if you already had a judge?* To check my own prompt against a
  standard one on the same answers. They disagree by 0.137 in level, mostly
  because of how the verdict sentence is treated, and agree on ranking
  (Spearman 0.68).
- *Which faithfulness number is right?* Neither is checked against humans.
  They measure slightly different things; I report both and say why they differ.
- *How do you keep judge costs and reruns under control?* Every prompt and reply
  is cached by the prompt's hash, every call attempt is logged, and the run
  stops at 400 calls in total. A rerun from the cache costs nothing.
- *What does MLflow add over JSON files?* Browsing and comparing runs, with the
  parameters, metrics and the file itself in one place. The JSON stays the
  source of truth, and the backfill can rebuild the MLflow store from it.
