# Exercises

Tasks to do yourself on top of the SciFact benchmark. Each one ends with a
number you can defend: run it, read the paired interval, and write down what
changed and why. Read [LEARNING.md](LEARNING.md) first.

## 1. Add a cross-encoder reranker and measure it

Rerank the top 20 hybrid results with a cross-encoder, for example
`cross-encoder/ms-marco-MiniLM-L-6-v2` from sentence-transformers, and keep the
top 10.

1. Add a `rerank` step in `eval/bench.py` (or a new `Bench.rank_reranked`) that
   takes the 20 hybrid hits, scores each `(query, document)` pair with the
   cross-encoder and sorts by that score.
2. Add `hybrid_rrf60_rerank` to the runs in `eval/run_benchmark.py` and a
   comparison `hybrid_rrf60_rerank - hybrid_rrf60`.
3. Run `python -m eval.run_benchmark` and look at the paired difference for
   nDCG@10.

Questions to answer:
- Did the interval of the difference exclude zero? If not, what can you claim?
- The reranker is trained on MS MARCO web questions; SciFact queries are
  scientific claims. Did that mismatch show up?
- How long did reranking 300 x 20 pairs take on CPU? Would you put it in the
  API path?
- Recall@10 can only go up if the gold document was already in the 20
  candidates. Check how often it was.

## 2. Measure what chunking costs

The benchmark indexes each abstract whole. The API splits uploads into
512-character chunks with 64 overlap (`app/core/loaders.py`). Find out what that
does to retrieval.

1. In `Bench.__init__`, split each document with the same splitter the loaders
   use and remember which document each chunk came from.
2. Rank chunks, then map them back to documents, keeping each document's best
   chunk rank (max-pooling) and dropping duplicates.
3. Compare nDCG@10 against the whole-document run.

Questions to answer:
- Which method lost most from chunking: BM25 or dense? Why might that be?
  (Hint: all-MiniLM-L6-v2 truncates input at 256 word pieces; BM25 does not.)
- How many chunks does the index hold, and what did that do to indexing time?

## 3. Make the query rewrite worth having

Query rewrite with llama3.2:3b made every metric worse (see the ablation in
`eval/results/scifact_retrieval.md`). Look at a few rewrites in
`eval/results/scifact_rewrites_llama3.2-3b.json` first: they start with a
preamble and run to about 100 words.

1. Change `Generator.rewrite_query` so it returns only the rewritten query: a
   stricter prompt, and a parser that keeps the first quoted line or first line.
2. Delete the rewrites file and rerun `python -m eval.run_benchmark --rewrite`
   (Ollama must be running with `llama3.2:3b`).
3. Compare `hybrid_rrf60_rewrite - hybrid_rrf60` before and after.

Questions to answer:
- Is the rewrite now neutral, better or still worse? With what interval?
- Find a rewrite that changed the meaning of the claim (for example a negation
  that disappeared). How would you catch that automatically?
- Would you turn the rewrite back on by default? What evidence would you need?

## 4. Break the judge cache key and see what catches it

The ragas run caches every judge reply under the sha256 of its prompt
(`prompt_key` in `eval/ragas_run.py`). Answer relevancy sends the same prompt
three times, so repeats 1 and 2 get `.1` and `.2` added to the key.

1. Change `prompt_key` so it ignores `repeat` and always returns the bare hash.
2. Run `pytest tests/test_eval_ragas.py -q` (in the eval venv).
3. Put it back. Then change it to hash `prompt.strip().lower()` instead.

Questions to answer:
- Which test failed for change 1, and what would have gone wrong in a real run?
  (Hint: how many different questions would answer relevancy have averaged?)
- Did any test fail for change 3? Should one? When could two prompts that differ
  only in case or spacing need different judge replies?
- `python -m eval.ragas_run` now reads `eval/results/scifact_ragas_cache.jsonl`.
  What would a run with the changed key cost, in judge calls?

## 5. Add a ragas metric within a call budget

The run reports context precision from the qrels (no judge calls). ragas also
has an LLM variant, `ContextPrecisionWithReference` in
`ragas.metrics.collections`, which asks the judge whether each retrieved abstract
was useful for the reference, one call per abstract.

1. Work out the cost first: 50 claims x 5 abstracts. Is that inside the 400-call
   cap, given what the cache file already counts? If not, run it on the first
   10 claims only and say so in the report.
2. Add it to `run()` and `METRICS`, with its variant in `METRIC_VARIANTS`.
3. Rerun. Only the new prompts cost calls; the rest come from the cache.

Questions to answer:
- How close is the LLM variant to the ID-based one on the same claims? Where
  they differ, read the abstract: is the judge or the qrels label right?
- The ID-based score is capped at about 0.2 here. Is the LLM variant capped too?
  Why or why not?

## 6. Compare two runs in the MLflow UI

1. In the eval venv, run `python -m eval.mlflow_backfill`, then
   `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` and open
   http://127.0.0.1:5000.
2. Open the `scifact-retrieval` run, select its child runs `bm25`, `dense` and
   `hybrid_rrf60`, and click Compare. Plot `ndcg_at_10` with its `ci_low` and
   `ci_high`.
3. In the API venv, change `RRF_GRID` in `eval/run_benchmark.py` to include 30,
   and run `python -m eval.run_benchmark` again. That env has no mlflow, so log
   the new file from the eval venv: `RAGEVAL_MLFLOW=1` with
   `python -c "from eval.tracking import log_result_file; log_result_file('retrieval', 'eval/results/scifact_retrieval.json')"`.

Questions to answer:
- Where in the UI do you find the git commit and the dataset checksum of a run?
- Two runs show nDCG@10 of 0.690 and 0.693. The UI does not show whether that
  difference is real. Which number in the result file does?
- Why does the backfill skip a file it has already logged, and what decides
  that it is the same file?

## 7. A second judge for faithfulness

Both faithfulness numbers come from Claude Sonnet. Score the same 50 answers
with a different judge model (for example Haiku through the same `claude`
provider) using the ragas faithfulness metric, with a separate cache file.

Questions to answer:
- What is the rank correlation between the two judges? Is it higher or lower
  than the one between the ragas prompt and the own prompt on the same model?
- Which matters more for these numbers: the prompt or the model?

For each exercise, keep the result file the run writes and commit it with the
code change, so the number in your notes points at a file.
