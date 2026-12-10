# Exercises

Three tasks to do yourself on top of the SciFact benchmark. Each one ends with a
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

For each exercise, keep the result file the run writes and commit it with the
code change, so the number in your notes points at a file.
