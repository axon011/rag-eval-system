# Reproduce the committed retrieval results (see README "Evaluation").
.PHONY: eval eval-ci answers ragas mlflow-backfill test

eval:
	python -m eval.download_scifact
	python -m eval.run_benchmark --rewrite
	python -m eval.regression

# What CI runs: BM25 + hybrid with cached dense rankings, no model download.
eval-ci:
	python -m eval.regression

# Needs Ollama (llama3.2:3b) for generate and the Claude CLI for judge.
answers:
	python -m eval.answer_quality generate
	python -m eval.answer_quality judge

# These two need requirements-eval.txt in their own venv. ragas needs the Claude
# CLI only for prompts not in eval/results/scifact_ragas_cache.jsonl.
ragas:
	python -m eval.ragas_run

mlflow-backfill:
	python -m eval.mlflow_backfill

test:
	pytest tests/ -q
