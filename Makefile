# Reproduce the committed retrieval results (see README "Evaluation").
.PHONY: eval eval-ci answers test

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

test:
	pytest tests/ -q
