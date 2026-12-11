"""Retrieval benchmark on BEIR SciFact: BM25, dense and hybrid, plus the ablation.

    python -m eval.run_benchmark                # main table + RRF ablation
    python -m eval.run_benchmark --rewrite      # also the query-rewrite ablation (needs Ollama)
    python -m eval.run_benchmark --mlflow       # also log the result as an MLflow run (eval/tracking.py)

Writes eval/results/scifact_retrieval.json and .md, and the dense top-20
rankings that the CI regression check uses in place of the embedding model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

from eval.bench import Bench, load_beir
from eval.download_scifact import DATASET_VERSION, SHA256, URL, ensure_scifact
from eval.metrics import paired_bootstrap_diff, per_query_scores, summarize
from eval.provenance import provenance

RESULTS = Path(__file__).parent / "results"
DENSE_CACHE = RESULTS / "scifact_dense_top20.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REWRITE_MODEL = "llama3.2:3b"
SEED = 0
N_RESAMPLES = 1000
TOP_K = 10
RRF_GRID = [10, 60, 100]
METRIC_ORDER = ["recall@5", "recall@10", "mrr@10", "ndcg@10"]


def rewrites_path(model: str) -> Path:
    return RESULTS / f"scifact_rewrites_{model.replace(':', '-').replace('/', '-')}.json"


def load_or_make_rewrites(queries: Dict[str, str], model: str) -> Dict[str, str]:
    """Rewrite each query once with the app's own rewrite prompt and keep the result.

    LLM output is not bit-for-bit reproducible across Ollama versions and GPUs,
    so the rewrites are committed and reused; delete the file to regenerate.
    """
    path = rewrites_path(model)
    done: Dict[str, str] = json.loads(path.read_text(encoding="utf-8"))["rewrites"] if path.exists() else {}
    missing = [q for q in queries if q not in done]
    if missing:
        from app.core.generator import Generator

        os.environ.setdefault("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        gen = Generator(model=model, provider="ollama", base_url=os.environ["OLLAMA_BASE_URL"])
        for i, qid in enumerate(missing, 1):
            done[qid] = gen.rewrite_query(queries[qid])
            if i % 25 == 0:
                print(f"  rewrote {i}/{len(missing)}")
        path.write_text(
            json.dumps({"model": model, "prompt": "app.core.generator.Generator.rewrite_query",
                        "rewrites": dict(sorted(done.items(), key=lambda kv: int(kv[0])))},
                       indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return {q: done[q] for q in queries}


def diff_block(a: Dict, b: Dict) -> Dict[str, Dict[str, float]]:
    return {m: paired_bootstrap_diff(a[m], b[m], n_resamples=N_RESAMPLES, seed=SEED) for m in METRIC_ORDER}


def fmt(s: Dict[str, float]) -> str:
    return f"{s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]"


def fmt_diff(s: Dict[str, float]) -> str:
    return f"{s['mean']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]"


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rewrite", action="store_true", help="also run the query-rewrite ablation")
    ap.add_argument("--mlflow", action="store_true", help="log the result as an MLflow run (or RAGEVAL_MLFLOW=1)")
    args = ap.parse_args(argv)

    RESULTS.mkdir(exist_ok=True)
    data = ensure_scifact()
    corpus, queries, qrels = load_beir(data, "test")
    print(f"SciFact test: {len(corpus)} docs, {len(queries)} queries")

    from app.core.embedder import Embedder

    t0 = time.time()
    embedder = Embedder(provider="sentence-transformers", model=EMBED_MODEL, use_cache=False)
    bench = Bench(corpus, embedder=embedder)
    index_s = time.time() - t0
    print(f"indexed in {index_s:.0f}s")

    runs = {
        "bm25": bench.rank(queries, "sparse", TOP_K),
        "dense": bench.rank(queries, "dense", TOP_K),
        "hybrid_rrf60": bench.rank(queries, "hybrid", TOP_K, rrf_k=60),
    }
    for k in RRF_GRID:
        if k != 60:
            runs[f"hybrid_rrf{k}"] = bench.rank(queries, "hybrid", TOP_K, rrf_k=k)

    # Dense rankings for CI: 2*TOP_K hits, what hybrid_retrieval asks the dense side for.
    dense_cache = {q: bench.dense_with_scores(t, 2 * TOP_K) for q, t in queries.items()}
    DENSE_CACHE.write_text(json.dumps({"model": EMBED_MODEL, "dataset": DATASET_VERSION, "top_k": 2 * TOP_K,
                                       "rankings": dense_cache}) + "\n", encoding="utf-8")
    # The CI path must rank exactly like the live path, or its baseline means nothing.
    cached_hybrid = bench.rank(queries, "hybrid", TOP_K, rrf_k=60, dense_cache=dense_cache)
    mismatched = [q for q in queries if cached_hybrid[q] != runs["hybrid_rrf60"][q]]
    if mismatched:
        print(f"WARNING: cached-dense hybrid differs from live hybrid on {len(mismatched)} queries")

    if args.rewrite:
        rewritten = load_or_make_rewrites(queries, REWRITE_MODEL)
        runs["bm25_rewrite"] = bench.rank(rewritten, "sparse", TOP_K)
        runs["dense_rewrite"] = bench.rank(rewritten, "dense", TOP_K)
        runs["hybrid_rrf60_rewrite"] = bench.rank(rewritten, "hybrid", TOP_K, rrf_k=60)

    per_q = {name: per_query_scores(run, qrels) for name, run in runs.items()}
    summary = {name: summarize(run, qrels, n_resamples=N_RESAMPLES, seed=SEED) for name, run in runs.items()}

    comparisons = {
        "hybrid_rrf60 - bm25": diff_block(per_q["hybrid_rrf60"], per_q["bm25"]),
        "hybrid_rrf60 - dense": diff_block(per_q["hybrid_rrf60"], per_q["dense"]),
        "dense - bm25": diff_block(per_q["dense"], per_q["bm25"]),
    }
    for k in RRF_GRID:
        if k != 60:
            comparisons[f"hybrid_rrf{k} - hybrid_rrf60"] = diff_block(per_q[f"hybrid_rrf{k}"], per_q["hybrid_rrf60"])
    if args.rewrite:
        for base in ["bm25", "dense", "hybrid_rrf60"]:
            comparisons[f"{base}_rewrite - {base}"] = diff_block(per_q[f"{base}_rewrite"], per_q[base])

    result = {
        "provenance": provenance(
            "python -m eval.run_benchmark" + (" --rewrite" if args.rewrite else ""),
            dataset={"name": "BEIR SciFact", "split": "test", "url": URL, "sha256": SHA256,
                     "n_docs": len(corpus), "n_queries": len(queries),
                     "n_qrels": sum(len(v) for v in qrels.values())},
            embed_model=EMBED_MODEL,
            rewrite_model=REWRITE_MODEL if args.rewrite else None,
            bootstrap={"resamples": N_RESAMPLES, "seed": SEED, "interval": "95% percentile, resampling queries"},
            top_k=TOP_K,
            hybrid_candidates_per_list=2 * TOP_K,
            index_seconds=round(index_s, 1),
            cached_dense_matches_live=not mismatched,
        ),
        "methods": summary,
        "comparisons": comparisons,
    }
    (RESULTS / "scifact_retrieval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "scifact_retrieval.md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    from eval.tracking import log_result_file

    log_result_file("retrieval", RESULTS / "scifact_retrieval.json", flag=args.mlflow)
    return 0


def to_markdown(result: Dict) -> str:
    p = result["provenance"]
    lines = [
        "# SciFact retrieval results",
        "",
        f"BEIR SciFact test split: {p['dataset']['n_docs']} documents, {p['dataset']['n_queries']} queries, "
        f"{p['dataset']['n_qrels']} relevance labels. Mean over queries, with a 95% bootstrap interval "
        f"({p['bootstrap']['resamples']} resamples of the queries, seed {p['bootstrap']['seed']}).",
        "",
        f"- command: `{p['command']}`",
        f"- git commit: `{p['git_commit']}`" + (" (with uncommitted changes)" if p["git_dirty"] else ""),
        f"- dataset: {p['dataset']['url']} sha256 `{p['dataset']['sha256']}`",
        f"- dense model: {p['embed_model']}; BM25: rank_bm25 BM25Okapi (k1=1.5, b=0.75), app tokenizer",
        f"- query rewrite model: {p['rewrite_model'] or 'not run'}",
        f"- date (UTC): {p['date_utc']}",
        "",
        "| method | recall@5 | recall@10 | MRR@10 | nDCG@10 |",
        "|---|---|---|---|---|",
    ]
    for name, s in result["methods"].items():
        lines.append(f"| {name} | " + " | ".join(fmt(s[m]) for m in METRIC_ORDER) + " |")
    lines += ["", "## Paired differences (same queries, bootstrap interval of the difference)", "",
              "| comparison | recall@5 | recall@10 | MRR@10 | nDCG@10 |", "|---|---|---|---|---|"]
    for name, s in result["comparisons"].items():
        lines.append(f"| {name} | " + " | ".join(fmt_diff(s[m]) for m in METRIC_ORDER) + " |")
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
