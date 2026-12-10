"""Retrieval regression check for CI: fails when a metric drops past the margin.

    python -m eval.regression                   # compare against eval/baseline_scifact.json
    python -m eval.regression --write-baseline  # record the current numbers as the baseline

Runs BM25 and hybrid (RRF, k=60) over all 300 SciFact test queries through the
real Retriever. The dense side of hybrid comes from eval/results/scifact_dense_top20.json,
rankings that eval/run_benchmark.py recorded with the embedding model, so CI
needs no model download. A change to the dense model or to Qdrant search is
therefore not caught here; rerun eval/run_benchmark.py for that.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

from eval.bench import Bench, load_beir
from eval.download_scifact import DATASET_VERSION, ensure_scifact
from eval.metrics import mean_only
from eval.provenance import provenance

HERE = Path(__file__).parent
BASELINE = HERE / "baseline_scifact.json"
DENSE_CACHE = HERE / "results" / "scifact_dense_top20.json"
# Both runs are deterministic, so on unchanged code the numbers match exactly.
# The margin only leaves room for floating-point and library-version noise.
MARGIN = 0.01  # absolute drop allowed on any metric: a 0.650 baseline fails below 0.640


def current_metrics() -> Dict[str, Dict[str, float]]:
    corpus, queries, qrels = load_beir(ensure_scifact(), "test")
    cache = json.loads(DENSE_CACHE.read_text(encoding="utf-8"))
    if cache["dataset"] != DATASET_VERSION:
        raise RuntimeError(f"dense cache is for {cache['dataset']}, data is {DATASET_VERSION}")
    # shortcut: hybrid uses cached dense rankings, so a change to the embedding model or Qdrant search is not checked in CI. upgrade: when CI can cache the MiniLM weights (~90 MB) and spare ~5 min, embed queries live here.
    bench = Bench(corpus)  # BM25 only; no embedding model
    return {
        "bm25": mean_only(bench.rank(queries, "sparse", 10), qrels),
        "hybrid_rrf60": mean_only(
            bench.rank(queries, "hybrid", 10, rrf_k=60, dense_cache=cache["rankings"]), qrels
        ),
    }


def compare(baseline: Dict[str, Dict[str, float]], current: Dict[str, Dict[str, float]], margin: float) -> List[str]:
    failures = []
    for method, metrics in baseline.items():
        for name, base in metrics.items():
            now = current.get(method, {}).get(name)
            if now is None:
                failures.append(f"{method} {name}: missing from current run")
            elif base - now > margin:
                failures.append(f"{method} {name}: {base:.4f} -> {now:.4f} (drop {base - now:.4f} > {margin})")
    return failures


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    current = current_metrics()
    print(f"ran in {time.time() - t0:.1f}s")
    for method, m in current.items():
        print(f"  {method}: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))

    if args.write_baseline:
        BASELINE.write_text(json.dumps({
            "provenance": provenance("python -m eval.regression --write-baseline",
                                     dataset=DATASET_VERSION, dense_cache=DENSE_CACHE.name),
            "margin": MARGIN,
            "metrics": current,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE}")
        return 0

    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    failures = compare(baseline["metrics"], current, baseline.get("margin", MARGIN))
    if failures:
        print("REGRESSION:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"no metric dropped more than {baseline.get('margin', MARGIN)} against {BASELINE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
