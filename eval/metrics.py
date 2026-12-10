"""Ranking metrics and bootstrap confidence intervals.

All metrics are per query; the reported number is the mean over queries.
Definitions follow the usual TREC / BEIR conventions:

- recall@k: relevant docs found in the top k / all relevant docs for the query
- MRR@k:    1 / rank of the first relevant doc in the top k, 0 if none
- nDCG@k:   DCG of the top k (gain = relevance grade, discount = log2(rank + 1))
            divided by the DCG of the ideal ordering
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Sequence, Tuple

import numpy as np

Qrels = Mapping[str, Mapping[str, int]]  # query id -> {doc id: relevance grade}
Run = Mapping[str, Sequence[str]]  # query id -> ranked doc ids, best first


def recall_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    relevant = {d for d, g in rel.items() if g > 0}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def mrr_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    for i, doc in enumerate(ranked[:k]):
        if rel.get(doc, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked: Sequence[str], rel: Mapping[str, int], k: int) -> float:
    dcg = sum(rel.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sorted((g for g in rel.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


METRICS: Dict[str, Tuple[Callable[[Sequence[str], Mapping[str, int], int], float], int]] = {
    "recall@5": (recall_at_k, 5),
    "recall@10": (recall_at_k, 10),
    "mrr@10": (mrr_at_k, 10),
    "ndcg@10": (ndcg_at_k, 10),
}


def per_query_scores(run: Run, qrels: Qrels) -> Dict[str, np.ndarray]:
    """One array per metric, aligned to sorted(qrels). A query missing from the run scores 0."""
    qids = sorted(qrels)
    return {
        name: np.array([fn(list(run.get(q, [])), qrels[q], k) for q in qids])
        for name, (fn, k) in METRICS.items()
    }


def bootstrap_ci(
    values: np.ndarray, n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean, resampling queries with replacement."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(
    a: np.ndarray, b: np.ndarray, n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05
) -> Dict[str, float]:
    """Mean of (a - b) over the same queries, with a percentile bootstrap CI.

    Resampling the same query indices for both systems keeps the pairing, which
    is much tighter than comparing two independent intervals.
    """
    diff = a - b
    lo, hi = bootstrap_ci(diff, n_resamples=n_resamples, seed=seed, alpha=alpha)
    return {"mean": float(diff.mean()), "ci_low": lo, "ci_high": hi}


def summarize(run: Run, qrels: Qrels, n_resamples: int = 1000, seed: int = 0) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for name, vals in per_query_scores(run, qrels).items():
        lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=seed)
        out[name] = {"mean": float(vals.mean()), "ci_low": lo, "ci_high": hi}
    return out


def mean_only(run: Run, qrels: Qrels) -> Dict[str, float]:
    return {name: float(v.mean()) for name, v in per_query_scores(run, qrels).items()}

