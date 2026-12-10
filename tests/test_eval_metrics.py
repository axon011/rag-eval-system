"""Hand-computed checks for the ranking metrics and the bootstrap."""

import math

import numpy as np
import pytest

from eval.metrics import (
    bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_diff,
    recall_at_k,
    summarize,
)

REL = {"d1": 1, "d4": 1}
RANKED = ["d9", "d1", "d7", "d8", "d6", "d4"]  # relevant at ranks 2 and 6


def test_recall_counts_only_the_top_k():
    assert recall_at_k(RANKED, REL, 5) == 0.5
    assert recall_at_k(RANKED, REL, 10) == 1.0


def test_mrr_uses_first_relevant_rank():
    assert mrr_at_k(RANKED, REL, 10) == 0.5
    assert mrr_at_k(RANKED, REL, 1) == 0.0


def test_ndcg_matches_hand_computation():
    dcg = 1 / math.log2(3) + 1 / math.log2(7)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, REL, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["d1", "d4"], REL, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x"], REL, 10) == 0.0


def test_ndcg_uses_graded_relevance():
    rel = {"a": 2, "b": 1}
    assert ndcg_at_k(["b", "a"], rel, 10) < ndcg_at_k(["a", "b"], rel, 10) == pytest.approx(1.0)


def test_missing_query_scores_zero():
    out = summarize({"q1": ["d1"]}, {"q1": {"d1": 1}, "q2": {"d2": 1}}, n_resamples=50)
    assert out["ndcg@10"]["mean"] == 0.5


def test_bootstrap_ci_brackets_mean_and_is_seeded():
    vals = np.random.default_rng(1).random(300)
    lo, hi = bootstrap_ci(vals, seed=0)
    assert lo < vals.mean() < hi
    assert (lo, hi) == bootstrap_ci(vals, seed=0)
    assert bootstrap_ci(np.ones(50)) == (1.0, 1.0)


def test_paired_diff_of_identical_systems_is_zero():
    vals = np.random.default_rng(2).random(100)
    d = paired_bootstrap_diff(vals, vals)
    assert d == {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    better = paired_bootstrap_diff(vals + 0.1, vals)
    assert better["ci_low"] == pytest.approx(0.1) and better["ci_high"] == pytest.approx(0.1)
