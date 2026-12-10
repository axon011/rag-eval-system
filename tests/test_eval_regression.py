"""The regression gate fails on a drop larger than the margin and passes otherwise."""

from eval.regression import compare

BASE = {"bm25": {"ndcg@10": 0.60, "recall@10": 0.70}, "hybrid_rrf60": {"ndcg@10": 0.65}}


def test_unchanged_passes():
    assert compare(BASE, BASE, 0.01) == []


def test_drop_within_margin_passes_and_gain_passes():
    cur = {"bm25": {"ndcg@10": 0.595, "recall@10": 0.80}, "hybrid_rrf60": {"ndcg@10": 0.66}}
    assert compare(BASE, cur, 0.01) == []


def test_drop_past_margin_fails():
    cur = {"bm25": {"ndcg@10": 0.60, "recall@10": 0.70}, "hybrid_rrf60": {"ndcg@10": 0.62}}
    failures = compare(BASE, cur, 0.01)
    assert len(failures) == 1 and failures[0].startswith("hybrid_rrf60 ndcg@10")


def test_missing_metric_fails():
    assert compare(BASE, {"bm25": BASE["bm25"]}, 0.01) == ["hybrid_rrf60 ndcg@10: missing from current run"]
