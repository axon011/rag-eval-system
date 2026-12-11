"""The committed ragas result is consistent with its own rows, its cache and the
answers it scored. Needs only numpy: no ragas, no judge."""

import json
from pathlib import Path

import numpy as np
import pytest

from eval.answer_quality import parse_judge
from eval.metrics import bootstrap_ci

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"
RAGAS = json.loads((RESULTS / "scifact_ragas.json").read_text(encoding="utf-8"))
ANSWERS = json.loads((RESULTS / "scifact_answers.json").read_text(encoding="utf-8"))
METRICS = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]


def test_scores_the_same_50_answers():
    assert [c["id"] for c in RAGAS["claims"]] == [it["id"] for it in ANSWERS["items"]]
    assert len(RAGAS["claims"]) == 50


def test_answers_file_numbers_unchanged():
    s = ANSWERS["scores"]
    assert s["verdict_accuracy"]["mean"] == pytest.approx(0.76)
    assert s["judge"]["faithfulness"]["mean"] == pytest.approx(0.8496666666666667)


@pytest.mark.parametrize("metric", METRICS)
def test_summary_matches_rows(metric):
    vals = np.array([c[metric] for c in RAGAS["claims"] if c[metric] is not None], dtype=float)
    s = RAGAS["summary"][metric]
    assert s["n"] == len(vals)
    assert s["mean"] == pytest.approx(vals.mean())
    lo, hi = bootstrap_ci(vals, n_resamples=1000, seed=0)
    assert (s["ci_low"], s["ci_high"]) == pytest.approx((lo, hi))


def test_own_faithfulness_is_read_from_the_answers_file():
    for c, it in zip(RAGAS["claims"], ANSWERS["items"]):
        j = parse_judge(it["judge_raw"])
        assert c["own_faithfulness"] == pytest.approx(j["n_supported"] / j["n_statements"])


def test_comparison_matches_rows():
    pairs = [(c["faithfulness"], c["own_faithfulness"]) for c in RAGAS["claims"]
             if c["faithfulness"] is not None and c["own_faithfulness"] is not None]
    diff = np.array([a - b for a, b in pairs])
    comp = RAGAS["comparison"]
    assert comp["n"] == len(pairs)
    assert comp["mean_difference"]["mean"] == pytest.approx(diff.mean())


def test_call_budget_and_cache():
    calls = RAGAS["provenance"]["judge_calls"]
    assert calls["total"] <= calls["cap"] == 400
    lines = [json.loads(x) for x in (RESULTS / "scifact_ragas_cache.jsonl").read_text(encoding="utf-8").splitlines()]
    replies = {e["key"] for e in lines if "response" in e}
    assert calls["replies_used"] <= len(replies)


def test_context_precision_uses_qrels_ids():
    for c in RAGAS["claims"]:
        hits = len(set(c["retrieved"]) & set(c["gold_docs"]))
        assert c["context_precision"] == pytest.approx(hits / len(set(c["retrieved"])))
