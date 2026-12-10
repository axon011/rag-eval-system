"""Parsing and scoring for the answer-quality run (no model calls)."""

from eval.answer_quality import parse_judge, parse_verdict, score


def test_parse_verdict_takes_the_first_verdict():
    assert parse_verdict("SUPPORTED. The study [Source 1] shows...") == "SUPPORTED"
    assert parse_verdict("Not enough information: the sources do not say") == "NOT ENOUGH INFORMATION"
    assert parse_verdict("CONTRADICTED, it is not SUPPORTED") == "CONTRADICTED"
    assert parse_verdict("The sources discuss mice.") is None


def test_parse_judge_reads_json_inside_prose_and_rejects_bad_output():
    raw = 'Here you go:\n{"statements": [{"text": "a", "supported": true}, {"text": "b", "supported": false}], "relevance": 4}'
    assert parse_judge(raw) == {"n_statements": 2, "n_supported": 1, "relevance": 4}
    assert parse_judge("no json") is None
    assert parse_judge('{"statements": [], "relevance": 9}') is None


def _item(gold, verdict, retrieved=True, raw=None):
    return {"gold": gold, "verdict": verdict, "gold_retrieved": retrieved, "judge_raw": raw}


def test_score_counts_verdicts_and_judged_metrics():
    j = '{"statements": [{"text": "a", "supported": true}, {"text": "b", "supported": false}], "relevance": 5}'
    items = [
        _item("SUPPORT", "SUPPORTED", raw=j),
        _item("CONTRADICT", "SUPPORTED", raw="garbage"),
        _item("CONTRADICT", "CONTRADICTED", retrieved=False),
        _item("SUPPORT", None),
    ]
    s = score(items)
    assert s["verdict_accuracy"]["mean"] == 0.5
    assert s["verdict_accuracy_gold_doc_retrieved"]["mean"] == 1 / 3
    assert s["judge"]["answers_judged"] == 2 and s["judge"]["unparseable"] == 1
    assert s["judge"]["faithfulness"]["mean"] == 0.5
    assert s["judge"]["relevance_1to5"]["mean"] == 5
