"""The ragas run without a real judge: a fake LLM, a temp cache, fixed inputs.

Needs requirements-eval.txt (ragas). Skipped without it, unless
RAGEVAL_REQUIRE_EVAL_DEPS=1, which the CI eval job sets so a missing package
fails instead of skipping.
"""

import asyncio
import json
import os
import re

import numpy as np
import pytest

if os.getenv("RAGEVAL_REQUIRE_EVAL_DEPS") != "1":
    pytest.importorskip("ragas")

from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402

from eval import ragas_run as rr  # noqa: E402


class FakeEmbeddings(BaseRagasEmbedding):
    """Bag of letters: equal texts get cosine 1."""

    def embed_text(self, text, **kw):
        v = np.zeros(26)
        for ch in text.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        return v.tolist()

    async def aembed_text(self, text, **kw):
        return self.embed_text(text)


def _input(prompt):
    return json.loads(re.search(r"input: (\{.*\})\nOutput:", prompt, flags=re.S).group(1))


class FakeClaude:
    """Answers each ragas prompt with valid JSON. A statement mentioning
    'moon' is unsupported; everything else is supported."""

    def __init__(self, reply=None):
        self.prompts = []
        self.reply = reply

    async def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.reply is not None:
            return self.reply
        inp = _input(prompt)
        if prompt.startswith("Given a question and an answer"):
            sents = [s.strip() for s in inp["answer"].split(".") if s.strip()]
            return "```json\n" + json.dumps({"statements": sents}) + "\n```"
        if prompt.startswith("Your task is to judge the faithfulness"):
            return json.dumps({"statements": [
                {"statement": s, "reason": "r", "verdict": 0 if "moon" in s else 1} for s in inp["statements"]]})
        if prompt.startswith("Generate a question"):
            return json.dumps({"question": "Is the sky blue?", "noncommittal": 0})
        if prompt.startswith("Given a context and an answer"):
            return json.dumps({"classifications": [
                {"statement": inp["answer"], "reason": "r", "attributed": 1}]})
        raise AssertionError("unexpected prompt: " + prompt[:80])


ITEM = {
    "id": "7", "claim": "The sky is blue.", "gold": "SUPPORT", "verdict": "SUPPORTED", "gold_retrieved": True,
    "question": "Is the sky blue?", "retrieved": ["d1", "d2", "d3", "d4", "d5"], "gold_docs": ["d1"],
    "sources": ["The sky is blue on clear days.", "Grass is green."],
    "answer": "SUPPORTED. The sky is blue. The moon is cheese.",
    "judge_raw": json.dumps({"statements": [{"text": "The sky is blue", "supported": True}], "relevance": 5}),
}


async def _score(judge):
    from ragas.metrics import IDBasedContextPrecision
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=FakeEmbeddings(), strictness=3),
        "context_recall": ContextRecall(llm=judge),
        "context_precision": IDBasedContextPrecision(),
    }
    return await rr.score_claim(ITEM, "The sky is blue on clear days.", judge, metrics)


def test_scores_one_claim_with_fake_judge(tmp_path):
    fake = FakeClaude()
    judge = rr.CachedJudge(fake, rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    row = asyncio.run(_score(judge))
    # 3 statements (verdict word, sky, moon); the moon one is unsupported.
    assert row["faithfulness"] == pytest.approx(2 / 3)
    assert row["answer_relevancy"] == pytest.approx(1.0)
    assert row["context_recall"] == 1.0
    assert row["context_precision"] == pytest.approx(1 / 5)
    # faithfulness 2 + relevancy 3 (strictness) + recall 1
    assert judge.calls == 6 and len(fake.prompts) == 6


def test_rerun_from_cache_makes_no_calls(tmp_path):
    path = tmp_path / "c.jsonl"
    first = rr.CachedJudge(FakeClaude(), rr.JudgeCache(path), max_calls=50)
    row1 = asyncio.run(_score(first))
    fake = FakeClaude()
    second = rr.CachedJudge(fake, rr.JudgeCache(path), max_calls=50)  # reloaded from disk
    row2 = asyncio.run(_score(second))
    assert second.calls == 0 and fake.prompts == []
    assert {k: row1[k] for k in rr.METRICS} == {k: row2[k] for k in rr.METRICS}


def test_repeated_prompt_gets_its_own_cache_entry(tmp_path):
    """Answer relevancy sends one prompt 3 times; each must be a separate call."""
    judge = rr.CachedJudge(FakeClaude(), rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    asyncio.run(_score(judge))
    relevancy = [k for k, e in judge.cache.entries.items() if e["tag"][1] == "answer_relevancy"]
    assert len(relevancy) == 3
    base = relevancy[0]
    assert sorted(relevancy) == sorted([base, base + ".1", base + ".2"])


def test_cache_key_is_sha256_of_prompt():
    assert rr.prompt_key("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert rr.prompt_key("abc", 2) == rr.prompt_key("abc") + ".2"
    assert rr.prompt_key("abc ") != rr.prompt_key("abc")


def test_budget_stops_the_run(tmp_path):
    judge = rr.CachedJudge(FakeClaude(), rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=4)
    with pytest.raises(rr.JudgeStopped, match="budget"):
        asyncio.run(_score(judge))
    assert judge.calls == 4
    assert len(rr.JudgeCache(tmp_path / "c.jsonl").entries) == 4  # what was paid for is kept


def test_usage_limit_reply_stops_and_is_not_cached(tmp_path):
    fake = FakeClaude(reply="Claude AI usage limit reached|1765000000")
    judge = rr.CachedJudge(fake, rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    with pytest.raises(rr.JudgeStopped, match="usage limit"):
        asyncio.run(_score(judge))
    assert judge.calls == 1
    reloaded = rr.JudgeCache(tmp_path / "c.jsonl")
    assert reloaded.entries == {} and reloaded.attempts == 1  # counted, but no reply kept


def test_budget_counts_calls_across_runs_and_lost_calls(tmp_path):
    path = tmp_path / "c.jsonl"
    cache = rr.JudgeCache(path)
    cache.attempt("k-lost", ["1", "faithfulness"])  # a call that never returned (crash, kill)
    cache.put("k-old", "p", "r", ["1", "faithfulness"])  # a reply from before attempt lines existed
    assert rr.JudgeCache(path).attempts == 2
    judge = rr.CachedJudge(FakeClaude(), rr.JudgeCache(path), max_calls=5)
    with pytest.raises(rr.JudgeStopped, match="budget"):
        asyncio.run(_score(judge))
    assert judge.calls == 3 and rr.JudgeCache(path).attempts == 5


def test_concurrent_claims_keep_their_own_tags(tmp_path):
    from ragas.metrics.collections import Faithfulness

    judge = rr.CachedJudge(FakeClaude(), rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    metric = Faithfulness(llm=judge)

    async def one(cid, answer):
        judge.tag = [cid, "faithfulness"]
        await asyncio.sleep(0)
        return await metric.ascore(user_input="q", response=answer, retrieved_contexts=["ctx"])

    async def both():
        return await asyncio.gather(one("a", "The moon is cheese."), one("b", "The sky is blue."))

    ra, rb = asyncio.run(both())
    assert ra.value == 0.0 and rb.value == 1.0
    tags = {e["tag"][0]: e["response"] for e in judge.cache.entries.values() if "verdict" in e["response"]}
    assert "moon" in tags["a"] and "sky" in tags["b"]


def test_unparseable_reply_is_cached_and_leaves_metric_empty(tmp_path):
    fake = FakeClaude(reply="I cannot answer in JSON.")
    judge = rr.CachedJudge(fake, rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    row = asyncio.run(_score(judge))
    assert row["faithfulness"] is None and "faithfulness" in row["errors"]
    assert row["context_precision"] == pytest.approx(0.2)  # no judge involved


def test_split_sentences_matches_scifact_indexing():
    text = "OBJECTIVES To test. DESIGN A survey. RESULTS Of 32,441 samples 16 were positive (95% CI 2.8 to 8.0)."
    assert rr.split_sentences(text) == ["OBJECTIVES To test.", "DESIGN A survey.",
                                        "RESULTS Of 32,441 samples 16 were positive (95% CI 2.8 to 8.0)."]


def test_build_references(tmp_path):
    (tmp_path / "queries.jsonl").write_text(json.dumps(
        {"_id": "7", "text": "c", "metadata": {"d1": [{"sentences": [1], "label": "SUPPORT"}]}}) + "\n", encoding="utf-8")
    (tmp_path / "corpus.jsonl").write_text(json.dumps(
        {"_id": "d1", "title": "t", "text": "First one. Second one. Third one."}) + "\n", encoding="utf-8")
    refs = rr.build_references(tmp_path, [{"id": "7"}])
    assert refs["7"] == {"reference": "Second one.", "rationale_sentences": 1, "rationale_out_of_range": 0}


def test_spearman_matches_known_values():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert rr.spearman(a, a * 10) == pytest.approx(1.0)
    assert rr.spearman(a, -a) == pytest.approx(-1.0)
    # with ties: scipy.stats.spearmanr([1, 1, 0.5, 0.75], [1, 0.5, 0.5, 1]) = 0.2357022604
    assert rr.spearman(np.array([1, 1, 0.5, 0.75]), np.array([1, 0.5, 0.5, 1])) == pytest.approx(0.2357022604)
    assert np.isnan(rr.spearman(np.ones(4), a[:4]))


def test_compare_faithfulness_on_fixed_rows():
    rows = [{"id": str(i), "faithfulness": f, "own_faithfulness": o}
            for i, (f, o) in enumerate([(1.0, 1.0), (0.5, 1.0), (0.8, 0.6), (None, 1.0), (0.0, 0.75)])]
    c = rr.compare_faithfulness(rows, top=2)
    assert c["n"] == 4
    assert c["mean_difference"]["mean"] == pytest.approx((0 - 0.5 + 0.2 - 0.75) / 4)
    assert c["exactly_equal"] == 1 and c["ragas_lower"] == 2 and c["ragas_higher"] == 1
    assert [d["id"] for d in c["largest_disagreements"]] == ["4", "1"]


def test_own_faithfulness_reads_saved_reply():
    assert rr.own_faithfulness(ITEM) == 1.0
    assert rr.own_faithfulness({"judge_raw": "nonsense"}) is None


def test_result_and_markdown_from_fixed_rows(tmp_path):
    judge = rr.CachedJudge(FakeClaude(), rr.JudgeCache(tmp_path / "c.jsonl"), max_calls=50)
    row = asyncio.run(_score(judge))
    prov = {"command": "python -m eval.ragas_run", "git_commit": "abc", "git_dirty": False, "date_utc": "d",
            "ragas_version": "0.4.4", "judge": "fake", "embed_model": "fake",
            "judge_calls": {"total": 6, "this_run": 6, "replies_used": 6, "cap": 400}, "answers_file": "a.json",
            "generator": "g", "top_k": 5, "metric_variants": rr.METRIC_VARIANTS}
    result = rr.build_result([ITEM], {"7": {"reference": "ref"}}, [row], judge, prov)
    assert result["claims"][0]["own_faithfulness"] == 1.0
    assert result["comparison"]["mean_difference"]["mean"] == pytest.approx(2 / 3 - 1)
    assert result["context_precision_ceiling"] == pytest.approx(0.2)
    assert len(result["claims"][0]["generated_questions"]) == 3
    assert [v["verdict"] for v in result["claims"][0]["faithfulness_verdicts"]] == [1, 1, 0]
    md = rr.to_markdown(result)
    assert "| faithfulness | 0.667" in md
    assert "IDBasedContextPrecision" in md
    assert '"The moon is cheese"' in md  # the statement ragas found unsupported


def test_claude_judge_runs_without_local_settings(monkeypatch):
    """Bug found during the run: claude-agent-sdk 0.2 loads the user's and the
    project's settings and CLAUDE.md into the judge unless told not to, so the
    judge saw more than the public benchmark text."""
    import sys
    from types import SimpleNamespace

    seen = {}

    class FakeChat:
        def __init__(self, **kw):
            seen["init"] = kw

        async def ainvoke(self, prompt, **kw):
            seen["invoke"] = kw
            return SimpleNamespace(content="{}", response_metadata={})

    monkeypatch.setitem(sys.modules, "langchain_claude_code", SimpleNamespace(ChatClaudeCode=FakeChat))
    assert asyncio.run(rr.claude_call("sonnet")("prompt")) == "{}"
    assert seen["init"]["model"] == "sonnet"
    assert seen["invoke"].get("setting_sources") == []


@pytest.mark.parametrize("statement,expected", [
    ("The claim is SUPPORTED by the sources.", True),
    ("The claim is not contradicted by the sources.", True),
    ("The claim that X raises Y is supported by Source 1.", True),
    ("The answer is CONTRADICTED.", True),
    ("The answer to whether the claim is supported is NOT ENOUGH INFORMATION.", True),
    ("Source 1 contradicts the claim that DdrB is an alternative SSB.", True),
    ("Source 1 states that DdrB forms a novel fold.", False),
    ("Treatment was supported by a grant.", False),
    ("The claimant data are unsupported.", False),
])
def test_is_verdict_statement(statement, expected):
    assert rr.is_verdict_statement(statement) is expected


def test_without_verdict_drops_only_verdict_statements():
    verdicts = [{"statement": "The claim is supported by the sources.", "verdict": 0},
                {"statement": "Source 1 reports X.", "verdict": 1},
                {"statement": "Source 2 reports Y.", "verdict": 0}]
    assert rr.without_verdict(verdicts) == 0.5
    assert rr.without_verdict(verdicts[:1]) is None
