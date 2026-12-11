"""RAGAs scores for the 50 committed SciFact answers, judged by Claude Sonnet.

    python -m eval.ragas_run            # score, write scifact_ragas.json and .md
    python -m eval.ragas_run --mlflow   # same, then log the result as an MLflow run

This is a second, standard measurement of the answers in
eval/results/scifact_answers.json. It does not regenerate them and does not
change that file. Four metrics from ragas (version pinned in requirements-eval.txt):

- faithfulness (LLM): ragas splits the answer into statements, then asks the
  judge which statements the retrieved abstracts support. Two judge calls.
- answer relevancy (LLM + embeddings): the judge writes the question it thinks
  the answer is answering, `STRICTNESS` times; the score is the mean cosine
  similarity of those questions to the real question (all-MiniLM-L6-v2),
  set to 0 if the judge marks every answer noncommittal. STRICTNESS (2)
  judge calls.
- context recall (LLM): the reference is SciFact's gold rationale sentences.
  The judge marks which of them can be attributed to the retrieved abstracts.
  One judge call.
- context precision (ID-based, no LLM): share of the 5 retrieved abstract ids
  that are in SciFact's qrels for the claim.

Judge: Claude Sonnet through the Claude CLI, built the same way as the app's
`claude` provider (app.core.generator._build_claude_code_llm), wrapped in
`CachedJudge` so ragas can use it. Every prompt and reply is cached in
eval/results/scifact_ragas_cache.jsonl, keyed by the prompt's sha256, so a
rerun costs no calls. At most MAX_JUDGE_CALLS calls are made in total, counted
in the cache file across runs. If the
CLI is signed out or hits a usage limit, the run stops and keeps the cache.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

import numpy as np

from eval.answer_quality import GOLD_TO_VERDICT, parse_judge
from eval.metrics import bootstrap_ci, paired_bootstrap_diff

# ragas sends usage analytics unless told not to.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

RESULTS = Path(__file__).parent / "results"
ANSWERS = RESULTS / "scifact_answers.json"
OUT = RESULTS / "scifact_ragas.json"
CACHE = RESULTS / "scifact_ragas_cache.jsonl"
JUDGE = "sonnet"
MAX_JUDGE_CALLS = 400
# ragas' default is 3. A first run spent 104 calls with the judge reading local
# settings (replies discarded, see JUDGE_OPTIONS), which left 296 of the 400
# calls; 3 questions per answer would need 300, 2 need 250.
STRICTNESS = 2
CONCURRENCY = 4  # claims scored at once; each Claude CLI call takes 20-60 s
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 0
N_RESAMPLES = 1000
METRICS = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]
METRIC_VARIANTS = {
    "faithfulness": "ragas.metrics.collections.Faithfulness (LLM: statement split + NLI, 2 calls)",
    "answer_relevancy": f"ragas.metrics.collections.AnswerRelevancy (LLM + embeddings, strictness={STRICTNESS})",
    "context_recall": "ragas.metrics.collections.ContextRecall (LLM, reference = SciFact gold rationale sentences)",
    "context_precision": "ragas.metrics.IDBasedContextPrecision (no LLM, reference ids = SciFact qrels)",
}
# Passed on every judge call. claude-agent-sdk 0.2 loads the user's and the
# project's settings files and CLAUDE.md into the session unless told not to;
# with [] the judge sees only the prompt (and an empty system prompt).
JUDGE_OPTIONS = {"setting_sources": []}
# The CLI answers with one of these instead of raising when it cannot serve the call.
STOP_MARKERS = ("usage limit", "not logged in", "please run /login", "invalid api key",
                "credit balance is too low", "rate limit", "authentication_error")

# Written by hand after reading both judges' statement lists for the claims where
# they disagree most (see the "Largest disagreements" section of the report).
NOTES: Dict[str, str] = {
    "48": "the answer says NOT ENOUGH INFORMATION. ragas made 7 statements, 3 of them the verdict "
          "(\"not supported\", \"not contradicted\", \"NOT ENOUGH INFORMATION\"), and rejected all 3. It also "
          "rejected \"the sources provide no information about prevalence\", rightly: the abstract reports 493 "
          "per million. The own judge counted the verdict sentence as supported.",
    "3": "2 of ragas' 4 statements are the two halves of the verdict (\"not supported\", \"not contradicted\"), "
         "rejected as statements about a claim the abstracts never mention. The own judge was told to ignore "
         "the verdict. Both judges accept the 2 factual statements.",
    "1029": "ragas rejected the verdict sentence and also the paraphrase of Source 2. That abstract describes a "
            "twofold IL-2 reduction in a mouse model (Idd3), not \"autoimmune diseases like Type 1 Diabetes\". "
            "The own judge accepted the paraphrase. Here ragas is stricter, and I think right.",
    "1163": "ragas turned the verdict into 3 statements (the verdict word, a restatement of the claim, \"Source 1 "
            "contradicts the claim\") and rejected all 3. Both judges accept the 3 factual statements about DdrB.",
}

# A statement that only states the answer's verdict on the claim ("The claim is
# supported by the sources", "The answer is CONTRADICTED"). The own judge's
# prompt told it to ignore the verdict; ragas splits it into statements.
# shortcut: verdict statements are found with a regex tuned on these 50 answers. upgrade: if it is reused on answers in another format, label 50 statements by hand and check the regex against them, or ask the judge to tag them.
VERDICT_STATEMENT = re.compile(
    r"^(the )?(claim|answer)\b.*\b(is|are)\s+(not\s+)?(supported|contradicted)\b"
    r"|not enough information|^the answer is\b|\b(contradicts|supports) the claim\b",
    flags=re.I,
)


def is_verdict_statement(statement: str) -> bool:
    return bool(VERDICT_STATEMENT.search(statement.strip()))


def without_verdict(verdicts: List[Dict]) -> Optional[float]:
    """ragas faithfulness over the statements that are not the verdict."""
    rest = [v for v in verdicts if not is_verdict_statement(v["statement"])]
    return sum(1 for v in rest if v["verdict"]) / len(rest) if rest else None


class JudgeStopped(RuntimeError):
    """The judge cannot be called: signed out, usage limit, CLI error, or budget spent."""


class JudgeReplyError(ValueError):
    """The judge replied, but not with JSON that fits the expected shape."""


# ---------------------------------------------------------------- cache


def prompt_key(prompt: str, repeat: int = 0) -> str:
    """sha256 of the prompt. ragas answer relevancy sends the same prompt
    STRICTNESS times to get different questions; the repeat index keeps those
    samples apart instead of returning the first reply three times."""
    h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return h if repeat == 0 else f"{h}.{repeat}"


class JudgeCache:
    """Append-only JSONL. Two kinds of line: {key, tag, attempt: true} written
    just before a judge call, and {key, tag, prompt, response} once it answers.
    A crash loses nothing already answered, and the attempt lines let the call
    budget count calls across runs, including ones that never returned."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: Dict[str, Dict] = {}
        attempted, answered_lines = set(), 0
        self.attempts = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                e = json.loads(line)
                if e.get("attempt"):
                    self.attempts += 1
                    attempted.add(e["key"])
                else:
                    self.entries[e["key"]] = e
                    answered_lines += 1
        # Replies cached before attempt lines existed count as one call each.
        self.attempts += len(set(self.entries) - attempted)

    def get(self, key: str) -> Optional[Dict]:
        return self.entries.get(key)

    def _append(self, e: Dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def attempt(self, key: str, tag: Any) -> None:
        self.attempts += 1
        self._append({"key": key, "tag": tag, "attempt": True})

    def put(self, key: str, prompt: str, response: str, tag: Any) -> None:
        e = {"key": key, "tag": tag, "prompt": prompt, "response": response}
        self.entries[key] = e
        self._append(e)


# ---------------------------------------------------------------- judge adapter


def parse_reply(raw: str, response_model):
    """The JSON object in the reply, validated against ragas' output model."""
    text = re.sub(r"```(?:json)?", "", raw)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        raise JudgeReplyError(f"no JSON object in reply: {raw[:120]!r}")
    try:
        return response_model.model_validate_json(m.group(0))
    except Exception as e:  # pydantic.ValidationError or bad JSON
        raise JudgeReplyError(f"{type(e).__name__}: {str(e)[:200]}") from e


def _make_base():
    from ragas.llms.base import InstructorBaseRagasLLM

    return InstructorBaseRagasLLM


# Which claim and metric the current judge call belongs to. A context variable,
# not an attribute, because several claims are scored concurrently.
_TAG: contextvars.ContextVar = contextvars.ContextVar("judge_tag", default=None)


class CachedJudge(_make_base()):  # type: ignore[misc]
    """A ragas LLM that answers from the cache, or calls `call(prompt)` and
    caches the reply. Counts real calls and refuses to go past `max_calls`
    calls in total, over every run that used the same cache file."""

    def __init__(self, call: Callable[[str], Awaitable[str]], cache: JudgeCache,
                 max_calls: int = MAX_JUDGE_CALLS):
        self.call = call
        self.cache = cache
        self.max_calls = max_calls
        self.calls = 0
        self.keys_used: List[str] = []
        self.trace: List[Dict] = []  # parsed replies, tagged by claim and metric
        self._repeats: Counter = Counter()

    @property
    def tag(self) -> Any:
        return _TAG.get()

    @tag.setter
    def tag(self, value: Any) -> None:
        _TAG.set(value)

    async def agenerate(self, prompt: str, response_model):
        h = prompt_key(prompt)
        key = prompt_key(prompt, self._repeats[h])
        self._repeats[h] += 1
        entry = self.cache.get(key)
        if entry is None:
            if self.cache.attempts >= self.max_calls:
                raise JudgeStopped(f"call budget of {self.max_calls} spent ({self.cache.attempts} calls so far)")
            self.calls += 1
            self.cache.attempt(key, self.tag)
            raw = await self.call(prompt)
            try:
                parsed = parse_reply(raw, response_model)
            except JudgeReplyError:
                if any(m in raw.lower() for m in STOP_MARKERS):
                    raise JudgeStopped(f"judge refused: {raw[:300]}")
                parsed = None
            self.cache.put(key, prompt, raw, self.tag)
        else:
            raw = entry["response"]
            parsed = None
        self.keys_used.append(key)
        if parsed is None:
            parsed = parse_reply(raw, response_model)  # raises JudgeReplyError
        self.trace.append({"tag": self.tag, "key": key, "parsed": parsed.model_dump()})
        return parsed

    def generate(self, prompt: str, response_model):
        return asyncio.run(self.agenerate(prompt, response_model))


def claude_call(model: str = JUDGE) -> Callable[[str], Awaitable[str]]:
    """The app's `claude` provider (Claude CLI, no API key), built lazily so that
    a fully cached run does not need the CLI at all."""
    llm = None

    async def call(prompt: str) -> str:
        nonlocal llm
        if llm is None:
            # Same construction as app.core.generator._build_claude_code_llm.
            from langchain_claude_code import ChatClaudeCode

            llm = ChatClaudeCode(model=model, permission_mode="default")
        try:
            msg = await llm.ainvoke(prompt, **JUDGE_OPTIONS)
        except Exception as e:  # auth, usage limit, CLI missing: stop, do not retry
            raise JudgeStopped(f"{type(e).__name__}: {str(e)[:300]}") from e
        if (msg.response_metadata or {}).get("is_error"):
            raise JudgeStopped(f"Claude CLI reported an error: {str(msg.content)[:300]}")
        return str(msg.content)

    return call


# ---------------------------------------------------------------- references


def split_sentences(text: str) -> List[str]:
    """Split a BEIR SciFact abstract back into sentences. BEIR joined the
    original sentence list with spaces; SciFact's rationale indices count them."""
    return [s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z0-9(\[])", text.strip()) if s]


# shortcut: sentences are recovered by a regex split, so a rationale index can point at the wrong sentence when an abstract has abbreviations like "vs. A". upgrade: if any reference looks wrong in a review, load SciFact's original corpus.jsonl (sentence lists) instead.
def build_references(data_dir: Path, claims: Sequence[Dict]) -> Dict[str, Dict]:
    """Gold rationale sentences per claim, from the SciFact evidence annotations."""
    wanted = {c["id"] for c in claims}
    evidence: Dict[str, Dict[str, List[int]]] = {}
    with (data_dir / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in wanted:
                evidence[q["_id"]] = {d: sorted({i for ev in evs for i in ev["sentences"]})
                                      for d, evs in q["metadata"].items()}
    docs_needed = {d for ev in evidence.values() for d in ev}
    sentences: Dict[str, List[str]] = {}
    with (data_dir / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["_id"] in docs_needed:
                sentences[d["_id"]] = split_sentences(d["text"])
    refs = {}
    for qid, ev in evidence.items():
        picked, missing = [], 0
        for d, idx in sorted(ev.items()):
            for i in idx:
                if i < len(sentences.get(d, [])):
                    picked.append(sentences[d][i])
                else:
                    missing += 1
        refs[qid] = {"reference": " ".join(picked), "rationale_sentences": len(picked),
                     "rationale_out_of_range": missing}
    return refs


# ---------------------------------------------------------------- scoring


async def score_claim(it: Dict, ref: str, judge: CachedJudge, metrics: Dict[str, Any]) -> Dict:
    """All four ragas metrics for one answer. JudgeStopped propagates; a reply
    that cannot be parsed leaves that metric empty for this claim."""
    from ragas.dataset_schema import SingleTurnSample

    calls = {
        "faithfulness": lambda: metrics["faithfulness"].ascore(
            user_input=it["question"], response=it["answer"], retrieved_contexts=it["sources"]),
        "answer_relevancy": lambda: metrics["answer_relevancy"].ascore(
            user_input=it["question"], response=it["answer"]),
        "context_recall": lambda: metrics["context_recall"].ascore(
            user_input=it["question"], retrieved_contexts=it["sources"], reference=ref),
    }
    row: Dict[str, Any] = {"errors": {}}
    for name, fn in calls.items():
        judge.tag = [it["id"], name]
        try:
            v = (await fn()).value
            row[name] = None if v is None or math.isnan(float(v)) else float(v)
        except JudgeReplyError as e:
            row[name] = None
            row["errors"][name] = str(e)[:200]
    sample = SingleTurnSample(retrieved_context_ids=it["retrieved"], reference_context_ids=it["gold_docs"])
    row["context_precision"] = float(await metrics["context_precision"].single_turn_ascore(sample))
    return row


def details(trace: List[Dict], claim_id: str) -> Dict:
    """What the judge said for one claim, compact: statements and verdicts."""
    out: Dict[str, Any] = {}
    for t in trace:
        if not t["tag"] or t["tag"][0] != claim_id:
            continue
        metric, p = t["tag"][1], t["parsed"]
        if metric == "faithfulness" and "statements" in p and p["statements"] and isinstance(p["statements"][0], dict):
            out["faithfulness_verdicts"] = [{"statement": s["statement"], "verdict": s["verdict"],
                                             "reason": s["reason"]} for s in p["statements"]]
        elif metric == "answer_relevancy":
            out.setdefault("generated_questions", []).append(
                {"question": p.get("question"), "noncommittal": p.get("noncommittal")})
        elif metric == "context_recall":
            out["context_recall_attributed"] = [c["attributed"] for c in p.get("classifications", [])]
    return out


def own_faithfulness(it: Dict) -> Optional[float]:
    """Yesterday's own-judge faithfulness for one answer, from its saved raw reply."""
    j = parse_judge(it.get("judge_raw") or "")
    if not j or j["n_statements"] == 0:
        return None
    return j["n_supported"] / j["n_statements"]


def own_unsupported(it: Dict) -> List[str]:
    m = re.search(r"\{.*\}", it.get("judge_raw") or "", flags=re.S)
    try:
        stmts = json.loads(m.group(0))["statements"] if m else []
    except (ValueError, KeyError):
        return []
    return [s.get("text", "") for s in stmts if s.get("supported") is not True]


# ---------------------------------------------------------------- statistics


def ci(vals: Sequence[Optional[float]]) -> Dict:
    arr = np.array([v for v in vals if v is not None], dtype=float)
    if len(arr) == 0:
        return {"mean": None, "n": 0}
    lo, hi = bootstrap_ci(arr, n_resamples=N_RESAMPLES, seed=SEED)
    return {"mean": float(arr.mean()), "ci_low": lo, "ci_high": hi, "n": int(len(arr))}


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties share the mean of their positions (as scipy does)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_ci(a: np.ndarray, b: np.ndarray) -> Dict:
    rng = np.random.default_rng(SEED)
    boots = []
    for _ in range(N_RESAMPLES):
        idx = rng.integers(0, len(a), len(a))
        r = spearman(a[idx], b[idx])
        if not math.isnan(r):
            boots.append(r)
    out = {"mean": spearman(a, b), "n": int(len(a))}
    if boots:
        out.update(ci_low=float(np.quantile(boots, 0.025)), ci_high=float(np.quantile(boots, 0.975)))
    return out


def compare_faithfulness(rows: List[Dict], top: int = 4) -> Dict:
    """ragas faithfulness against the own judge's, on the claims both scored."""
    pairs = [(r["id"], r["faithfulness"], r["own_faithfulness"]) for r in rows
             if r.get("faithfulness") is not None and r.get("own_faithfulness") is not None]
    if not pairs:
        return {"n": 0}
    ids = [p[0] for p in pairs]
    rag = np.array([p[1] for p in pairs], dtype=float)
    own = np.array([p[2] for p in pairs], dtype=float)
    diff = paired_bootstrap_diff(rag, own, n_resamples=N_RESAMPLES, seed=SEED)
    gaps = sorted(zip(ids, rag - own), key=lambda t: (-abs(t[1]), int(t[0])))
    verdicts = [v for r in rows for v in r.get("faithfulness_verdicts", [])]
    flagged = [v for v in verdicts if is_verdict_statement(v["statement"])]
    nv = [(r["faithfulness_without_verdict"], r["own_faithfulness"]) for r in rows
          if r.get("faithfulness_without_verdict") is not None and r.get("own_faithfulness") is not None]
    nv_rag = np.array([a for a, _ in nv], dtype=float)
    nv_own = np.array([b for _, b in nv], dtype=float)
    verdict_block = {
        "statements": len(verdicts),
        "verdict_statements": len(flagged),
        "verdict_statements_unsupported": sum(1 for v in flagged if not v["verdict"]),
        "unsupported": sum(1 for v in verdicts if not v["verdict"]),
        "faithfulness_without_verdict": ci([a for a, _ in nv]) if nv else {"mean": None, "n": 0},
        "difference_without_verdict": ({**paired_bootstrap_diff(nv_rag, nv_own, n_resamples=N_RESAMPLES, seed=SEED),
                                        "n": len(nv)} if nv else {"mean": None, "n": 0}),
    }
    return {
        "n": len(pairs),
        "ragas_mean": float(rag.mean()),
        "own_mean": float(own.mean()),
        "mean_difference": {**diff, "n": len(pairs)},
        "spearman": spearman_ci(rag, own),
        "exactly_equal": int(np.sum(np.isclose(rag, own))),
        "within_0.1": int(np.sum(np.abs(rag - own) <= 0.1 + 1e-9)),
        "ragas_lower": int(np.sum(rag < own - 1e-9)),
        "ragas_higher": int(np.sum(rag > own + 1e-9)),
        "largest_disagreements": [{"id": i, "ragas_minus_own": float(g)} for i, g in gaps[:top]],
        "verdict_statements": verdict_block,
    }


# ---------------------------------------------------------------- report


def _fmt(s: Optional[Dict], signed: bool = False) -> str:
    if not s or s.get("mean") is None:
        return "not run"
    f = "{:+.3f}" if signed else "{:.3f}"
    out = f.format(s["mean"])
    if s.get("ci_low") is not None:
        out += f" [{f.format(s['ci_low'])}, {f.format(s['ci_high'])}]"
    return out + f" (n={s['n']})"


def to_markdown(result: Dict) -> str:
    p, s, c = result["provenance"], result["summary"], result["comparison"]
    vb = c["verdict_statements"]
    rows = {r["id"]: r for r in result["claims"]}
    lines = [
        "# SciFact answers scored with RAGAs",
        "",
        "The same 50 answers as `scifact_answers.json`, scored again with the ragas library. "
        "Means over claims with a 95% bootstrap interval (1000 resamples, seed 0).",
        "",
        f"- command: `{p['command']}` at `{p['git_commit']}`" + (" (with uncommitted changes)" if p.get("git_dirty") else ""),
        f"- date (UTC): {p['date_utc']}",
        f"- ragas {p['ragas_version']}; judge: {p['judge']}; embeddings: {p['embed_model']}",
        f"- judge calls: {p['judge_calls']['total']} made in total over all runs, {p['judge_calls']['this_run']} by "
        f"the run that wrote this file, {p['judge_calls']['replies_used']} replies used (cap {p['judge_calls']['cap']})" + (f"; stopped: {p['stopped']}" if p.get("stopped") else ""),
        f"- answers: `{p['answers_file']}` (generator {p['generator']}, hybrid, top {p['top_k']})",
        "",
        "| metric | value | how it ran |",
        "|---|---|---|",
    ]
    for m in METRICS:
        lines.append(f"| {m} | {_fmt(s[m])} | {p['metric_variants'][m]} |")
    lines += [
        "",
        f"Context precision has a ceiling here: most claims have one relevant abstract and the "
        f"pipeline retrieves 5, so the best possible score is usually 0.2. The mean ceiling over "
        f"these claims is {result['context_precision_ceiling']:.3f}.",
        "",
        "## ragas faithfulness against the own judge",
        "",
        "Both judges are Claude Sonnet and both read the same five abstracts. They differ in the prompt: "
        "ragas first rewrites the answer into standalone statements, then judges each one; the own judge "
        "splits and judges in one call.",
        "",
        "| | value |",
        "|---|---|",
        f"| claims scored by both | {c['n']} |",
        f"| own judge faithfulness | {c['own_mean']:.3f} |",
        f"| ragas faithfulness | {c['ragas_mean']:.3f} |",
        f"| mean difference, ragas minus own (paired) | {_fmt(c['mean_difference'], signed=True)} |",
        f"| Spearman rank correlation | {_fmt(c['spearman'])} |",
        f"| claims with exactly equal scores | {c['exactly_equal']} |",
        f"| claims within 0.1 | {c['within_0.1']} |",
        f"| ragas lower / higher | {c['ragas_lower']} / {c['ragas_higher']} |",
        "",
        "### Where the gap comes from: verdict statements",
        "",
        "The answers start with a verdict (SUPPORTED, CONTRADICTED, NOT ENOUGH INFORMATION) and often repeat it "
        "(\"The claim is supported by the sources\"). The own judge's prompt says to ignore the verdict. ragas "
        "turns it into statements and asks whether the abstracts imply them, which they often do not, since the "
        "abstracts never mention the claim. Verdict statements are found with a regex (`VERDICT_STATEMENT`).",
        "",
        "| | value |",
        "|---|---|",
        f"| ragas statements | {vb['statements']} |",
        f"| of which verdict statements | {vb['verdict_statements']} |",
        f"| verdict statements judged unsupported | {vb['verdict_statements_unsupported']} of "
        f"{vb['unsupported']} unsupported statements |",
        f"| ragas faithfulness without verdict statements | {_fmt(vb['faithfulness_without_verdict'])} |",
        f"| difference to own judge without verdict statements (paired) | "
        f"{_fmt(vb['difference_without_verdict'], signed=True)} |",
        "",
        "## Largest disagreements",
        "",
    ]
    for d in c["largest_disagreements"]:
        r = rows[d["id"]]
        lines += [
            f"### claim {d['id']}: ragas {r['faithfulness']:.2f}, own judge {r['own_faithfulness']:.2f}",
            "",
            f"- claim: {r['claim']}",
            f"- gold {r['gold']}, answer verdict {r['verdict']}",
            "- own judge, unsupported: " + ("; ".join(f'"{t}"' for t in r["own_unsupported"]) or "none"),
            "- ragas, unsupported: " + ("; ".join(
                f'"{v["statement"]}"' for v in r.get("faithfulness_verdicts", []) if not v["verdict"]) or "none"),
        ]
        if NOTES.get(d["id"]):
            lines.append(f"- why (my reading): {NOTES[d['id']]}")
        lines.append("")
    errs = {r["id"]: r["errors"] for r in result["claims"] if r.get("errors")}
    lines += [f"Judge replies that could not be parsed: {sum(len(e) for e in errs.values())}"
              + (f" ({errs})" if errs else "") + ".", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- main


async def run(judge: CachedJudge, items: List[Dict], refs: Dict[str, Dict], embeddings) -> List[Dict]:
    from ragas.metrics import IDBasedContextPrecision
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    metrics = {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=STRICTNESS),
        "context_recall": ContextRecall(llm=judge),
        "context_precision": IDBasedContextPrecision(),
    }
    sem = asyncio.Semaphore(CONCURRENCY)
    done = 0

    async def one(it: Dict) -> Dict:
        nonlocal done
        async with sem:
            row = await score_claim(it, refs[it["id"]]["reference"], judge, metrics)
        done += 1
        print(f"  [{done}/{len(items)}] claim {it['id']}: "
              + " ".join(f"{m}={row[m]:.2f}" if row[m] is not None else f"{m}=none" for m in METRICS)
              + f"  (new calls {judge.calls})", flush=True)
        return row

    tasks = [asyncio.create_task(one(it)) for it in items]
    try:
        return list(await asyncio.gather(*tasks))  # in input order
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def build_result(items: List[Dict], refs: Dict[str, Dict], rows: List[Dict], judge: CachedJudge,
                 provenance_extra: Dict) -> Dict:
    claims = []
    for it, row in zip(items, rows):
        claims.append({
            "id": it["id"], "claim": it["claim"], "gold": it["gold"], "verdict": it["verdict"],
            "verdict_correct": it["verdict"] == GOLD_TO_VERDICT[it["gold"]],
            "gold_retrieved": it["gold_retrieved"], "retrieved": it["retrieved"], "gold_docs": it["gold_docs"],
            **{m: row[m] for m in METRICS},
            "own_faithfulness": own_faithfulness(it),
            "own_unsupported": own_unsupported(it),
            "reference": refs[it["id"]]["reference"],
            "errors": row["errors"],
            **details(judge.trace, it["id"]),
        })
        claims[-1]["faithfulness_without_verdict"] = without_verdict(claims[-1].get("faithfulness_verdicts", []))
    summary = {m: ci([c[m] for c in claims]) for m in METRICS}
    ceiling = float(np.mean([min(len(c["gold_docs"]), len(c["retrieved"])) / len(c["retrieved"]) for c in claims]))
    return {
        "provenance": provenance_extra,
        "summary": summary,
        "context_precision_ceiling": ceiling,
        "comparison": compare_faithfulness(claims),
        "claims": claims,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mlflow", action="store_true", help="log the result as an MLflow run")
    args = ap.parse_args(argv)

    from importlib.metadata import version

    from ragas.embeddings import HuggingFaceEmbeddings

    from eval.download_scifact import DATASET_VERSION, ensure_scifact
    from eval.provenance import provenance
    from eval.tracking import log_result_file

    state = json.loads(ANSWERS.read_text(encoding="utf-8"))
    items = state["items"]
    refs = build_references(ensure_scifact(), items)
    bad = [q for q, r in refs.items() if r["rationale_out_of_range"] or not r["reference"]]
    if bad:
        print(f"WARNING: rationale sentences missing for claims {bad}")

    cache = JudgeCache(CACHE)
    judge = CachedJudge(claude_call(JUDGE), cache, MAX_JUDGE_CALLS)
    embeddings = HuggingFaceEmbeddings(model=EMBED_MODEL)
    print(f"{len(items)} answers, {len(cache.entries)} cached judge replies, "
          f"{cache.attempts} calls made so far, cap {MAX_JUDGE_CALLS}", flush=True)

    stopped = None
    try:
        rows = asyncio.run(run(judge, items, refs, embeddings))
    except JudgeStopped as e:
        stopped = str(e)
    if stopped:
        print(f"STOPPED after {judge.calls} new calls ({cache.attempts} in total): {stopped}")
        print(f"cache kept: {len(cache.entries)} replies in {CACHE}; rerun to continue")
        return 2

    g = state["generated"]
    prov = provenance(
        "python -m eval.ragas_run",
        dataset=DATASET_VERSION,
        answers_file=f"eval/results/{ANSWERS.name}",
        generator=g["generator"],
        top_k=g["top_k"],
        judge=f"Claude {JUDGE} via Claude CLI (app provider 'claude'), no local settings loaded",
        judge_options=JUDGE_OPTIONS,
        ragas_version=version("ragas"),
        embed_model=EMBED_MODEL,
        metric_variants=METRIC_VARIANTS,
        judge_calls={"this_run": judge.calls, "replies_used": len(set(judge.keys_used)),
                     "total": cache.attempts, "cap": MAX_JUDGE_CALLS},
        cache_file=f"eval/results/{CACHE.name}",
        stopped=None,
    )
    result = build_result(items, refs, rows, judge, prov)
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT.with_suffix(".md").write_text(to_markdown(result), encoding="utf-8")
    print(to_markdown(result))
    log_result_file("ragas", OUT, flag=args.mlflow)
    return 0


if __name__ == "__main__":
    t0 = time.time()
    rc = main()
    print(f"done in {time.time() - t0:.0f}s")
    sys.exit(rc)
