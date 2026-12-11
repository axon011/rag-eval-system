"""Answer quality on a 50-claim SciFact sample: one judge-free score, two judged scores.

    python -m eval.answer_quality generate   # retrieve + answer with the generator (Ollama)
    python -m eval.answer_quality judge      # one judge call per answer (Claude CLI)
    python -m eval.answer_quality rescore    # recompute every number from the saved file
    add --mlflow (or set RAGEVAL_MLFLOW=1) to judge or rescore to log the result as an MLflow run

Each SciFact claim has a gold label against its evidence abstract: SUPPORT or
CONTRADICT. The pipeline is asked whether the claim is supported, using the
API defaults (hybrid retrieval, top 5, no query rewrite), and must start its
answer with a verdict.

- verdict accuracy (no judge): the answer's verdict matches the gold label.
- faithfulness (judged): share of the answer's statements the judge finds
  supported by the five retrieved abstracts, averaged over answers.
- answer relevance (judged): the judge's 1-5 rating of whether the answer
  addresses the claim.

Everything the judge saw and said is saved in eval/results/scifact_answers.json,
so the judged numbers can be recomputed without calling the judge again.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from eval.download_scifact import DATASET_VERSION, ensure_scifact
from eval.metrics import bootstrap_ci
from eval.provenance import provenance

RESULTS = Path(__file__).parent / "results"
OUT = RESULTS / "scifact_answers.json"
N_SAMPLE = 50
SEED = 0
TOP_K = 5
GENERATOR = "llama3.2:3b"
# shortcut: one judge on 50 answers, no human agreement check. upgrade: before comparing two systems whose faithfulness differs by less than ~0.1, add a second judge or human labels for at least 50 answers.
JUDGE = "sonnet"  # Claude Sonnet through the repo's `claude` provider (Claude CLI)
MAX_JUDGE_CALLS = 150
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GOLD_TO_VERDICT = {"SUPPORT": "SUPPORTED", "CONTRADICT": "CONTRADICTED"}
VERDICTS = ["NOT ENOUGH INFORMATION", "CONTRADICTED", "SUPPORTED"]

QUESTION_TEMPLATE = (
    "Is the following claim supported or contradicted by the sources? Start your answer "
    "with exactly one of SUPPORTED, CONTRADICTED or NOT ENOUGH INFORMATION, then explain "
    "briefly.\n\nClaim: {claim}"
)

JUDGE_TEMPLATE = """You are grading an answer produced by a retrieval-augmented system.

SOURCES (the only evidence the system had):
{sources}

QUESTION:
{question}

ANSWER:
{answer}

Do two things.
1. Split the ANSWER into its factual statements (ignore the leading verdict word and
   citation markers). For each statement decide whether the SOURCES support it. A
   statement is supported only if the SOURCES state or directly imply it.
2. Rate from 1 to 5 how well the ANSWER addresses the QUESTION (5 = gives a clear
   verdict on the claim and a reason; 1 = does not address the claim).

Reply with JSON only, no prose, in this shape:
{{"statements": [{{"text": "...", "supported": true}}], "relevance": 4}}"""


def sample_claims(data_dir: Path) -> List[Dict]:
    qrels: Dict[str, List[str]] = {}
    with (data_dir / "qrels" / "test.tsv").open(encoding="utf-8") as f:
        next(f)
        for line in f:
            qid, did, _ = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, []).append(did)
    claims = []
    with (data_dir / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] not in qrels:
                continue
            labels = {e["label"] for ev in q["metadata"].values() for e in ev}
            if len(labels) == 1:  # one unambiguous gold label
                claims.append({"id": q["_id"], "claim": q["text"], "gold": labels.pop(),
                               "gold_docs": qrels[q["_id"]]})
    claims.sort(key=lambda c: int(c["id"]))
    return random.Random(SEED).sample(claims, N_SAMPLE)


def parse_verdict(answer: str) -> Optional[str]:
    """First verdict word in the answer, or None. Checked longest-first so
    'NOT ENOUGH INFORMATION' is not read as something else."""
    head = answer.strip().upper()[:200]
    hits = [(head.find(v), v) for v in VERDICTS if v in head]
    if not hits:
        return None
    return min(hits)[1]


def parse_judge(raw: str) -> Optional[Dict]:
    """Pull the JSON object out of the judge's reply; None if it is unusable."""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        stmts = obj["statements"]
        rel = int(obj["relevance"])
    except (ValueError, KeyError, TypeError):
        return None
    if not 1 <= rel <= 5 or not isinstance(stmts, list):
        return None
    return {"n_statements": len(stmts),
            "n_supported": sum(1 for s in stmts if s.get("supported") is True),
            "relevance": rel}


def score(items: List[Dict]) -> Dict:
    def ci(vals: List[float]) -> Dict:
        arr = np.array(vals, dtype=float)
        if len(arr) == 0:
            return {"mean": None, "n": 0}
        lo, hi = bootstrap_ci(arr, seed=SEED)
        return {"mean": float(arr.mean()), "ci_low": lo, "ci_high": hi, "n": len(arr)}

    correct = [float(it["verdict"] == GOLD_TO_VERDICT[it["gold"]]) for it in items]
    with_gold = [c for c, it in zip(correct, items) if it["gold_retrieved"]]
    out = {
        "verdict_accuracy": ci(correct),
        "verdict_accuracy_gold_doc_retrieved": ci(with_gold),
        "verdict_counts": {v: sum(1 for it in items if it["verdict"] == v) for v in VERDICTS + [None]},
        "gold_counts": {g: sum(1 for it in items if it["gold"] == g) for g in GOLD_TO_VERDICT},
    }
    judged = [parse_judge(it["judge_raw"]) for it in items if it.get("judge_raw")]
    usable = [j for j in judged if j]
    faith = [j["n_supported"] / j["n_statements"] for j in usable if j["n_statements"] > 0]
    out["judge"] = {
        "answers_judged": len(judged),
        "unparseable": len(judged) - len(usable),
        "faithfulness": ci(faith),
        "relevance_1to5": ci([j["relevance"] for j in usable]),
        "relevance_share_4_or_5": ci([float(j["relevance"] >= 4) for j in usable]),
    }
    return out


def cmd_generate() -> int:
    from app.core.embedder import Embedder
    from app.core.generator import Generator
    from eval.bench import Bench, load_beir

    data = ensure_scifact()
    corpus, _, _ = load_beir(data, "test")
    claims = sample_claims(data)
    bench = Bench(corpus, embedder=Embedder(provider="sentence-transformers", model=EMBED_MODEL, use_cache=False))
    gen = Generator(model=GENERATOR, provider="ollama",
                    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    items = []
    for i, c in enumerate(claims, 1):
        question = QUESTION_TEMPLATE.format(claim=c["claim"])
        vec = bench.embedder.embed_query(c["claim"])
        # Retrieve on the claim itself; the instruction text would only add noise.
        hits = bench.retriever.retrieve(vec, c["claim"], mode="hybrid", top_k=TOP_K)
        doc_ids = [bench.doc_ids[h["chunk_index"]] for h in hits]
        answer = gen.generate(question, hits)
        items.append({**c, "question": question, "retrieved": doc_ids,
                      "gold_retrieved": any(d in doc_ids for d in c["gold_docs"]),
                      "sources": [h["text"] for h in hits], "answer": answer,
                      "verdict": parse_verdict(answer)})
        print(f"  [{i}/{len(claims)}] gold={c['gold']} verdict={items[-1]['verdict']}")
    save(items, generated=provenance("python -m eval.answer_quality generate", dataset=DATASET_VERSION,
                                     generator=f"ollama {GENERATOR}", embed_model=EMBED_MODEL,
                                     sample={"n": N_SAMPLE, "seed": SEED}, top_k=TOP_K,
                                     retrieval="hybrid rrf_k=60, no rewrite"))
    return 0


def judge_prompt(it: Dict) -> str:
    sources = "\n\n".join(f"[Source {i + 1}]: {t}" for i, t in enumerate(it["sources"]))
    return JUDGE_TEMPLATE.format(sources=sources, question=it["question"], answer=it["answer"])


def cmd_judge() -> int:
    # Built exactly like app.core.generator._build_claude_code_llm (the app's "claude"
    # provider), imported directly so this step does not need the Ollama/OpenAI stack.
    from langchain_claude_code import ChatClaudeCode

    state = json.loads(OUT.read_text(encoding="utf-8"))
    items = state["items"]
    llm = ChatClaudeCode(model=JUDGE, permission_mode="default")
    calls = 0
    stopped = None
    for i, it in enumerate(items, 1):
        if it.get("judge_raw"):
            continue
        if calls >= MAX_JUDGE_CALLS:
            stopped = f"call cap {MAX_JUDGE_CALLS} reached"
            break
        prompt = judge_prompt(it)
        calls += 1
        try:
            raw = llm.invoke(prompt).content
        except Exception as e:  # auth, usage or rate limit: stop, do not retry
            stopped = f"judge call {calls} failed: {type(e).__name__}: {str(e)[:300]}"
            break
        it["judge_prompt"] = prompt
        it["judge_raw"] = raw
        print(f"  [{i}/{len(items)}] judged: {parse_judge(raw)}")
        save(items, **{k: v for k, v in state.items() if k not in ("items", "scores")})
    state = json.loads(OUT.read_text(encoding="utf-8"))
    state.setdefault("judged", provenance("python -m eval.answer_quality judge",
                                          judge=f"Claude {JUDGE} via Claude CLI (app provider 'claude')"))
    state["judged"]["calls_this_run"] = calls
    state["judged"]["stopped"] = stopped
    save(state["items"], **{k: v for k, v in state.items() if k not in ("items", "scores")})
    if stopped:
        print(f"STOPPED: {stopped}")
    return 1 if stopped and not calls else 0


def save(items: List[Dict], **meta) -> None:
    RESULTS.mkdir(exist_ok=True)
    state = {**meta, "scores": score(items), "items": items}
    OUT.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (RESULTS / "scifact_answers.md").write_text(to_markdown(state), encoding="utf-8")


def _fmt(s: Dict) -> str:
    if s.get("mean") is None:
        return "not run"
    return f"{s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}] (n={s['n']})"


def to_markdown(state: Dict) -> str:
    g, s = state.get("generated", {}), state["scores"]
    j = state.get("judged") or {}
    return "\n".join([
        "# SciFact answer quality (50-claim sample)",
        "",
        f"- generate: `{g.get('command')}` at `{g.get('git_commit')}`, {g.get('date_utc')}",
        f"- generator: {g.get('generator')}; retrieval: {g.get('retrieval')}, top {g.get('top_k')}",
        f"- judge: {j.get('judge', 'not run')}" + (f"; stopped: {j['stopped']}" if j.get("stopped") else ""),
        f"- sample: {g.get('sample')}, gold labels {s['gold_counts']}",
        "- intervals: 95% bootstrap over answers, 1000 resamples, seed 0",
        "",
        "| metric | value |",
        "|---|---|",
        f"| verdict accuracy (no judge) | {_fmt(s['verdict_accuracy'])} |",
        f"| verdict accuracy, gold abstract in top 5 | {_fmt(s['verdict_accuracy_gold_doc_retrieved'])} |",
        f"| faithfulness (judged) | {_fmt(s['judge']['faithfulness'])} |",
        f"| answer relevance 1-5 (judged) | {_fmt(s['judge']['relevance_1to5'])} |",
        f"| answer relevance 4 or 5 (judged) | {_fmt(s['judge']['relevance_share_4_or_5'])} |",
        "",
        f"Verdicts given: {s['verdict_counts']}. Judge replies that could not be parsed: "
        f"{s['judge']['unparseable']} of {s['judge']['answers_judged']}.",
        "",
    ])


def cmd_rescore() -> int:
    state = json.loads(OUT.read_text(encoding="utf-8"))
    for it in state["items"]:
        it["verdict"] = parse_verdict(it["answer"])
    save(state["items"], **{k: v for k, v in state.items() if k not in ("items", "scores")})
    print(to_markdown(json.loads(OUT.read_text(encoding="utf-8"))))
    return 0


def main(argv: List[str]) -> int:
    use_mlflow = "--mlflow" in argv
    args = [a for a in argv if a != "--mlflow"]
    cmd = args[0] if args else "rescore"
    rc = {"generate": cmd_generate, "judge": cmd_judge, "rescore": cmd_rescore}[cmd]()
    if rc == 0 and cmd in ("judge", "rescore"):
        from eval.tracking import log_result_file

        log_result_file("answers", OUT, flag=use_mlflow)
    return rc


if __name__ == "__main__":
    t0 = time.time()
    rc = main(sys.argv[1:])
    print(f"done in {time.time() - t0:.0f}s")
    sys.exit(rc)
