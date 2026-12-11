"""MLflow logging for the evaluation runs. Off unless asked for.

Turn it on with the `--mlflow` flag of an eval command, or with RAGEVAL_MLFLOW=1.
Without either, nothing is imported from mlflow and nothing is written, so tests
and CI never create runs by accident.

Where runs go:
- MLFLOW_TRACKING_URI, if set (a server, or any URI MLflow accepts);
- otherwise a local store in `mlruns/` at the repo root (git-ignored): a SQLite
  file `mlruns/mlflow.db` for runs, params and metrics, and `mlruns/artifacts/`
  for the logged result files. MLflow 3.x refuses the old plain-folder store by
  default, so the local store is a SQLite file inside that folder.

Open the local store with:

    mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

This module also turns each committed result file into run records
(`retrieval_records`, `answers_records`, `ragas_records`). The eval commands
log the file they just wrote; `eval/mlflow_backfill.py` logs the committed ones.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
LOCAL_STORE = ROOT / "mlruns"
EXPERIMENT = "rag-eval-scifact"
ENV_FLAG = "RAGEVAL_MLFLOW"

# MLflow phones home and prints hints by default; neither is wanted here.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def enabled(flag: bool = False) -> bool:
    """True when the caller passed --mlflow or RAGEVAL_MLFLOW is 1/true/yes."""
    return flag or os.getenv(ENV_FLAG, "").strip().lower() in {"1", "true", "yes"}


def tracking_uri(store_dir: Optional[Path] = None) -> str:
    if os.getenv("MLFLOW_TRACKING_URI") and store_dir is None:
        return os.environ["MLFLOW_TRACKING_URI"]
    store = Path(store_dir or LOCAL_STORE).resolve()
    return "sqlite:///" + (store / "mlflow.db").as_posix()


def metric_key(name: str) -> str:
    """MLflow keys allow letters, digits, _ - . / and space; '@' is not allowed."""
    return re.sub(r"[^\w\-./ ]", "_", name.replace("@", "_at_"))


@dataclass
class RunRecord:
    """One MLflow run: what to log, independent of MLflow itself."""

    name: str
    params: Dict[str, Any]
    metrics: Dict[str, float]
    artifacts: List[Path] = field(default_factory=list)
    tags: Dict[str, str] = field(default_factory=dict)
    children: List["RunRecord"] = field(default_factory=list)


def _ci_metrics(prefix: str, s: Optional[Dict]) -> Dict[str, float]:
    """mean / ci_low / ci_high (and n) of a summary dict, NaN and None dropped."""
    if not s or s.get("mean") is None:
        return {}
    out = {prefix: s["mean"]}
    for k in ("ci_low", "ci_high"):
        if s.get(k) is not None:
            out[f"{prefix}_{k}"] = s[k]
    if s.get("n") is not None:
        out[f"{prefix}_n"] = s["n"]
    return {metric_key(k): float(v) for k, v in out.items() if not math.isnan(float(v))}


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _method_params(name: str, prov: Dict) -> Dict[str, Any]:
    """Parameters of one retrieval run, read from its name in scifact_retrieval.json."""
    method = "bm25" if name.startswith("bm25") else "dense" if name.startswith("dense") else "hybrid"
    m = re.search(r"rrf(\d+)", name)
    rewrite = name.endswith("_rewrite")
    return {
        "method": method,
        "rrf_k": int(m.group(1)) if m else "n/a",
        "rewrite": rewrite,
        "rewrite_model": prov.get("rewrite_model") if rewrite else "none",
        "embed_model": prov.get("embed_model") if method != "bm25" else "none",
    }


def _common_params(prov: Dict, dataset: str) -> Dict[str, Any]:
    return {
        "dataset": dataset,
        "git_commit": prov.get("git_commit"),
        "git_dirty": prov.get("git_dirty"),
        "command": prov.get("command"),
        "date_utc": prov.get("date_utc"),
    }


def retrieval_records(result: Dict, path: Path) -> RunRecord:
    """scifact_retrieval.json -> a parent run plus one child run per method."""
    prov = result["provenance"]
    ds = prov["dataset"]
    dataset = f"{ds['name']} {ds['split']} sha256:{ds['sha256'][:12]}"
    children = []
    for name, metrics in result["methods"].items():
        flat: Dict[str, float] = {}
        for m, s in metrics.items():
            flat.update(_ci_metrics(m, s))
        children.append(RunRecord(
            name=name,
            params={**_common_params(prov, dataset), **_method_params(name, prov), "k": prov["top_k"],
                    "bootstrap": f"{prov['bootstrap']['resamples']} resamples, seed {prov['bootstrap']['seed']}"},
            metrics=flat,
            tags={"eval": "retrieval"},
        ))
    diffs: Dict[str, float] = {}
    for comp, metrics in result["comparisons"].items():
        slug = comp.replace(" - ", "_minus_")
        for m, s in metrics.items():
            diffs.update(_ci_metrics(f"diff.{slug}.{m}", s))
    return RunRecord(
        name="scifact-retrieval",
        params={**_common_params(prov, dataset), "k": prov["top_k"], "embed_model": prov.get("embed_model"),
                "rewrite_model": prov.get("rewrite_model") or "not run",
                "hybrid_candidates_per_list": prov.get("hybrid_candidates_per_list"),
                "methods": ",".join(result["methods"])},
        metrics=diffs,
        artifacts=[path, path.with_suffix(".md")],
        tags={"eval": "retrieval", "result_sha256": _file_sha(path)},
        children=children,
    )


def answers_records(state: Dict, path: Path) -> RunRecord:
    """scifact_answers.json -> one run."""
    g, j, s = state.get("generated", {}), state.get("judged") or {}, state["scores"]
    metrics: Dict[str, float] = {}
    metrics.update(_ci_metrics("verdict_accuracy", s["verdict_accuracy"]))
    metrics.update(_ci_metrics("verdict_accuracy_gold_retrieved", s["verdict_accuracy_gold_doc_retrieved"]))
    metrics.update(_ci_metrics("faithfulness_own_judge", s["judge"]["faithfulness"]))
    metrics.update(_ci_metrics("relevance_1to5_own_judge", s["judge"]["relevance_1to5"]))
    metrics.update(_ci_metrics("relevance_4or5_own_judge", s["judge"]["relevance_share_4_or_5"]))
    metrics["judge_calls"] = float(j.get("calls_this_run") or 0)
    metrics["judge_unparseable"] = float(s["judge"]["unparseable"])
    sample = g.get("sample") or {}
    return RunRecord(
        name="scifact-answers",
        params={**_common_params(g, g.get("dataset")), "method": "hybrid", "k": g.get("top_k"), "rrf_k": 60,
                "rewrite": False, "generator": g.get("generator"), "embed_model": g.get("embed_model"),
                "judge": j.get("judge", "not run"), "judge_git_commit": j.get("git_commit"),
                "sample_n": sample.get("n"), "sample_seed": sample.get("seed")},
        metrics=metrics,
        artifacts=[path, path.with_suffix(".md")],
        tags={"eval": "answers", "result_sha256": _file_sha(path)},
    )


def ragas_records(result: Dict, path: Path) -> RunRecord:
    """scifact_ragas.json -> one run."""
    p = result["provenance"]
    metrics: Dict[str, float] = {}
    for name, s in result["summary"].items():
        metrics.update(_ci_metrics(f"ragas.{name}", s))
    c = result.get("comparison", {})
    metrics.update(_ci_metrics("faithfulness_ragas_minus_own", c.get("mean_difference")))
    if c.get("spearman") is not None:
        metrics.update(_ci_metrics("faithfulness_spearman", c["spearman"]))
    vb = c.get("verdict_statements") or {}
    metrics.update(_ci_metrics("ragas.faithfulness_without_verdict", vb.get("faithfulness_without_verdict")))
    metrics.update(_ci_metrics("faithfulness_ragas_minus_own_without_verdict", vb.get("difference_without_verdict")))
    metrics["judge_calls_total"] = float(p["judge_calls"]["total"])
    metrics["judge_calls_this_run"] = float(p["judge_calls"]["this_run"])
    return RunRecord(
        name="scifact-ragas",
        params={**_common_params(p, p.get("dataset")), "method": "hybrid", "k": p.get("top_k"), "rrf_k": 60,
                "rewrite": False, "generator": p.get("generator"), "judge": p.get("judge"),
                "ragas_version": p.get("ragas_version"), "embed_model": p.get("embed_model"),
                "answers_file": p.get("answers_file"),
                **{f"variant.{k}": v for k, v in p.get("metric_variants", {}).items()}},
        metrics=metrics,
        artifacts=[path, path.with_suffix(".md")],
        tags={"eval": "ragas", "result_sha256": _file_sha(path)},
    )


def _clean(v: Any) -> str:
    s = "None" if v is None else str(v)
    return s[:500]  # MLflow caps param values; ours are short anyway


def log_record(record: RunRecord, store_dir: Optional[Path] = None, source: str = "live",
               skip_if_logged: bool = False) -> Optional[str]:
    """Log one record (and its children) as MLflow runs. Returns the parent run id,
    or None if `skip_if_logged` found a run with the same result file hash."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri(store_dir))
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        artifact_location = None
        if store_dir is not None or not os.getenv("MLFLOW_TRACKING_URI"):
            artifact_location = (Path(store_dir or LOCAL_STORE).resolve() / "artifacts").as_uri()
        exp_id = client.create_experiment(EXPERIMENT, artifact_location=artifact_location)
    else:
        exp_id = exp.experiment_id

    sha = record.tags.get("result_sha256")
    if skip_if_logged and sha:
        found = client.search_runs([exp_id], filter_string=f"tags.result_sha256 = '{sha}' "
                                   f"and tags.source = '{source}'", max_results=1)
        if found:
            return None

    def _log(rec: RunRecord, parent_tags: Dict[str, str]) -> str:
        # mlflow.user would otherwise be the local OS account name.
        tags = {"mlflow.user": "rageval", "source": source, **parent_tags, **rec.tags}
        with mlflow.start_run(run_name=rec.name, experiment_id=exp_id, nested=bool(parent_tags),
                              tags=tags) as run:
            mlflow.log_params({metric_key(k): _clean(v) for k, v in rec.params.items()})
            if rec.metrics:
                mlflow.log_metrics(rec.metrics)
            for a in rec.artifacts:
                if Path(a).exists():
                    mlflow.log_artifact(str(a))
            for child in rec.children:
                _log(child, {"parent": rec.name, **({"result_sha256": sha} if sha else {})})
            return run.info.run_id

    return _log(record, {})


def log_result_file(kind: str, path: Path, flag: bool = False, source: str = "live") -> Optional[str]:
    """Called at the end of an eval command: log the file it just wrote, if enabled."""
    if not enabled(flag):
        return None
    import json

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    record = {"retrieval": retrieval_records, "answers": answers_records, "ragas": ragas_records}[kind](data, Path(path))
    run_id = log_record(record, source=source)
    print(f"[mlflow] logged {record.name} as run {run_id} to {tracking_uri()}")
    return run_id


def search_table(store_dir: Optional[Path] = None, source: Optional[str] = None,
                 columns: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """Rows of mlflow.search_runs for this experiment, as plain dicts."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri(store_dir))
    flt = f"tags.source = '{source}'" if source else ""
    df = mlflow.search_runs(experiment_names=[EXPERIMENT], filter_string=flt, order_by=["attributes.start_time ASC"])
    if df.empty:
        return []
    keep: Iterable[str] = [c for c in columns if c in df.columns] or list(df.columns)
    return df[list(keep)].to_dict(orient="records")
