"""MLflow logging against a real temporary store, and the backfill of the
committed result files. Needs requirements-eval.txt (mlflow); skipped without it
unless RAGEVAL_REQUIRE_EVAL_DEPS=1."""

import json
import os
import shutil
from pathlib import Path

import pytest

if os.getenv("RAGEVAL_REQUIRE_EVAL_DEPS") != "1":
    pytest.importorskip("mlflow")

import mlflow  # noqa: E402

from eval import mlflow_backfill, tracking  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "eval" / "results"


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(tracking.ENV_FLAG, raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def _runs(store):
    mlflow.set_tracking_uri(tracking.tracking_uri(store))
    return mlflow.search_runs(experiment_names=[tracking.EXPERIMENT])


def test_disabled_by_default_writes_nothing(no_env, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "LOCAL_STORE", tmp_path / "mlruns")
    assert tracking.enabled() is False
    assert tracking.log_result_file("answers", RESULTS / "scifact_answers.json") is None
    assert not (tmp_path / "mlruns").exists()


def test_enabled_by_flag_or_env(no_env, monkeypatch):
    assert tracking.enabled(flag=True)
    for v in ("1", "true", "YES"):
        monkeypatch.setenv(tracking.ENV_FLAG, v)
        assert tracking.enabled()
    monkeypatch.setenv(tracking.ENV_FLAG, "0")
    assert not tracking.enabled()


def test_tracking_uri_default_and_env(no_env, monkeypatch, tmp_path):
    assert tracking.tracking_uri(tmp_path).startswith("sqlite:///") and tracking.tracking_uri(tmp_path).endswith("/mlflow.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://example:5000")
    assert tracking.tracking_uri() == "http://example:5000"


def test_metric_key_removes_at_sign():
    assert tracking.metric_key("ndcg@10_ci_low") == "ndcg_at_10_ci_low"


def test_log_record_writes_params_metrics_artifacts(no_env, tmp_path):
    art = tmp_path / "result.json"
    art.write_text("{}", encoding="utf-8")
    rec = tracking.RunRecord(name="r1", params={"k": 5, "method": "bm25"},
                             metrics={"ndcg_at_10": 0.5, "ndcg_at_10_ci_low": 0.4}, artifacts=[art],
                             tags={"result_sha256": "x1"},
                             children=[tracking.RunRecord(name="child", params={"k": 5}, metrics={"m": 1.0})])
    run_id = tracking.log_record(rec, store_dir=tmp_path / "store")
    df = _runs(tmp_path / "store")
    assert set(df["tags.mlflow.runName"]) == {"r1", "child"}
    parent = df[df["run_id"] == run_id].iloc[0]
    assert parent["params.method"] == "bm25" and parent["metrics.ndcg_at_10"] == 0.5
    assert parent["tags.mlflow.user"] == "rageval"  # not the OS account name
    child = df[df["tags.mlflow.runName"] == "child"].iloc[0]
    assert child["tags.mlflow.parentRunId"] == run_id
    files = [a.path for a in mlflow.MlflowClient().list_artifacts(run_id)]
    assert files == ["result.json"]
    assert (tmp_path / "store" / "artifacts").is_dir()


def test_live_logging_from_an_eval_command(no_env, tmp_path, monkeypatch):
    monkeypatch.setattr(tracking, "LOCAL_STORE", tmp_path / "mlruns")
    monkeypatch.setenv(tracking.ENV_FLAG, "1")
    run_id = tracking.log_result_file("answers", RESULTS / "scifact_answers.json")
    df = _runs(tmp_path / "mlruns")
    row = df[df["run_id"] == run_id].iloc[0]
    assert row["tags.source"] == "live"
    assert row["metrics.verdict_accuracy"] == pytest.approx(0.76)
    assert row["metrics.faithfulness_own_judge"] == pytest.approx(0.8496666, abs=1e-6)


def test_retrieval_records_match_the_committed_file():
    data = json.loads((RESULTS / "scifact_retrieval.json").read_text(encoding="utf-8"))
    rec = tracking.retrieval_records(data, RESULTS / "scifact_retrieval.json")
    by_name = {c.name: c for c in rec.children}
    assert set(by_name) == set(data["methods"])
    h = by_name["hybrid_rrf60"]
    assert h.params["method"] == "hybrid" and h.params["rrf_k"] == 60 and h.params["rewrite"] is False
    assert h.metrics["ndcg_at_10"] == data["methods"]["hybrid_rrf60"]["ndcg@10"]["mean"]
    assert h.metrics["ndcg_at_10_ci_high"] == data["methods"]["hybrid_rrf60"]["ndcg@10"]["ci_high"]
    assert by_name["dense_rewrite"].params["rewrite"] is True
    assert by_name["bm25"].params["embed_model"] == "none"


def _copy_results(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    for name in ("scifact_retrieval.json", "scifact_retrieval.md", "scifact_answers.json", "scifact_answers.md",
                 "scifact_ragas.json", "scifact_ragas.md"):
        if (RESULTS / name).exists():
            shutil.copy(RESULTS / name, d / name)
    return d


def test_backfill_logs_committed_files_once(no_env, tmp_path):
    results = _copy_results(tmp_path)
    store = tmp_path / "store"
    first = mlflow_backfill.backfill(store, results_dir=results)
    assert first["scifact-retrieval"] and first["scifact-answers"]
    second = mlflow_backfill.backfill(store, results_dir=results)
    assert all(v is None for v in second.values())  # nothing logged twice
    df = _runs(store)
    n_methods = len(json.loads((results / "scifact_retrieval.json").read_text(encoding="utf-8"))["methods"])
    assert len(df) == len(first) + n_methods

    md = mlflow_backfill.table_markdown(tracking.search_table(store, source="backfill"), results_dir=results)
    assert "| hybrid_rrf60 | hybrid | 10 | 60 | False | 0.757 [0.711, 0.802]" in md
    assert "| bm25 | bm25 | 10 | n/a | False | 0.727 [0.677, 0.773]" in md
    assert "0.760 [0.640, 0.860]" in md  # verdict accuracy
    assert "| scifact-retrieval |" not in md  # the parent has no per-method metrics
    assert str(tmp_path) not in md and "Users" not in md


def test_table_ignores_runs_from_other_result_files(no_env, tmp_path):
    results = _copy_results(tmp_path)
    store = tmp_path / "store"
    mlflow_backfill.backfill(store, results_dir=results)
    rows = tracking.search_table(store, source="backfill")
    (results / "scifact_answers.json").write_text("{}", encoding="utf-8")  # file changed since the backfill
    md = mlflow_backfill.table_markdown(rows, results_dir=results)
    assert "scifact-answers" not in md
