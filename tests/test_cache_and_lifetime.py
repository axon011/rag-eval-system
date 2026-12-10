"""Query cache keys on every answer-changing setting; the pipeline is built once per process."""

import asyncio
import time
from unittest.mock import MagicMock, patch

from app.cache.query_cache import CachedResponse, QueryCache


def _resp(answer="a"):
    return CachedResponse(answer=answer, sources=[], retrieved_chunks=0,
                          retrieval_mode="hybrid", rewritten_query=None, timestamp=time.time())


def test_cache_key_includes_settings():
    cache = QueryCache(maxsize=10, ttl=60)
    base = {"model": "m1", "provider": "ollama", "retrieval_mode": "hybrid",
            "max_chunks": 5, "rewrite_query": True, "rrf_k": 60, "embed_model": "e"}
    cache.set("What is X?", _resp(), base)

    assert cache.get("what is   x?", base) is not None  # exact match after case/space normalization
    for field, other in [("model", "m2"), ("retrieval_mode", "dense"), ("max_chunks", 10),
                         ("rewrite_query", False), ("rrf_k", 10), ("embed_model", "e2")]:
        assert cache.get("What is X?", {**base, field: other}) is None, field
    assert cache.get("What is Y?", base) is None


def test_pipeline_is_built_once_and_request_settings_reach_query():
    import app.core.pipeline as pl

    pl._shared = None
    fake = MagicMock()
    fake.effective_settings.return_value = {"retrieval_mode": "sparse"}
    fake.query.return_value = {"answer": "x", "sources": [], "retrieved_chunks": 0,
                               "retrieval_mode": "sparse", "rewritten_query": None}
    from app.models.schemas import QueryRequest
    from app.routes import query as route

    with patch.object(pl, "RAGPipeline", return_value=fake) as ctor, \
         patch.object(route, "QUERY_CACHE_ENABLED", False):
        for q in ("q1", "q2", "q3"):
            req = QueryRequest(question=q, provider="ollama", model="llama3.2",
                               retrieval_mode="sparse", max_chunks=7)
            asyncio.run(route.query_documents(req))
    pl._shared = None

    assert ctor.call_count == 1
    kwargs = fake.query.call_args.kwargs
    assert kwargs["retrieval_mode"] == "sparse" and kwargs["max_chunks"] == 7


def test_effective_settings_prefers_request_values():
    from app.core.pipeline import RAGPipeline

    emb = MagicMock()
    emb.get_model_name.return_value = "minilm"
    ret = MagicMock()
    ret.rrf_k = 60
    p = RAGPipeline(embedder=emb, retriever=ret, generator=MagicMock(),
                    retrieval_mode="hybrid", model="m0", provider="ollama", max_chunks=5)
    s = p.effective_settings(False, retrieval_mode="dense", max_chunks=3, model="m1")
    assert s == {"retrieval_mode": "dense", "max_chunks": 3, "model": "m1", "provider": "ollama",
                 "rewrite_query": False, "rrf_k": 60, "embed_model": "minilm"}
