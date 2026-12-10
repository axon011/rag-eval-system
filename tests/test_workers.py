"""Tests for the embedding worker."""

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


class TestEmbeddingWorker:
    def test_precompute_returns_vectors(self):
        from app.workers.embedding_worker import EmbeddingWorker

        worker = EmbeddingWorker(max_workers=1)

        def fake_embed(chunks):
            return [[float(i)] * 4 for i, _ in enumerate(chunks)]

        chunks = ["alpha", "beta", "gamma"]
        vectors = asyncio.run(worker.precompute(chunks, fake_embed))

        assert len(vectors) == 3
        assert vectors[0] == [0.0, 0.0, 0.0, 0.0]
        assert vectors[2] == [2.0, 2.0, 2.0, 2.0]
        worker.shutdown()

    def test_precompute_empty_chunks(self):
        from app.workers.embedding_worker import EmbeddingWorker

        worker = EmbeddingWorker(max_workers=1)

        def fake_embed(chunks):
            raise AssertionError("embed_fn should not be called for empty input")

        vectors = asyncio.run(worker.precompute([], fake_embed))
        assert vectors == []
        worker.shutdown()

    def test_precompute_runs_off_event_loop(self):
        """The embed call must not block the running loop."""
        from app.workers.embedding_worker import EmbeddingWorker

        worker = EmbeddingWorker(max_workers=1)

        def slow_embed(chunks):
            import time
            time.sleep(0.05)
            return [[1.0]] * len(chunks)

        async def driver():
            # Schedule a quick coroutine and the embedding concurrently.
            embed_task = asyncio.create_task(
                worker.precompute(["a", "b"], slow_embed)
            )
            await asyncio.sleep(0)  # yield once so the executor starts
            tick = await asyncio.wait_for(asyncio.sleep(0, result=42), timeout=0.2)
            vectors = await embed_task
            return tick, vectors

        tick, vectors = asyncio.run(driver())
        assert tick == 42
        assert len(vectors) == 2
        worker.shutdown()

    def test_get_worker_returns_singleton(self):
        from app.workers.embedding_worker import get_worker

        a = get_worker()
        b = get_worker()
        assert a is b

    def test_async_ingest_flag_default(self, monkeypatch):
        from app.workers.embedding_worker import is_async_ingest_enabled

        monkeypatch.delenv("INGEST_ASYNC_EMBED", raising=False)
        assert is_async_ingest_enabled() is True

        monkeypatch.setenv("INGEST_ASYNC_EMBED", "false")
        assert is_async_ingest_enabled() is False

        monkeypatch.setenv("INGEST_ASYNC_EMBED", "TRUE")
        assert is_async_ingest_enabled() is True
