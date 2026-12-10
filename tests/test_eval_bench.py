"""The benchmark harness ranks through the real Retriever, and its CI path matches the live path."""

import numpy as np

from eval.bench import Bench

CORPUS = {
    "d1": "aspirin reduces risk of heart attack",
    "d2": "statins lower cholesterol in adults",
    "d3": "vitamin d and bone density in older women",
    "d4": "exercise improves heart health and blood pressure",
    "d5": "sleep deprivation impairs memory consolidation",
    "d6": "coffee intake and liver enzymes",
}
QUERIES = {"q1": "heart attack aspirin", "q2": "memory and sleep"}


class FakeEmbedder:
    """Bag-of-letters vectors: deterministic, no model download."""

    def get_dimension(self):
        return 26

    def _vec(self, text):
        v = np.zeros(26)
        for ch in text.lower():
            if "a" <= ch <= "z":
                v[ord(ch) - 97] += 1
        return (v / (np.linalg.norm(v) or 1)).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_bm25_ranks_map_back_to_doc_ids():
    run = Bench(CORPUS).rank(QUERIES, "sparse", top_k=3)
    assert run["q1"][0] == "d1"
    assert run["q2"][0] == "d5"


def test_hybrid_with_cached_dense_equals_live_hybrid():
    bench = Bench(CORPUS, embedder=FakeEmbedder())
    live = bench.rank(QUERIES, "hybrid", top_k=2, rrf_k=60)
    cache = {q: bench.dense_with_scores(t, 4) for q, t in QUERIES.items()}
    cached = bench.rank(QUERIES, "hybrid", top_k=2, rrf_k=60, dense_cache=cache)
    assert cached == live
    # The dense stub must not leak into later live calls.
    assert "dense_retrieval" not in bench.retriever.__dict__
    assert bench.rank(QUERIES, "hybrid", top_k=2) == live
