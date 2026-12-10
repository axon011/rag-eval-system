"""Run the app's own Retriever over a BEIR dataset.

Every ranking here goes through app.core.retriever.Retriever: the same BM25
tokenizer, the same Qdrant dense search and the same RRF code the API uses.
Documents are indexed whole (title + abstract), one point per document, which
is how BEIR scores retrieval. The API instead chunks uploads into 512-character
pieces; that difference is listed in the README limits.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from app.core.retriever import Retriever

Corpus = Dict[str, str]  # doc id -> text that gets indexed
DenseCache = Mapping[str, Sequence[Tuple[str, float]]]  # query id -> [(doc id, score)], best first


def load_beir(path: Path, split: str = "test") -> Tuple[Corpus, Dict[str, str], Dict[str, Dict[str, int]]]:
    corpus: Corpus = {}
    with (path / "corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = f"{d.get('title', '')}\n{d['text']}".strip()

    qrels: Dict[str, Dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(score)

    queries: Dict[str, str] = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if q["_id"] in qrels:
                queries[q["_id"]] = q["text"]
    return corpus, queries, qrels


class Bench:
    """Index a corpus once, then rank queries with any retrieval mode.

    embedder=None builds the BM25 index only, with no Qdrant collection and no
    model. Hybrid then needs a dense_cache of precomputed dense rankings.
    """

    def __init__(self, corpus: Corpus, embedder=None, batch_size: int = 256):
        # shortcut: one point per whole abstract, while the API indexes 512-char chunks, so chunking losses are not measured. upgrade: when evaluating the API path or documents longer than ~2,000 chars, chunk with the app loader and max-pool chunk ranks per document.
        self.doc_ids: List[str] = list(corpus)
        texts = [corpus[d] for d in self.doc_ids]
        self.embedder = embedder
        self.retriever = Retriever(
            qdrant_mode="memory", collection_name=f"bench-{uuid.uuid4().hex[:8]}", top_k=10
        )
        if embedder is None:
            self.retriever.chunks = texts
            self.retriever._build_bm25_index(texts)
            return
        self.retriever.ensure_dimension(embedder.get_dimension())
        vectors: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            vectors.extend(embedder.embed_documents(texts[i : i + batch_size]))
        # add_documents assigns chunk_index 0..n-1 in this order, which maps back to doc_ids.
        self.retriever.add_documents(texts, vectors)

    def _ids(self, results: List[Dict]) -> List[str]:
        return [self.doc_ids[r["chunk_index"]] for r in results]

    def dense_with_scores(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        vec = self.embedder.embed_query(query)
        hits = self.retriever.dense_retrieval(vec, top_k=top_k)
        return [(self.doc_ids[h["chunk_index"]], float(h["score"])) for h in hits]

    def rank(
        self,
        queries: Mapping[str, str],
        mode: str,
        top_k: int = 10,
        rrf_k: int = 60,
        dense_cache: Optional[DenseCache] = None,
    ) -> Dict[str, List[str]]:
        index_of = {d: i for i, d in enumerate(self.doc_ids)}
        run: Dict[str, List[str]] = {}
        try:
            self._rank_into(run, queries, mode, top_k, rrf_k, dense_cache, index_of)
        finally:
            # Drop the per-query dense stub so later calls use the real method again.
            self.retriever.__dict__.pop("dense_retrieval", None)
        return run

    def _rank_into(self, run, queries, mode, top_k, rrf_k, dense_cache, index_of) -> None:
        for qid, text in queries.items():
            if dense_cache is not None:
                cached = [
                    {"text": self.retriever.chunks[index_of[d]], "score": s,
                     "chunk_index": index_of[d], "method": "dense"}
                    for d, s in dense_cache[qid]
                ]

                def cached_dense(_vec, top_k=5, _c=cached):
                    if top_k > len(_c):
                        raise ValueError(f"dense cache holds {len(_c)} hits, {top_k} requested")
                    return _c[:top_k]

                # Swap only the dense step; BM25 and the RRF code stay the real ones.
                self.retriever.dense_retrieval = cached_dense
                vec: List[float] = []
            elif mode == "sparse":
                vec = []
            else:
                vec = self.embedder.embed_query(text)
            hits = self.retriever.retrieve(vec, text, mode=mode, top_k=top_k, rrf_k=rrf_k)
            run[qid] = self._ids(hits)
