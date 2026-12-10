import os
import threading
from typing import List, Dict, Any, Optional
import uuid
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import re
from rank_bm25 import BM25Okapi


class Retriever:
    _instance: Optional["Retriever"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "Retriever":
        """Singleton — keeps BM25 index alive across requests."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def __init__(
        self,
        qdrant_host: Optional[str] = None,
        qdrant_port: Optional[int] = None,
        collection_name: Optional[str] = None,
        top_k: int = 5,
        qdrant_mode: Optional[str] = None,
    ):
        self.qdrant_host = qdrant_host or os.getenv("QDRANT_HOST", "qdrant")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
        self.collection_name = collection_name or os.getenv("QDRANT_COLLECTION", "documents")
        self.top_k = top_k or int(os.getenv("TOP_K", "5"))
        self.rrf_k = int(os.getenv("RRF_K", "60"))

        # Three modes:
        #   memory  — ":memory:", RAM only, nothing survives a restart (fast tests)
        #   local   — on-disk local storage, survives restarts, NO server/container
        #             needed (durable single-process store; the app is the only writer)
        #   server  — a running Qdrant instance over host:port
        qdrant_mode = (qdrant_mode or os.getenv("QDRANT_MODE", "server")).lower()
        if qdrant_mode == "memory":
            self.client = QdrantClient(location=":memory:")
        elif qdrant_mode in ("local", "disk", "path"):
            # Persist under QDRANT_PATH (default ./qdrant_data). Local mode holds a
            # file lock, so only one process may open the path at a time — fine
            # here since the Retriever is a per-process singleton.
            self.qdrant_path = os.getenv("QDRANT_PATH", "./qdrant_data")
            self.client = QdrantClient(path=self.qdrant_path)
        else:
            self.client = QdrantClient(host=self.qdrant_host, port=self.qdrant_port)
        self._ensure_collection()

        self.bm25_index: Optional[BM25Okapi] = None
        self.chunks: List[str] = []
        # Serializes add_documents + BM25 rebuilds across concurrent /ingest requests.
        self._write_lock = threading.Lock()

        # Rebuild BM25 index from existing Qdrant data on startup
        self._rebuild_bm25_from_qdrant()

    def _ensure_collection(self, vector_size: int = None):
        size = vector_size or int(os.getenv("EMBED_DIM", "768"))
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection_name not in collection_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=size,
                    distance=Distance.COSINE
                )
            )

    def ensure_dimension(self, vector_size: int):
        """Recreate collection if existing vector size doesn't match.

        Called by the pipeline once it knows the embedder's real dimension.
        Prevents the silent-dimension-mismatch crash at insert time.
        """
        try:
            info = self.client.get_collection(self.collection_name)
            current = info.config.params.vectors.size
        except Exception:
            current = None

        if current == vector_size:
            return
        if current is not None:
            self.client.delete_collection(self.collection_name)
        self._ensure_collection(vector_size=vector_size)

    def _generate_id(self, text: str) -> str:
        return str(uuid.uuid4())

    def add_documents(self, chunks: List[str], vectors: List[List[float]]):
        with self._write_lock:
            # Globally-unique chunk_index so multi-ingest calls don't collide.
            base_offset = len(self.chunks)
            points = []
            for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk,
                        "chunk_index": base_offset + i,
                    }
                )
                points.append(point)

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

            self.chunks.extend(chunks)
            self._build_bm25_index(self.chunks)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Lowercase + strip punctuation so 'Document.' and 'document' match."""
        return re.findall(r"[a-z0-9]+", text.lower())

    def _build_bm25_index(self, chunks: List[str]):
        tokenized_chunks = [self._tokenize(chunk) for chunk in chunks]
        self.bm25_index = BM25Okapi(tokenized_chunks)

    def _rebuild_bm25_from_qdrant(self):
        """Rebuild BM25 index from chunks already stored in Qdrant."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            total_points = collection_info.points_count
            if total_points == 0:
                return

            # Scroll all points to get their text payloads
            all_chunks = []
            offset = None
            while True:
                results, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in results:
                    text = point.payload.get("text", "")
                    idx = point.payload.get("chunk_index", len(all_chunks))
                    all_chunks.append((idx, text))

                if next_offset is None:
                    break
                offset = next_offset

            # Sort by chunk_index to maintain order
            all_chunks.sort(key=lambda x: x[0])
            self.chunks = [text for _, text in all_chunks]
            self._build_bm25_index(self.chunks)
        except Exception:
            # Qdrant not available yet (e.g., during testing) — skip
            pass

    def dense_retrieval(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        k = top_k or self.top_k

        try:
            # qdrant-client >= 1.12
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=k,
                with_payload=True,
            )
            points = results.points
        except AttributeError:
            # qdrant-client < 1.12
            points = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=k,
                with_payload=True,
            )

        return [
            {
                "text": hit.payload["text"],
                "score": hit.score,
                "chunk_index": hit.payload.get("chunk_index"),
                "method": "dense"
            }
            for hit in points
        ]

    def sparse_retrieval(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25_index or not self.chunks:
            return []

        k = top_k or self.top_k
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            # All-stopword / all-punctuation queries have nothing to score against.
            return []

        scores = self.bm25_index.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:k]

        return [
            {
                "text": self.chunks[i],
                "score": float(scores[i]),
                "chunk_index": int(i),
                "method": "sparse"
            }
            for i in top_indices if i < len(self.chunks) and scores[i] > 0
        ]

    def hybrid_retrieval(
        self,
        query_vector: List[float],
        query: str,
        top_k: int = 5,
        rrf_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        rrf_k = rrf_k or self.rrf_k

        # Each list contributes 2*top_k candidates to the fusion.
        dense_results = self.dense_retrieval(query_vector, top_k=k * 2)
        sparse_results = self.sparse_retrieval(query, top_k=k * 2)

        # rrf_k is the RRF smoothing constant (default 60); top_k only limits how many
        # results are returned. The two must stay separate.
        combined = self._reciprocal_rank_fusion([dense_results, sparse_results], k=rrf_k)

        return combined[:k]

    @staticmethod
    def _reciprocal_rank_fusion(
        results_list: List[List[Dict]], 
        k: int = 60
    ) -> List[Dict[str, Any]]:
        doc_scores = {}
        
        for results in results_list:
            for rank, result in enumerate(results):
                doc_key = result["text"]
                if doc_key not in doc_scores:
                    doc_scores[doc_key] = {
                        "text": doc_key,
                        "chunk_index": result.get("chunk_index"),
                        "score": 0.0,
                        "methods": []
                    }
                
                score = 1.0 / (k + rank + 1)
                doc_scores[doc_key]["score"] += score
                doc_scores[doc_key]["methods"].append(result.get("method"))
        
        fused = list(doc_scores.values())
        fused.sort(key=lambda x: x["score"], reverse=True)
        
        return fused

    def retrieve(
        self,
        query_vector: List[float],
        query: str,
        mode: str = "hybrid",
        top_k: Optional[int] = None,
        rrf_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        if mode == "dense":
            return self.dense_retrieval(query_vector, top_k=k)
        elif mode == "sparse":
            return self.sparse_retrieval(query, top_k=k)
        else:
            return self.hybrid_retrieval(query_vector, query, top_k=k, rrf_k=rrf_k)
