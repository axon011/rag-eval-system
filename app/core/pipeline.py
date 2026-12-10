import os
import threading
from typing import List, Dict, Any, Optional
from .embedder import Embedder
from .retriever import Retriever
from .generator import Generator, detect_provider_from_key
from . import tracing


class RAGPipeline:
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        retriever: Optional[Retriever] = None,
        generator: Optional[Generator] = None,
        retrieval_mode: Optional[str] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        max_chunks: int = 5
    ):
        self.embedder = embedder or Embedder()
        self.retriever = retriever or Retriever.get_instance()
        self.generator = generator or Generator()

        # Align Qdrant collection dimension to the embedder so mismatched
        # EMBED_DIM env vars don't silently corrupt inserts.
        try:
            self.retriever.ensure_dimension(self.embedder.get_dimension())
        except Exception:
            # Retriever may be a mock in tests; safe to skip.
            pass
        self.retrieval_mode = retrieval_mode or os.getenv("RETRIEVAL_MODE", "hybrid")
        # Fall back to env-driven defaults so a caller that passes nothing
        # still uses LLM_PROVIDER / LLM_MODEL / LLM_API_KEY instead of
        # silently forcing Ollama.
        self.model = model or os.getenv("LLM_MODEL", "llama3.2")
        self.provider = provider or os.getenv("LLM_PROVIDER", "ollama")
        self.api_key = api_key or os.getenv("LLM_API_KEY")
        # Auto-detect the provider from the API key prefix so tracing metadata
        # and the generate() call below use the same resolved provider.
        self.provider = detect_provider_from_key(self.api_key, default=self.provider)
        self.max_chunks = max_chunks

    def ingest_documents(self, chunks: List[str]) -> Dict[str, Any]:
        vectors = self.embedder.embed_documents(chunks)
        self.retriever.add_documents(chunks, vectors)
        
        return {
            "status": "success",
            "chunks_indexed": len(chunks),
            "embed_model": self.embedder.get_model_name()
        }

    def effective_settings(
        self,
        rewrite_query: bool = False,
        retrieval_mode: Optional[str] = None,
        max_chunks: Optional[int] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Everything that changes the answer for a given question.

        Per-request values win over the process defaults. The same dict drives
        query() and the query-cache key, so the two cannot drift apart. The API
        key itself is left out; only the provider it resolves to matters.
        """
        key = api_key or self.api_key
        return {
            "retrieval_mode": retrieval_mode or self.retrieval_mode,
            "max_chunks": max_chunks or self.max_chunks,
            "model": model or self.model,
            "provider": detect_provider_from_key(key, default=provider or self.provider),
            "rewrite_query": bool(rewrite_query),
            "rrf_k": getattr(self.retriever, "rrf_k", None),
            "embed_model": self.embedder.get_model_name(),
        }

    def query(
        self,
        question: str,
        rewrite_query: bool = False,
        retrieval_mode: Optional[str] = None,
        max_chunks: Optional[int] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = self.effective_settings(rewrite_query, retrieval_mode, max_chunks, model, provider, api_key)
        mode, top_k, model, provider = cfg["retrieval_mode"], cfg["max_chunks"], cfg["model"], cfg["provider"]
        api_key = api_key or self.api_key

        original_question = question

        # Root observation. Every stage below nests inside it automatically —
        # nesting follows Python scope, no parent IDs are threaded through.
        with tracing.observe(
            as_type="span",
            name="rag-query",
            input={"question": original_question},
            metadata={
                "retrieval_mode": mode,
                "llm_model": model,
                "provider": provider,
                "top_k": top_k,
            },
        ) as root:

            # Query rewriting is itself an LLM call, so type it as a generation
            # rather than a plain span — otherwise its tokens go uncounted.
            if rewrite_query:
                with tracing.observe(
                    as_type="generation",
                    name="query-rewrite",
                    model=model,
                    input=question,
                ) as rw:
                    question = self.generator.rewrite_query(question)
                    rw.update(output=question)

            with tracing.observe(
                as_type="span", name="embed-query", input={"text": question}
            ) as emb:
                query_vector = self.embedder.embed_query(question)
                emb.update(output={"dim": len(query_vector)})

            # "retriever" is a first-class observation type in v4 and is the
            # correct one for RAG lookups.
            with tracing.observe(
                as_type="retriever",
                name=f"retrieve-{mode}",
                input={"query": question, "top_k": top_k},
            ) as ret:
                retrieved_docs = self.retriever.retrieve(
                    query_vector=query_vector,
                    query=question,
                    mode=mode,
                    top_k=top_k
                )
                ret.update(output={
                    "hits": len(retrieved_docs),
                    "scores": [d.get("score") for d in retrieved_docs],
                    "methods": [d.get("methods", []) for d in retrieved_docs],
                })

            with tracing.observe(
                as_type="generation",
                name="generate-answer",
                model=model,
                input={"question": original_question, "n_contexts": len(retrieved_docs)},
            ) as gen:
                answer = self.generator.generate(
                    original_question,
                    retrieved_docs,
                    model=model,
                    provider=provider,
                    api_key=api_key
                )
                gen.update(output=answer)

            root.update(output={"answer": answer, "retrieved_chunks": len(retrieved_docs)})

        # Full chunk text: evaluation scores these sources, so they must not be cut.
        # The UI shortens them for display.
        sources = [
            {
                "text": doc["text"],
                "score": doc["score"],
                "methods": doc.get("methods", []),
                "chunk_index": doc.get("chunk_index"),
            }
            for doc in retrieved_docs
        ]
        
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": len(retrieved_docs),
            "retrieval_mode": mode,
            "rewritten_query": question if rewrite_query else None
        }

    def get_config(self) -> Dict[str, Any]:
        return {
            "embed_model": self.embedder.get_model_name(),
            "llm_model": self.generator.get_model_name(),
            "retrieval_mode": self.retrieval_mode,
            "top_k": self.retriever.top_k
        }


_shared: Optional[RAGPipeline] = None
_shared_lock = threading.Lock()


# shortcut: one pipeline (and one in-memory BM25 index) per process. upgrade: once the API runs more than one worker, move BM25 to a shared index such as Qdrant sparse vectors.
def get_pipeline() -> RAGPipeline:
    """One pipeline per process: the embedding model and LLM client load once.

    Per-request settings (model, provider, retrieval mode, top k) are passed to
    query() instead of building a new pipeline for each request.
    """
    global _shared
    if _shared is None:
        with _shared_lock:
            if _shared is None:
                _shared = RAGPipeline()
    return _shared
