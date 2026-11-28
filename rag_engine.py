"""Hybrid search engine: dense + BM25 retrieval, rule-based query expansion,
multi-query Reciprocal Rank Fusion, and cross-encoder re-ranking.

Heavy ML libraries (sentence-transformers) are imported inside __init__ so the
pure-logic helpers in this file can be unit-tested without downloading models.
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = {"what", "is", "the", "how", "to", "a", "an", "in", "for", "and", "or", "of", "on"}


def tokenize(text: str) -> List[str]:
    """One tokenizer shared by BM25 indexing, BM25 queries and query expansion."""
    return re.findall(r"\w+", text.lower())


class ChunkingUtility:
    """Word-based chunking with overlap."""

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

        words = text.split()
        if not words:
            return []

        step = chunk_size - overlap
        chunks: List[str] = []
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start:start + chunk_size]))
            if start + chunk_size >= len(words):
                break
        return chunks


class HybridSearchEngine:
    """
    Pipeline: rule-based query expansion -> (dense + BM25) per query
    -> RRF across all ranked lists -> cross-encoder re-rank.

    Index state (documents / embeddings / bm25) is replaced atomically on
    ingestion, so a search running concurrently sees a consistent snapshot.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        print(f"Loading embedding model: {model_name}...")
        self.encoder = SentenceTransformer(model_name)
        print(f"Loading cross-encoder reranker: {rerank_model}...")
        try:
            self.reranker: Optional[Any] = CrossEncoder(rerank_model)
        except Exception as e:  # noqa: BLE001 - any load failure -> degrade gracefully
            print(f"Warning: could not load cross-encoder ({e}); using fusion scores only.")
            self.reranker = None

        dim = self.encoder.get_sentence_embedding_dimension()
        self.documents: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.empty((0, dim), dtype=np.float32)  # L2-normalised
        self.bm25: Optional[BM25Okapi] = None

    # ------------------------------------------------------------------ ingestion
    def add_documents(
        self,
        docs: List[Dict[str, Any]],
        chunk: bool = True,
        chunk_size: int = 200,
        overlap: int = 30,
    ) -> Tuple[int, int]:
        """
        Upsert documents. Re-ingesting an existing `id` replaces its old chunks.
        Only NEW chunks are embedded; existing embeddings are reused.
        Returns (chunks_added, chunks_replaced). CPU-bound: call via asyncio.to_thread.
        """
        new_chunks: List[Dict[str, Any]] = []
        for doc in docs:
            text = (doc.get("text") or "").strip()
            if not text:
                continue
            doc_id = doc.get("id") or f"doc_{uuid.uuid4().hex[:8]}"
            title = doc.get("title", "Untitled")
            metadata = doc.get("metadata", {})

            pieces = ChunkingUtility.chunk_text(text, chunk_size, overlap) if chunk else [text]
            for idx, piece in enumerate(pieces):
                new_chunks.append({
                    "id": f"{doc_id}_c{idx}",
                    "parent_id": doc_id,
                    "title": f"{title} (Part {idx + 1})" if len(pieces) > 1 else title,
                    "text": piece,
                    "metadata": metadata,
                })

        if not new_chunks:
            return 0, 0

        # Upsert: drop old chunks that belong to a re-ingested parent document.
        replaced_parents = {c["parent_id"] for c in new_chunks}
        keep_idx = [i for i, d in enumerate(self.documents) if d["parent_id"] not in replaced_parents]
        replaced = len(self.documents) - len(keep_idx)

        kept_docs = [self.documents[i] for i in keep_idx]
        kept_emb = self.embeddings[keep_idx] if keep_idx else self.embeddings[:0]

        new_emb = self.encoder.encode(
            [c["text"] for c in new_chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        all_docs = kept_docs + new_chunks
        all_emb = np.vstack([kept_emb, new_emb])
        bm25 = BM25Okapi([tokenize(d["text"]) for d in all_docs])

        # Atomic swap (see class docstring).
        self.documents, self.embeddings, self.bm25 = all_docs, all_emb, bm25
        return len(new_chunks), replaced

    # ------------------------------------------------------------------ query expansion
    def rewrite_query(self, query: str) -> List[str]:
        """
        Rule-based query expansion (no LLM): the original query, a few hardcoded
        domain expansions for this demo corpus, and a stopword-stripped keyword query.
        """
        queries = [query]
        cleaned = query.strip().lower()

        if any(w in cleaned for w in ("latency", "speed", "performance")):
            queries.append("how to optimize speed performance response time TTFT latency")
        if any(w in cleaned for w in ("evaluate", "metrics", "faithfulness")):
            queries.append("faithfulness answer relevance context precision RAG evaluation")
        if any(w in cleaned for w in ("search", "hybrid", "bm25")):
            queries.append("BM25 vector search reciprocal rank fusion RRF hybrid retrieval")

        keywords = [w for w in tokenize(cleaned) if w not in STOPWORDS]
        if len(keywords) >= 2:
            queries.append(" ".join(keywords))

        return list(dict.fromkeys(queries))  # de-duplicate, keep order

    # ------------------------------------------------------------------ retrieval
    @staticmethod
    def _dense_search(
        encoder: Any, embeddings: np.ndarray, queries: List[str], top_k: int
    ) -> List[List[Tuple[int, float]]]:
        """Encode all queries in ONE batch; cosine == dot product (vectors are normalised)."""
        q = encoder.encode(queries, convert_to_numpy=True, normalize_embeddings=True)
        scores = q @ embeddings.T
        results = []
        for row in scores:
            top = np.argsort(-row)[:top_k]
            results.append([(int(i), float(row[i])) for i in top])
        return results

    @staticmethod
    def _sparse_search(bm25: Optional[BM25Okapi], query: str, top_k: int) -> List[Tuple[int, float]]:
        if bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = bm25.get_scores(tokens)
        # Zero-score docs matched nothing; don't let them earn RRF credit.
        ranked = [(i, float(s)) for i, s in enumerate(scores) if s > 0.0]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    @staticmethod
    def reciprocal_rank_fusion(rank_lists: List[List[Tuple[int, float]]], k: int = 60) -> List[Tuple[int, float]]:
        """Sum 1/(k+rank) for every ranked list a document appears in (RAG-Fusion aggregation)."""
        scores: Dict[int, float] = {}
        for rank_list in rank_lists:
            for rank, (doc_idx, _) in enumerate(rank_list):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    async def hybrid_retrieve(
        self, query: str, top_k: int = 5
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float], List[str]]:
        """Returns (documents, latency_breakdown_ms, rewritten_queries)."""
        # Snapshot index state so a concurrent ingestion can't give us mismatched arrays.
        documents, embeddings, bm25 = self.documents, self.embeddings, self.bm25

        t0 = time.perf_counter()
        rewritten = self.rewrite_query(query)
        t_rewrite = (time.perf_counter() - t0) * 1000

        if not documents:
            return [], {"query_rewriting_ms": round(t_rewrite, 2), "hybrid_retrieval_ms": 0.0,
                        "reranking_ms": 0.0, "total_retrieval_ms": round(t_rewrite, 2)}, rewritten

        pool_size = min(len(documents), max(top_k * 3, 20))

        # --- multi-query hybrid retrieval ---
        t1 = time.perf_counter()
        dense_lists = await asyncio.to_thread(
            self._dense_search, self.encoder, embeddings, rewritten, pool_size
        )
        sparse_lists = [self._sparse_search(bm25, q, pool_size) for q in rewritten]
        fused = self.reciprocal_rank_fusion(dense_lists + sparse_lists, k=60)[:pool_size]
        t_retrieval = (time.perf_counter() - t1) * 1000

        # --- cross-encoder re-ranking ---
        t2 = time.perf_counter()
        candidates = []
        for doc_idx, score in fused:
            doc = documents[doc_idx].copy()
            doc["initial_score"] = score
            candidates.append(doc)

        if self.reranker and candidates:
            pairs = [[query, d["text"]] for d in candidates]
            cross_scores = await asyncio.to_thread(self.reranker.predict, pairs)
            for d, s in zip(candidates, cross_scores):
                d["rerank_score"] = float(s)
        else:
            for d in candidates:
                d["rerank_score"] = d["initial_score"]
        candidates.sort(key=lambda d: d["rerank_score"], reverse=True)
        final_docs = candidates[:top_k]
        t_rerank = (time.perf_counter() - t2) * 1000

        latency = {
            "query_rewriting_ms": round(t_rewrite, 2),
            "hybrid_retrieval_ms": round(t_retrieval, 2),
            "reranking_ms": round(t_rerank, 2),
            "total_retrieval_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return final_docs, latency, rewritten
