"""Hybrid Retrieval Engine: FAISS (BGE) + BM25 + RRF (Top 15) + Cross-Encoder Reranker (Best 5)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import pickle
import re
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from backend.ingest import DATA_DIR, EMBEDDING_MODEL, tokenize_electronics

RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DOMAIN_STOPWORDS = {
    "what", "is", "are", "the", "a", "an", "of", "in", "for", "to", "how", "why", "when",
    "where", "which", "explain", "calculate", "find", "determine", "define", "between",
    "and", "or", "with", "from", "using", "does", "do", "can", "you", "tell", "me", "about",
}


class HybridRetriever:
    """Manages baseline vector search and improved hybrid + rerank retrieval."""

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.chunks: list[dict[str, Any]] = []
        self.index: faiss.Index | None = None
        self.bm25 = None
        self.embedder: TextEmbedding | None = None
        self.reranker: TextCrossEncoder | None = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        chunks_path = self.data_dir / "chunks.jsonl"
        index_path = self.data_dir / "faiss.index"
        bm25_path = self.data_dir / "bm25.pkl"
        if not (chunks_path.exists() and index_path.exists() and bm25_path.exists()):
            raise FileNotFoundError(
                "Index files not found in data/. Run `python -m backend.ingest` first."
            )

        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]

        self.index = faiss.read_index(str(index_path))
        with open(bm25_path, "rb") as f:
            bm25_data = pickle.load(f)
            self.bm25 = bm25_data["bm25"]

        self.embedder = TextEmbedding(model_name=EMBEDDING_MODEL)
        self.reranker = TextCrossEncoder(model_name=RERANK_MODEL)
        self._loaded = True

    def _embed_query(self, query: str) -> np.ndarray:
        assert self.embedder is not None
        vec = np.array(list(self.embedder.embed([BGE_QUERY_PREFIX + query])), dtype=np.float32)
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return vec / norm

    def vector_search(
        self, query: str, top_k: int = 5, doc_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Baseline vector-only retrieval using BGE embeddings + FAISS."""
        self.load()
        assert self.index is not None
        q_vec = self._embed_query(query)
        fetch_k = top_k * 4 if doc_filter else top_k
        scores, indices = self.index.search(q_vec, min(fetch_k, len(self.chunks)))

        results: list[dict[str, Any]] = []
        for rank_idx, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            if doc_filter and chunk["doc_id"] != doc_filter:
                continue
            item = dict(chunk)
            item["idx"] = int(idx)
            item["vector_score"] = round(float(score), 4)
            item["vector_rank"] = rank_idx
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def bm25_search(
        self, query: str, top_k: int = 20, doc_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Lexical BM25 retrieval with electronics-aware tokenization."""
        self.load()
        assert self.bm25 is not None
        q_tokens = tokenize_electronics(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            if scores[idx] <= 0:
                break
            chunk = self.chunks[int(idx)]
            if doc_filter and chunk["doc_id"] != doc_filter:
                continue
            item = dict(chunk)
            item["idx"] = int(idx)
            item["bm25_score"] = round(float(scores[idx]), 4)
            item["bm25_rank"] = len(results) + 1
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def hybrid_rerank(
        self,
        query: str,
        candidate_pool: int = 25,
        rrf_top_n: int = 15,
        final_top_k: int = 5,
        doc_filter: str | None = None,
    ) -> dict[str, Any]:
        """
        Improved pipeline:
        1. Vector search (top candidate_pool) + BM25 search (top candidate_pool)
        2. Reciprocal Rank Fusion (RRF) -> Top 15 candidates
        3. Cross-Encoder reranking on the Top 15 -> Best 5 passed to synthesizer
        """
        t0 = time.time()
        self.load()
        assert self.reranker is not None

        vec_hits = self.vector_search(query, top_k=candidate_pool, doc_filter=doc_filter)
        bm25_hits = self.bm25_search(query, top_k=candidate_pool, doc_filter=doc_filter)

        # Merge via Reciprocal Rank Fusion (k=60)
        k_rrf = 60.0
        merged: dict[int, dict[str, Any]] = {}

        for rank, item in enumerate(vec_hits, start=1):
            idx = item["idx"]
            merged[idx] = {
                **item,
                "vector_rank": rank,
                "vector_score": item["vector_score"],
                "bm25_rank": None,
                "bm25_score": 0.0,
                "rrf_score": 1.0 / (k_rrf + rank),
            }

        for rank, item in enumerate(bm25_hits, start=1):
            idx = item["idx"]
            if idx not in merged:
                merged[idx] = {
                    **item,
                    "vector_rank": None,
                    "vector_score": 0.0,
                    "bm25_rank": rank,
                    "bm25_score": item["bm25_score"],
                    "rrf_score": 1.0 / (k_rrf + rank),
                }
            else:
                merged[idx]["bm25_rank"] = rank
                merged[idx]["bm25_score"] = item["bm25_score"]
                merged[idx]["rrf_score"] += 1.0 / (k_rrf + rank)

        # Slight penalty for bare end-of-chapter exercise lists so explanations/examples win
        for idx, cand in merged.items():
            if cand.get("chunk_type") == "exercise":
                cand["rrf_score"] *= 0.72
            cand["rrf_score"] = round(cand["rrf_score"], 5)

        rrf_sorted = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)[:rrf_top_n]
        for rrf_pos, cand in enumerate(rrf_sorted, start=1):
            cand["rrf_rank"] = rrf_pos

        if not rrf_sorted:
            return {
                "top_5": [],
                "rrf_top_15": [],
                "has_evidence": False,
                "confidence": 0.0,
                "latency_ms": round((time.time() - t0) * 1000, 1),
            }

        # Cross-Encoder reranking on the Top 15 candidates
        docs_for_rerank = [f"{c['section']}: {c['text']}" for c in rrf_sorted]
        rerank_scores = list(self.reranker.rerank(query, docs_for_rerank))

        for cand, rr_score in zip(rrf_sorted, rerank_scores):
            raw_rr = float(rr_score)
            # Mild down-weight for bare exercises so instructional passages rank above question lists
            adj_rr = raw_rr - (1.8 if cand.get("chunk_type") == "exercise" else 0.0)
            cand["rerank_score"] = round(raw_rr, 4)
            cand["adjusted_rerank_score"] = round(adj_rr, 4)

        reranked = sorted(rrf_sorted, key=lambda x: x["adjusted_rerank_score"], reverse=True)
        for final_pos, cand in enumerate(reranked, start=1):
            cand["final_rank"] = final_pos
            cand["rank_delta"] = cand["rrf_rank"] - final_pos

        top_5 = reranked[:final_top_k]

        # Evidence Gate: detect out-of-domain / unsupported queries cleanly
        best_rr = max(c["rerank_score"] for c in top_5)
        best_vec = max((c["vector_score"] for c in rrf_sorted), default=0.0)
        query_terms = [
            t for t in tokenize_electronics(query) if t not in DOMAIN_STOPWORDS and len(t) > 2
        ]
        top_text = " ".join(c["text"].lower() + " " + c["section"].lower() for c in top_5)
        overlap_ratio = (
            sum(1 for t in query_terms if t in top_text) / max(len(query_terms), 1)
            if query_terms
            else 0.0
        )

        # MS-MARCO MiniLM logits typically > -3.5 for relevant passages, < -5.5 for unrelated
        has_evidence = (best_rr > -4.0) or (best_rr > -5.5 and overlap_ratio >= 0.45 and best_vec >= 0.58)

        # Map best_rr (-6 to +6) to 0..100 confidence
        confidence = round(float(np.clip((best_rr + 6.0) / 12.0 * 100.0, 5.0, 99.0)), 1)
        if not has_evidence:
            confidence = round(min(confidence, 18.0), 1)

        return {
            "top_5": top_5,
            "rrf_top_15": rrf_sorted,
            "has_evidence": has_evidence,
            "confidence": confidence,
            "best_rerank_score": round(best_rr, 3),
            "best_vector_score": round(best_vec, 3),
            "overlap_ratio": round(overlap_ratio, 2),
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }
