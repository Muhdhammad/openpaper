import logging
import math
import time
from itertools import zip_longest
from typing import Optional

from qdrant_client import models
import requests

from src.core.config import CONFIG
from src.indexing.embedding import Embedding, SparseEmbedding
from src.retrieval.guardrails import require_document_scope
from src.retrieval.vectordb import QdrantVDB


logger = logging.getLogger(__name__)
_QDRANT_TIMEOUT_SECONDS = 5
_JINA_TIMEOUT_SECONDS = 3


class RetrievalError(Exception):
    """Raised when retrieval fails."""


class Retriever:
    """Run dense or hybrid search and optional reranking within trusted scope."""

    def __init__(self, vectordb, dense_embed, sparse_embed):
        self.vectordb = vectordb
        self.dense_embed = dense_embed
        self.sparse_embed = sparse_embed

    @staticmethod
    def _scope_filter(document_ids, paper_filter):
        conditions = []
        if document_ids is not None:
            conditions.append(models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids)))
        if paper_filter:
            conditions.append(models.FieldCondition(key="file_name", match=models.MatchValue(value=paper_filter)))
        return models.Filter(must=conditions) if conditions else None

    def _vector_query(self, dense, sparse, search_filter, limit):
        if sparse is not None:
            return models.QueryRequest(
                prefetch=[models.Prefetch(query=vector, using=name, filter=search_filter, limit=limit * 2)
                          for vector, name in ((dense, self.vectordb.dense_vector_name), (sparse, self.vectordb.sparse_vector_name))],
                query=models.FusionQuery(fusion=models.Fusion.RRF), filter=search_filter, limit=limit, with_payload=True,
            )
        return models.QueryRequest(
            query=dense, using=self.vectordb.dense_vector_name, filter=search_filter, limit=limit, with_payload=True,
            params=models.SearchParams(quantization=models.QuantizationSearchParams(ignore=True, rescore=True, oversampling=2.0)),
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_filter: Optional[str] = None,
        use_hybrid_search: bool = False,
        reranking: bool = False,
        document_ids: Optional[list[str]] = None,
    ):
        """Search the authorized document IDs supplied by the caller.

        None permits unrestricted search for trusted callers. An empty list
        returns immediately, before embedding or searching.
        """
        if document_ids == []:
            return [], 0.0

        started = time.perf_counter()
        stage = "document filter"
        try:
            search_filter = self._scope_filter(document_ids, paper_filter)
            stage = "dense embedding"
            dense_vector = self.dense_embed.embed_text(query)
            sparse_vector = None
            if use_hybrid_search:
                stage = "sparse embedding"
                sparse_vector = self.sparse_embed.embed_text(query)
            stage = "hybrid Qdrant search" if use_hybrid_search else "dense Qdrant search"
            request = self._vector_query(dense_vector, sparse_vector, search_filter, top_k)
            results = self.vectordb.query_points(
                collection_name=self.vectordb.collection_name, prefetch=request.prefetch, query=request.query,
                using=request.using, limit=request.limit, query_filter=request.filter, search_params=request.params,
                timeout=_QDRANT_TIMEOUT_SECONDS,
            ).points
        except Exception as exc:
            raise RetrievalError(f"Retrieval failed during {stage} ({type(exc).__name__})") from exc

        require_document_scope(((point.payload or {}).get("document_id") for point in results), document_ids)
        results = self._rerank(query, results, reranking)
        return results, time.perf_counter() - started

    def _rerank(self, query, results, reranking, top_n=5):
        if reranking and results and (CONFIG.JINA_API or "").strip():
            try:
                return self.rerank_with_jina(query=query, results=results, top_n=top_n)
            except Exception as exc:
                logger.warning("Jina reranking failed (%s). Using Qdrant rankings.", type(exc).__name__)
        return results

    def search_by_document(self, query, document_ids, *, top_k, paper_filter=None, use_hybrid_search=False,
                           reranking=False, preferred_sections=()):
        """Embed once and run independent ranked searches for each selected paper."""
        if not document_ids:
            return {}
        stage = "dense embedding"
        try:
            dense = self.dense_embed.embed_text(query)
            sparse = None
            if use_hybrid_search:
                stage = "sparse embedding"
                sparse = self.sparse_embed.embed_text(query)
            stage = "per-paper Qdrant search"
            requests_ = [self._vector_query(dense, sparse, self._scope_filter([document_id], paper_filter), top_k * 2)
                         for document_id in document_ids]
            responses = self.vectordb.query_batch_points(collection_name=self.vectordb.collection_name,
                                                        requests=requests_, timeout=_QDRANT_TIMEOUT_SECONDS)
            if len(responses) != len(document_ids):
                raise ValueError("Unexpected number of per-paper results")
        except Exception as exc:
            raise RetrievalError(f"Retrieval failed during {stage} ({type(exc).__name__})") from exc
        grouped = {document_id: response.points for document_id, response in zip(document_ids, responses)}
        for document_id, points in grouped.items():
            require_document_scope(((point.payload or {}).get("document_id") for point in points), [document_id])

        # Interleave the rerank candidates so each paper contributes before any contributes a second chunk.
        candidates = [point for row in zip_longest(*grouped.values()) for point in row if point is not None][:30]
        ranked = self._rerank(query, candidates, reranking, top_n=len(candidates))
        if ranked is not candidates:
            by_rank = {point.id: rank for rank, point in enumerate(ranked)}
            grouped = {key: sorted(points, key=lambda point: by_rank.get(point.id, len(ranked)))
                       for key, points in grouped.items()}
        for document_id, points in grouped.items():
            if preferred_sections:
                # Reserve a slot for a relevant section when ordinary relevance ranked it just below the cutoff.
                preferred = next((point for point in points if any(term in str(point.payload.get("section") or point.payload.get("section_path") or "").casefold()
                                                                  for term in preferred_sections)), None)
                if preferred is not None and preferred not in points[:top_k]:
                    points = [*points[:top_k - 1], preferred]
            grouped[document_id] = points[:top_k]
        return grouped

    def abstract_chunks(self, document_ids):
        """Read section-labeled chunks from authorized papers without global ranking."""
        if not document_ids:
            return []
        labels = models.MatchAny(any=["Abstract", "ABSTRACT", "abstract"])
        abstract_filter = models.Filter(
            must=[models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids))],
            should=[models.FieldCondition(key=key, match=labels) for key in ("section_path", "section")],
        )
        try:
            points, _ = self.vectordb.client.scroll(
                collection_name=self.vectordb.collection_name, scroll_filter=abstract_filter,
                limit=min(256, len(document_ids) * 8), with_payload=True, with_vectors=False,
                timeout=_QDRANT_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise RetrievalError(f"Retrieval failed during abstract lookup ({type(exc).__name__})") from exc
        require_document_scope(((point.payload or {}).get("document_id") for point in points), document_ids)
        return sorted((point.payload or {} for point in points), key=lambda payload: payload.get("chunk_index") or 0)

    def rerank_with_jina(self, query: str, results: list, top_n: int = 5) -> list:
        """Validate Jina's ranking before adding scores to the returned points."""
        if not results:
            raise ValueError("No retrieved documents found")
        api_key = (CONFIG.JINA_API or "").strip()
        if not api_key:
            raise ValueError("A Jina API key is required for reranking")

        response = requests.post(
            url="https://api.jina.ai/v1/rerank",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            json={
                "model": "jina-reranker-v3",
                "query": query,
                "top_n": top_n,
                "documents": [point.payload["text"] for point in results],
            },
            timeout=_JINA_TIMEOUT_SECONDS,
        )
        if response.status_code != 200:
            raise ValueError(f"Jina reranking failed (HTTP {response.status_code})")

        body = response.json()
        ranking = body.get("results") if isinstance(body, dict) else None
        if not isinstance(ranking, list) or not ranking or len(ranking) > min(top_n, len(results)):
            raise ValueError("Jina returned an invalid result list")

        ranked_points = []
        seen_indices = set()
        for item in ranking:
            if not isinstance(item, dict):
                raise ValueError("Jina returned an invalid result entry")
            index, score = item.get("index"), item.get("relevance_score")
            if type(index) is not int or not 0 <= index < len(results) or index in seen_indices:
                raise ValueError("Jina returned an invalid result index")
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Jina returned an invalid relevance score")
            seen_indices.add(index)
            ranked_points.append((results[index], score))

        for point, score in ranked_points:
            point.payload["jina_score"] = score
        return [point for point, _ in ranked_points]


if __name__ == "__main__":
    query = "What BLEU score did the Transformer achieve on the WMT 2014 English-to-German translation task?"
    dense_embed = Embedding()
    sparse_embed = SparseEmbedding()
    qdrantvdb = QdrantVDB(collection_name="research-papers-arxiv")
    ret = Retriever(vectordb=qdrantvdb, dense_embed=dense_embed, sparse_embed=sparse_embed)
    res, latency = ret.search(query=query, top_k=10, use_hybrid_search=True, reranking=True)
    print(res)
    print(latency)
