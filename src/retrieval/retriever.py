import logging
import math
import time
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
            conditions = []
            if document_ids is not None:
                conditions.append(models.FieldCondition(
                    key="document_id", match=models.MatchAny(any=document_ids),
                ))
            if paper_filter:
                conditions.append(models.FieldCondition(
                    key="file_name", match=models.MatchValue(value=paper_filter),
                ))
            search_filter = models.Filter(must=conditions) if conditions else None

            stage = "dense embedding"
            dense_vector = self.dense_embed.embed_text(query)
            if use_hybrid_search:
                stage = "sparse embedding"
                sparse_vector = self.sparse_embed.embed_text(query)

                stage = "hybrid Qdrant search"
                results = self.vectordb.query_points(
                    collection_name=self.vectordb.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=dense_vector,
                            using=self.vectordb.dense_vector_name,
                            filter=search_filter,
                            limit=top_k * 2,
                        ),
                        models.Prefetch(
                            query=sparse_vector,
                            using=self.vectordb.sparse_vector_name,
                            filter=search_filter,
                            limit=top_k * 2,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    query_filter=search_filter,
                    timeout=_QDRANT_TIMEOUT_SECONDS,
                ).points
            else:
                stage = "dense Qdrant search"
                results = self.vectordb.query_points(
                    collection_name=self.vectordb.collection_name,
                    query=dense_vector,
                    using=self.vectordb.dense_vector_name,
                    limit=top_k,
                    query_filter=search_filter,
                    search_params=models.SearchParams(
                        quantization=models.QuantizationSearchParams(
                            ignore=True,
                            rescore=True,
                            oversampling=2.0,
                        ),
                    ),
                    timeout=_QDRANT_TIMEOUT_SECONDS,
                ).points
        except Exception as exc:
            raise RetrievalError(f"Retrieval failed during {stage} ({type(exc).__name__})") from exc

        require_document_scope(((point.payload or {}).get("document_id") for point in results), document_ids)
        if reranking and results and (CONFIG.JINA_API or "").strip():
            try:
                results = self.rerank_with_jina(query=query, results=results)
            except Exception as exc:
                logger.warning("Jina reranking failed (%s). Using Qdrant rankings.", type(exc).__name__)

        return results, time.perf_counter() - started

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
