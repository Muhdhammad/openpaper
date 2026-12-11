"""Prove access filtering happens before candidate fusion without altering ranking."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from qdrant_client import QdrantClient, models
import requests

from src.core.config import CONFIG
from src.retrieval.rag_engine import RAG
from src.retrieval.retriever import RetrievalError, Retriever
from src.retrieval.vectordb import QdrantVDB


class ScopedRetrievalTests(unittest.TestCase):
    """Use real local Qdrant so post-filter-only implementations fail this suite."""

    def setUp(self):
        self.index = QdrantVDB.__new__(QdrantVDB)
        self.index.client = QdrantClient(":memory:")
        self.index.collection_name = "scope-test"
        self.index.vector_dim = 2
        self.index.dense_vector_name, self.index.sparse_vector_name = "dense", "sparse"
        self.index.create_collection()
        self.addCleanup(self.index.client.close)
        self.dense, self.sparse = Mock(), Mock()
        self.dense.embed_text.return_value = [1.0, 0.0]
        self.sparse.embed_text.return_value = models.SparseVector(indices=[1], values=[1.0])
        self.retriever = Retriever(self.index, self.dense, self.sparse)
        self.enterContext(patch.object(CONFIG, "JINA_API", "fixture-key"))

    def insert(self, document_id, dense, weight, count):
        for _ in range(count):
            self.index.client.upsert(self.index.collection_name, [models.PointStruct(
                id=str(uuid4()), vector={"dense": dense, "sparse": models.SparseVector(indices=[1], values=[weight])},
                payload={"document_id": document_id, "file_name": "same.pdf", "text": document_id},
            )])

    def test_foreign_high_scoring_points_cannot_starve_authorized_prefetch(self):
        self.insert("foreign", [1.0, 0.0], 100.0, 20)
        self.insert("allowed", [0.5, 0.5], 1.0, 2)
        result, _ = self.retriever.search("question", top_k=2, use_hybrid_search=True, document_ids=["allowed"])
        self.assertEqual(len(result), 2)
        self.assertTrue(all(point.payload["document_id"] == "allowed" for point in result))

    def test_separate_paper_searches_share_one_embedding_and_preserve_each_papers_hits(self):
        self.insert("foreign", [1.0, 0.0], 100.0, 20)
        self.insert("first", [1.0, 0.0], 8.0, 6)
        self.insert("second", [0.5, 0.5], 1.0, 2)
        self.insert("third", [0.0, 1.0], 0.5, 1)
        document_ids = ["first", "second", "third", "empty"]

        with patch.object(self.retriever, "rerank_with_jina", side_effect=lambda query, results, top_n: results[:1]) as rerank:
            grouped = self.retriever.search_by_document("Compare methods", document_ids, top_k=2,
                                                       use_hybrid_search=True, reranking=True)

        self.dense.embed_text.assert_called_once_with("Compare methods")
        self.sparse.embed_text.assert_called_once_with("Compare methods")
        rerank.assert_called_once()
        self.assertEqual(list(grouped), document_ids)
        self.assertEqual([len(points) for points in grouped.values()], [2, 2, 1, 0])
        for document_id, points in grouped.items():
            self.assertTrue(all(point.payload["document_id"] == document_id for point in points))

    def test_identical_scope_keeps_dense_and_rrf_order_and_scores(self):
        self.insert("allowed", [0.8, 0.2], 2.0, 1)
        self.insert("allowed", [0.6, 0.4], 1.0, 1)
        for hybrid in (True, False):
            with self.subTest(hybrid=hybrid):
                baseline, _ = self.retriever.search("question", top_k=2, use_hybrid_search=hybrid)
                scoped, _ = self.retriever.search("question", top_k=2, use_hybrid_search=hybrid, document_ids=["allowed"])
                self.assertEqual([(p.id, p.score) for p in baseline], [(p.id, p.score) for p in scoped])

    def test_reranker_failure_preserves_scoped_order_and_scores(self):
        self.insert("foreign", [1.0, 0.0], 100.0, 1)
        self.insert("allowed", [0.8, 0.2], 2.0, 1)
        self.insert("allowed", [0.6, 0.4], 1.0, 1)
        options = {"top_k": 2, "use_hybrid_search": True, "document_ids": ["allowed"]}
        query = "private question"
        baseline, _ = self.retriever.search(query, **options)
        with (
            patch("src.retrieval.retriever.requests.post", side_effect=requests.Timeout(query)) as post,
            self.assertLogs("src.retrieval.retriever", level="WARNING") as logs,
        ):
            result, _ = self.retriever.search(query, reranking=True, **options)
        request = post.call_args.kwargs
        self.assertEqual(request["json"]["top_n"], 5)
        self.assertEqual(request["json"]["documents"], ["allowed", "allowed"])
        self.assertEqual(request["timeout"], 3)
        self.assertIn("Jina reranking failed (Timeout)", logs.output[0])
        self.assertNotIn(query, logs.output[0])
        self.assertEqual([(p.id, p.score) for p in result], [(p.id, p.score) for p in baseline])

    def test_reranker_skips_empty_hits_and_missing_key(self):
        self.insert("allowed", [1.0, 0.0], 1.0, 1)
        with patch("src.retrieval.retriever.requests.post") as post:
            points, _ = self.retriever.search("question", document_ids=["other"], reranking=True)
            self.assertEqual(points, [])
            for key in (None, "   "):
                with self.subTest(key=key), patch.object(CONFIG, "JINA_API", key):
                    points, _ = self.retriever.search("question", document_ids=["allowed"], reranking=True)
                    self.assertEqual(len(points), 1)
                    self.assertNotIn("jina_score", points[0].payload)
        post.assert_not_called()

    def test_invalid_jina_responses_leave_original_points_untouched(self):
        self.insert("allowed", [1.0, 0.0], 2.0, 1)
        self.insert("allowed", [0.6, 0.4], 1.0, 1)
        baseline, _ = self.retriever.search("question", top_k=2)
        valid = {"index": 0, "relevance_score": 0.9}
        invalid_rankings = [
            [],
            {"index": 0, "relevance_score": 0.9},
            [valid, valid],
            [valid, {"index": -1, "relevance_score": 0.8}],
            [valid, {"index": 2, "relevance_score": 0.8}],
            [valid, {"index": True, "relevance_score": 0.8}],
            [valid, {"index": 1, "relevance_score": "0.8"}],
            [valid, {"index": 1, "relevance_score": float("nan")}],
        ]
        with (
            patch.object(self.index, "query_points", return_value=SimpleNamespace(points=baseline)),
            patch("src.retrieval.retriever.requests.post") as post,
        ):
            post.return_value.status_code = 200
            for ranking in invalid_rankings:
                with self.subTest(ranking=ranking), self.assertLogs("src.retrieval.retriever", level="WARNING"):
                    post.return_value.json.return_value = {"results": ranking}
                    points, _ = self.retriever.search("question", top_k=2, reranking=True)
                    self.assertIs(points, baseline)
                    self.assertTrue(all("jina_score" not in point.payload for point in baseline))

            post.return_value.json.return_value = {
                "results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.8}],
            }
            points, _ = self.retriever.search("question", top_k=2, reranking=True)
            self.assertEqual([point.id for point in points], [baseline[1].id, baseline[0].id])
            self.assertEqual([point.payload["jina_score"] for point in points], [0.9, 0.8])

    def test_search_sets_qdrant_timeouts_and_keeps_the_error_cause(self):
        query = "private question"
        failure = TimeoutError(query)
        for hybrid, stage in ((False, "dense"), (True, "hybrid")):
            with self.subTest(hybrid=hybrid):
                with (
                    patch.object(self.index, "query_points", side_effect=failure) as search,
                    self.assertRaisesRegex(RetrievalError, f"{stage} Qdrant search") as error,
                ):
                    self.retriever.search(query, use_hybrid_search=hybrid)
                self.assertEqual(search.call_args.kwargs["timeout"], 5)
                self.assertIs(error.exception.__cause__, failure)
                self.assertNotIn(query, str(error.exception))

    def test_empty_scope_does_not_embed_retrieve_or_call_a_model(self):
        points, _ = self.retriever.search("question", document_ids=[])
        self.assertEqual(points, [])
        self.dense.embed_text.assert_not_called()
        rag = RAG.__new__(RAG)
        rag.llm = Mock()
        result = rag.generate_response("question", document_ids=[], chat_history=[{"role": "user", "content": "previous"}])
        self.assertEqual(result["sources"], [])
        rag.llm.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
