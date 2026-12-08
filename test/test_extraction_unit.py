"""Offline contracts for parser selection, TEI conversion and index compatibility."""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from src.indexing.chunking import ResearchPaperChunker
from src.core.config import CONFIG
from src.processing.extraction import extraction_profile, extract_pdf, ingestion_profile, load_extracted_pdf
from src.processing.grobid import GrobidClient, GrobidError, tei_to_document
from src.indexing.ingestion import ingest_pdf_to_qdrant
from src.retrieval.retriever import Retriever
from src.retrieval.vectordb import QdrantVDB

TEI = (Path(__file__).parent / "fixtures" / "grobid_sample.tei.xml").read_bytes()


def make_pdf(path: Path, text: str = "A scientific paper with enough embedded text to test digital PDF extraction reliably.") -> None:
    """Write a valid one-page PDF without optional rendering/test dependencies."""
    stream = f"BT /F1 12 Tf 20 700 Td ({text}) Tj ET".encode("ascii") if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    pdf, offsets = b"%PDF-1.4\n", []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += str(number).encode() + b" 0 obj\n" + obj + b"\nendobj\n"
    start = len(pdf)
    pdf += b"xref\n0 6\n0000000000 65535 f \n"
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    path.write_bytes(pdf)


def local_tokenizer():
    """Use a real tokenizer implementation with a tiny offline test vocabulary."""
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]")


class _Dense:
    """Deterministic test vectors; no inference provider is contacted."""

    def embed_batch(self, texts):
        return [[1.0, 0.5] for _ in texts]

    def embed_text(self, text):
        return [1.0, 0.5]


class _Sparse:
    """Supply valid sparse vectors for the real local Qdrant fusion path."""

    def embed_batch(self, texts):
        return [self.embed_text(text) for text in texts]

    def embed_text(self, text):
        return models.SparseVector(indices=[1], values=[1.0])


def local_index() -> QdrantVDB:
    """Build the production index adapter against an isolated in-memory Qdrant."""
    index = QdrantVDB.__new__(QdrantVDB)
    index.collection_name = "openpaper-test"
    index.vector_dim = 2
    index.dense_vector_name, index.sparse_vector_name = "dense", "sparse"
    index.client = QdrantClient(":memory:")
    index.create_collection()
    return index


class GrobidConversionTests(unittest.TestCase):
    """Check source content and provenance without relying on a live Grobid server."""

    def test_sections_tables_captions_equations_and_coordinates(self):
        document, warnings = tei_to_document(TEI, "paper", [(612, 792), (612, 792)])
        markdown = document.export_to_markdown()
        self.assertIn("91%", markdown)
        self.assertIn("score = correct / total", markdown)
        self.assertIn("evidence [1] and", markdown)
        self.assertEqual(markdown.count("Evidence for agents"), 1)
        self.assertEqual(len(document.tables), 1)
        self.assertEqual(len(document.pictures), 1)
        self.assertEqual(warnings, [])
        paragraph = next(item for item in document.texts if "bounded retries" in item.text)
        self.assertEqual([p.page_no for p in paragraph.prov], [1, 2])
        self.assertEqual(paragraph.prov[0].bbox.as_tuple(), (20, 125, 220, 165))

    def test_real_chunker_preserves_contract_and_bounds_long_paragraphs(self):
        long_tei = TEI.replace(b"The planner uses evidence", b"planning evidence " * 100 + b"The planner uses evidence")
        document, _ = tei_to_document(long_tei, "paper", [(612, 792), (612, 792)])
        with patch("src.indexing.chunking.AutoTokenizer.from_pretrained", return_value=local_tokenizer()):
            chunker = ResearchPaperChunker(max_tokens=64)
            chunks = chunker.create_chunks(document, "source-hash", "paper.pdf")
            repeated = chunker.create_chunks(document, "source-hash", "paper.pdf")
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.metadata["chunk_tokens"] <= 64 for c in chunks))
        self.assertEqual([c.metadata["id"] for c in chunks], [c.metadata["id"] for c in repeated])
        self.assertTrue(any("Methods" in c.metadata["section_path"] for c in chunks))
        self.assertTrue(any(c.metadata["element_type"] == "table" for c in chunks))
        # The existing chunker can merge equations with a neighboring table;
        # element_type then follows its existing table-first classification.
        self.assertTrue(any("formula" in c.metadata["element_labels"] for c in chunks))
        self.assertTrue(any("score = correct / total" in c.page_content for c in chunks))
        self.assertTrue(all(c.metadata["total_chunks"] == len(chunks) for c in chunks))

    def test_missing_or_invalid_coordinates_are_not_fabricated(self):
        bad = TEI.replace(b'coords="1,20,125,200,40;2,20,30,200,20"', b'coords="99,20,20,10,10;1,nan,20,10,10"')
        document, _ = tei_to_document(bad, "paper", [(612, 792)])
        paragraph = next(item for item in document.texts if "bounded retries" in item.text)
        self.assertEqual(paragraph.prov, [])

    def test_unsupported_table_grid_is_explicit_and_text_is_retained(self):
        document, warnings = tei_to_document(TEI.replace(b"<cell>Method", b'<cell cols="2">Method'), "paper", [(612, 792)])
        self.assertTrue(warnings)
        self.assertEqual(len(document.tables), 0)
        self.assertIn("91%", document.export_to_markdown())

    def test_xml_entities_malformed_xml_and_non_tei_are_rejected(self):
        attacks = [b'<!DOCTYPE TEI [<!ENTITY x SYSTEM "file:///secret">]><TEI>&x;</TEI>', b"<TEI", b"<html>error</html>"]
        for value in attacks:
            with self.subTest(value=value), self.assertRaises(GrobidError):
                tei_to_document(value, "paper", [])

    def test_title_only_response_is_not_searchable_evidence(self):
        with self.assertRaisesRegex(GrobidError, "no searchable body"):
            tei_to_document(b'<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc><titleStmt><title>Only title</title></titleStmt></fileDesc></teiHeader></TEI>', "paper", [])


class GrobidRequestTests(unittest.TestCase):
    """Verify the multipart contract, timeouts and service failure behavior."""

    def test_bounded_request_disables_consolidation_and_redirects(self):
        with TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "paper.pdf"
            make_pdf(pdf)
            session = MagicMock()
            response = session.post.return_value.__enter__.return_value
            response.status_code, response.iter_content.return_value = 200, [TEI]
            self.assertEqual(GrobidClient(session).extract(pdf), TEI)
            kwargs = session.post.call_args.kwargs
            self.assertIn(("consolidateHeader", "0"), kwargs["data"])
            self.assertIn(("consolidateCitations", "0"), kwargs["data"])
            self.assertFalse(kwargs["allow_redirects"])
            self.assertEqual(kwargs["timeout"], (CONFIG.GROBID_CONNECT_TIMEOUT, CONFIG.GROBID_TIMEOUT))
            self.assertFalse(session.close.called)

    def test_204_busy_and_oversize_responses_do_not_become_documents(self):
        with TemporaryDirectory() as temporary:
            pdf = Path(temporary) / "paper.pdf"
            make_pdf(pdf)
            for status, blocks in [(204, []), (503, []), (200, [b"x" * (1024 * 1024 + 1)])]:
                with self.subTest(status=status), patch.object(CONFIG, "GROBID_MAX_TEI_MB", 1):
                    session = MagicMock()
                    response = session.post.return_value.__enter__.return_value
                    response.status_code, response.iter_content.return_value = status, blocks
                    with self.assertRaises(GrobidError):
                        GrobidClient(session).extract(pdf)


class ExtractionIntegrationTests(unittest.TestCase):
    """Exercise the existing chunker, index verification and hybrid retrieval."""

    def test_mixed_or_legacy_payloads_are_not_verified_as_matching(self):
        index = local_index()
        ids = ["00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"]
        try:
            index.upload([{
                "id": point_id, "dense_vector": [1.0, 0.5],
                "sparse_vector": models.SparseVector(indices=[1], values=[1.0]),
                "payload": {"document_id": "paper", "total_chunks": 2, "ingestion_profile": "requested"},
            } for point_id in ids])
            self.assertTrue(index.document_index_status("paper", "requested")["complete"])
            index.client.set_payload(index.collection_name, {"ingestion_profile": "other"}, points=[ids[1]])
            self.assertFalse(index.document_index_status("paper", "requested")["complete"])
            index.client.delete_payload(index.collection_name, keys=["ingestion_profile"], points=ids)
            self.assertFalse(index.document_index_status("paper", "requested")["complete"])
        finally:
            index.client.close()

    def test_profiles_separate_artifacts_and_ignore_unstamped_cache(self):
        with TemporaryDirectory() as temporary, patch("src.processing.grobid.GrobidClient.extract", return_value=TEI):
            root = Path(temporary)
            pdf = root / "paper.pdf"
            make_pdf(pdf)
            grobid = extraction_profile("grobid")
            self.assertNotEqual(grobid.artifact_root(root), extraction_profile("docling").artifact_root(root))
            processed = extract_pdf(pdf, root / "artifacts", grobid)
            self.assertIsNotNone(load_extracted_pdf(pdf, root / "artifacts", grobid))
            self.assertIsNone(load_extracted_pdf(pdf, root / "artifacts", extraction_profile("docling")))
            marker = processed.output_dir / "processing.json"
            metadata = json.loads(marker.read_text())
            metadata.pop("extraction_profile")
            marker.write_text(json.dumps(metadata))
            self.assertIsNone(load_extracted_pdf(pdf, root / "artifacts", grobid))

    def test_profile_changes_follow_parser_and_chunk_settings(self):
        original = extraction_profile("grobid")
        with patch.object(CONFIG, "CHUNK_MAX_TOKENS", CONFIG.CHUNK_MAX_TOKENS + 1):
            self.assertEqual(original.fingerprint, extraction_profile("grobid").fingerprint)
            changed = ingestion_profile(original)
        self.assertNotEqual(changed, ingestion_profile(original))
        with patch.object(CONFIG, "GROBID_MODEL_VERSION", "different-model"):
            self.assertNotEqual(original.fingerprint, extraction_profile("grobid").fingerprint)

    def test_scanned_pdf_fails_explicitly_without_network_or_fallback(self):
        with TemporaryDirectory() as temporary, patch("src.processing.grobid.GrobidClient.extract") as request:
            pdf = Path(temporary) / "scan.pdf"
            make_pdf(pdf, text="")
            with self.assertRaisesRegex(GrobidError, "no OCR"):
                extract_pdf(pdf, Path(temporary) / "artifacts", extraction_profile("grobid"))
            request.assert_not_called()

    def test_grobid_index_skip_cache_partial_and_profile_switch(self):
        index = local_index()
        try:
            with TemporaryDirectory() as temporary, ExitStack() as stack:
                root = Path(temporary)
                pdf = root / "paper.pdf"
                make_pdf(pdf)
                parse = stack.enter_context(patch("src.processing.grobid.GrobidClient.extract", return_value=TEI))
                stack.enter_context(patch("src.indexing.chunking.AutoTokenizer.from_pretrained", return_value=local_tokenizer()))
                kwargs = dict(dense_embed=_Dense(), sparse_embed=_Sparse(), vectordb=index, processed_root=root / "artifacts", extractor="grobid")
                result = ingest_pdf_to_qdrant(pdf, **kwargs)
                self.assertGreater(result.chunks, 1)
                self.assertEqual(result.extractor, "grobid")
                self.assertIn("indexing_seconds", result.timings)
                again = ingest_pdf_to_qdrant(pdf, **kwargs)
                self.assertEqual(again.status, "already_indexed")
                self.assertEqual(parse.call_count, 1)
                cached = ingest_pdf_to_qdrant(pdf, **kwargs, force=True, reuse_processed=True)
                self.assertTrue(cached.used_cached_preprocessing)
                self.assertEqual(parse.call_count, 1)

                # Real hybrid fusion and existing Jina result handling; only the
                # external rerank service is mocked, with no live provider cost.
                retriever = Retriever(index, _Dense(), _Sparse())
                with (
                    patch.object(CONFIG, "JINA_API", "fixture-key"),
                    patch("src.retrieval.retriever.requests.post") as rerank,
                ):
                    rerank.return_value.status_code = 200
                    rerank.return_value.json.return_value = {"results": [{"index": 0, "relevance_score": 0.9}]}
                    points, _ = retriever.search("accuracy", use_hybrid_search=True, reranking=True)
                self.assertEqual(points[0].payload["extractor"], "grobid")
                self.assertEqual(points[0].payload["jina_score"], 0.9)

                with self.assertRaisesRegex(ValueError, "different, legacy, or incomplete"):
                    ingest_pdf_to_qdrant(pdf, **{**kwargs, "extractor": "docling"})
                points, _ = index.client.scroll(collection_name=index.collection_name, limit=1)
                index.client.delete(collection_name=index.collection_name, points_selector=models.PointIdsList(points=[points[0].id]))
                state = index.document_index_status(result.document_id, result.ingestion_profile)
                self.assertIsNotNone(state)
                self.assertFalse(state["complete"])
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    ingest_pdf_to_qdrant(pdf, **kwargs)
        finally:
            index.client.close()

    def test_docling_selection_uses_existing_parser_and_chunker(self):
        with TemporaryDirectory() as temporary, patch("src.processing.preprocessing.process_pdf") as docling:
            # Reuse a genuine normalized document as the parser's output fixture.
            with patch("src.processing.grobid.GrobidClient.extract", return_value=TEI):
                pdf = Path(temporary) / "paper.pdf"
                make_pdf(pdf)
                processed = extract_pdf(pdf, Path(temporary) / "fixtures", extraction_profile("grobid"))
            docling.return_value = processed
            with patch.object(CONFIG, "PDF_EXTRACTOR", "docling"):
                profile = extraction_profile()
                selected = extract_pdf(pdf, Path(temporary) / "artifacts", profile)
            docling.assert_called_once_with(pdf, profile.artifact_root(Path(temporary) / "artifacts"))
            self.assertIs(selected.document, processed.document)


if __name__ == "__main__":
    unittest.main()
