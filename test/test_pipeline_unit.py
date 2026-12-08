import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.indexing.chunking import MarkdownChunking
from src.indexing.embedding import CloudflareEmbedding, Embedding
from src.processing.preprocessing import (
    _clean_formula_response,
    _formula_looks_suspicious,
    _prepare_generated_output,
    clean_extracted_text,
    pdf_pipeline_options,
)


class _FakeEmbeddingModel:
    def __init__(self):
        self.query = None
        self.documents = None

    def embed_query(self, text):
        self.query = text
        return [1.0]

    def embed_documents(self, texts):
        self.documents = texts
        return [[1.0] for _ in texts]


class _FakeCloudflareResponse:
    status_code = 200
    ok = True
    text = ""

    def __init__(self, count):
        self.count = count

    def json(self):
        return {
            "success": True,
            "result": {"data": [[3.0, 4.0] for _ in range(self.count)]},
        }


class _FakeCloudflareSession:
    def __init__(self):
        self.headers = {}
        self.payloads = []

    def post(self, _url, *, json, timeout):
        self.payloads.append((json, timeout))
        values = json.get("queries") or json.get("documents") or []
        return _FakeCloudflareResponse(len(values))


class PipelineUnitTests(unittest.TestCase):
    def test_nomic_retrieval_prefixes_are_applied(self):
        embedding = Embedding.__new__(Embedding)
        embedding.batch_size = 4
        embedding.query_prefix = "search_query: "
        embedding.document_prefix = "search_document: "
        embedding.model = _FakeEmbeddingModel()

        embedding.embed_text("What is attention?")
        embedding.embed_batch(["Transformers use attention."])

        self.assertEqual(embedding.model.query, "search_query: What is attention?")
        self.assertEqual(
            embedding.model.documents,
            ["search_document: Transformers use attention."],
        )

    def test_cloudflare_uses_query_and_document_inputs(self):
        session = _FakeCloudflareSession()
        embedding = CloudflareEmbedding(
            account_id="account",
            api_token="token",
            dimension=2,
            batch_size=2,
            max_retries=0,
            session=session,
        )

        query = embedding.embed_text("What is attention?")
        documents = embedding.embed_batch(["First chunk", "Second chunk"])

        self.assertEqual(session.payloads[0][0]["queries"], ["What is attention?"])
        self.assertEqual(
            session.payloads[1][0]["documents"],
            ["First chunk", "Second chunk"],
        )
        self.assertAlmostEqual(query[0], 0.6)
        self.assertAlmostEqual(query[1], 0.8)
        self.assertEqual(len(documents), 2)

    def test_legacy_chunks_retain_heading_context(self):
        chunks = MarkdownChunking(max_chunk_size=200).create_chunks(
            "# Results\n\n## Ablation\n\nRemoving attention reduced accuracy.",
            "paper-id",
            "paper.md",
        )
        self.assertTrue(chunks)
        self.assertIn("Results", chunks[0].page_content)
        self.assertEqual(chunks[0].metadata["document_id"], "paper-id")
        self.assertIn("element_type", chunks[0].metadata)

    def test_fast_digital_pipeline_can_skip_ocr(self):
        options = pdf_pipeline_options(enable_vision=False, enable_ocr=False)
        self.assertFalse(options.do_ocr)
        self.assertTrue(options.do_table_structure)
        self.assertTrue(options.do_formula_enrichment)
        self.assertFalse(options.do_picture_description)

    def test_pdf_text_artifacts_are_cleaned_conservatively(self):
        extracted = (
            "Petar Veliˇ ckovi´ c uses state-of-theart proteinprotein "
            "models; weonly compare at 0 . 2 ."
        )
        self.assertEqual(
            clean_extracted_text(extracted),
            "Petar Veličković uses state-of-the-art protein-protein "
            "models; we only compare at 0.2.",
        )

    def test_known_layout_text_artifacts_are_cleaned(self):
        self.assertEqual(
            clean_extracted_text("Wewere inspired by Hamilton &Getoor -instead k -th"),
            "We were inspired by Hamilton & Getoor—instead k-th",
        )

    def test_only_suspicious_formula_patterns_are_flagged(self):
        self.assertTrue(_formula_looks_suspicious(r"\bar { a }^T W \tilde { h }"))
        self.assertTrue(_formula_looks_suspicious(r"\dot { W }^k \vec { h }"))
        self.assertFalse(_formula_looks_suspicious(r"\vec { a }^T W \vec { h }"))

    def test_formula_validator_response_is_safely_unwrapped(self):
        self.assertEqual(
            _clean_formula_response("```latex\n$\\vec{h}_i = W\\vec{h}_j$\n```"),
            r"\vec{h}_i = W\vec{h}_j",
        )
        self.assertIsNone(_clean_formula_response(r"\frac{a}{b"))

    def test_generated_asset_cleanup_preserves_output_directory(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "paper"
            assets = output / "assets"
            assets.mkdir(parents=True)
            (assets / "old.png").write_bytes(b"old")

            _prepare_generated_output(output)

            self.assertTrue(output.is_dir())
            self.assertFalse(assets.exists())


if __name__ == "__main__":
    unittest.main()
