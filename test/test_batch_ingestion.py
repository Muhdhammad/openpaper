import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.indexing.batch_ingestion import (
    ManifestStore,
    classify_error,
    discover_pdfs,
    file_sha256,
    resolve_options,
    select_candidates,
    ingest_candidate,
)
from src.processing.extraction import extraction_profile, ingestion_profile


class _FakeVectorDB:
    def __init__(self, counts=None, complete=True, profile_matches=True):
        self.counts = counts or {}
        self.complete = complete
        self.profile_matches = profile_matches

    def document_chunk_count(self, document_id):
        return self.counts.get(document_id, 0)

    def document_index_status(self, document_id, profile):
        count = self.document_chunk_count(document_id)
        return {"indexed_chunks": count, "complete": self.complete, "profile_matches": self.profile_matches} if count else None


class BatchIngestionTests(unittest.TestCase):
    def test_shared_file_operations_keep_batch_input_and_manifest_formats(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"%PDF-same-content"
            paper = root / "paper.pdf"
            paper.write_bytes(payload)
            self.assertEqual(file_sha256(str(paper)), sha256(payload).hexdigest())

            path = root / "nested" / "manifest.json"
            manifest = ManifestStore(path)
            manifest.update("abc", file_name="café.pdf")
            self.assertIn('"file_name": "café.pdf"', path.read_text(encoding="utf-8"))
            self.assertEqual(ManifestStore(path).get("abc")["file_name"], "café.pdf")
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    def test_noninteractive_defaults_are_safe(self):
        options = resolve_options(argparse.Namespace(
            non_interactive=True,
            input=None,
            limit=None,
            batch_size=None,
            retries=None,
        ))
        self.assertEqual(options.limit, 35)
        self.assertEqual(options.batch_size, 5)
        self.assertEqual(options.retries, 1)

    def test_discovery_deduplicates_identical_pdfs_by_content(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "first.pdf").write_bytes(b"%PDF-same-content")
            (root / "copy.PDF").write_bytes(b"%PDF-same-content")
            discovered = discover_pdfs(root)
        self.assertEqual(len(discovered), 1)

    def test_verified_manifest_entry_is_skipped(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = ManifestStore(root / "manifest.json")
            document_id = "abc"
            manifest.update(document_id, status="indexed", chunks=12)
            candidates, skipped = select_candidates(
                [(root / "paper.pdf", document_id)],
                manifest=manifest,
                vectordb=_FakeVectorDB({document_id: 12}),
                limit=35,
                force=False,
            )
        self.assertEqual(candidates, [])
        self.assertEqual(skipped, 1)

    def test_partial_previous_upload_is_forced_for_replacement(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = ManifestStore(root / "manifest.json")
            document_id = "abc"
            manifest.update(document_id, status="failed", chunks=12, ingestion_profile=ingestion_profile(extraction_profile()))
            candidates, _ = select_candidates(
                [(root / "paper.pdf", document_id)],
                manifest=manifest,
                vectordb=_FakeVectorDB({document_id: 4}, complete=False),
                limit=35,
                force=False,
            )
        self.assertEqual(len(candidates), 1)
        self.assertTrue(candidates[0].force)

    def test_embedding_stage_error_identifies_cloudflare(self):
        with patch("src.indexing.batch_ingestion.CONFIG.EMBEDDING_PROVIDER", "cloudflare"):
            error = classify_error(RuntimeError("request timed out"), "embedding")
        self.assertEqual(error["service"], "cloudflare_embeddings")
        self.assertEqual(error["stage"], "embedding")

    def test_manifest_does_not_hide_different_or_legacy_index_profile(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = ManifestStore(root / "manifest.json")
            manifest.update("abc", status="indexed", chunks=12)
            with self.assertRaisesRegex(ValueError, "--force"):
                select_candidates(
                    [(root / "paper.pdf", "abc")], manifest=manifest,
                    vectordb=_FakeVectorDB({"abc": 12}, complete=False),
                    limit=1, force=False,
                )

    def test_successful_result_is_saved_without_duplicate_fields(self):
        from src.indexing.batch_ingestion import Candidate
        from src.indexing.ingestion import IngestionResult

        with TemporaryDirectory() as temporary, patch("src.indexing.ingestion.ingest_pdf_to_qdrant") as ingest:
            root = Path(temporary)
            ingest.return_value = IngestionResult(
                document_id="abc", file_name="paper.pdf", chunks=2, pages=1,
                tables=0, figures=0, processing_seconds=1.0, vision_enriched=False,
                extractor="grobid",
            )
            record = ingest_candidate(
                Candidate(root / "paper.pdf", "abc"), run_id="run", batch_number=1,
                manifest=ManifestStore(root / "manifest.json"), dense_embed=object(),
                sparse_embed=object(), vectordb=object(), retries=0, log_path=root / "log.txt",
            )
        self.assertEqual(record["status"], "indexed")
        self.assertEqual(record["document_id"], "abc")
        self.assertEqual(record["chunks"], 2)

    def test_failed_manifest_cannot_authorize_replacing_another_index_profile(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = ManifestStore(root / "manifest.json")
            manifest.update("abc", status="failed", ingestion_profile=ingestion_profile(extraction_profile()))
            with self.assertRaisesRegex(ValueError, "--force"):
                select_candidates(
                    [(root / "paper.pdf", "abc")], manifest=manifest,
                    vectordb=_FakeVectorDB({"abc": 4}, complete=False, profile_matches=False),
                    limit=1, force=False,
                )


if __name__ == "__main__":
    unittest.main()
