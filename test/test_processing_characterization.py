"""Characterize processing side effects and failures before moving implementations."""

from contextlib import ExitStack
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from docling_core.types.doc import DocItemLabel, DoclingDocument
import requests

from src.processing import extraction, grobid, preprocessing
from src.utils import file_sha256
from src.core.config import CONFIG
from test_extraction_unit import TEI, make_pdf


class ProcessingCharacterizationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.multiple(
            CONFIG, GEMINI_API_KEY="synthetic-key", ENABLE_IMAGE_DESCRIPTIONS=True,
            ENABLE_PAPER_SUMMARY=True, ENABLE_FORMULA_VALIDATION=True,
            ENABLE_PICTURE_CLASSIFICATION=False, FORMULA_VALIDATION_MAX=2,
            GEMINI_VISION_MODEL="primary", GEMINI_VISION_FALLBACK_MODEL="fallback",
            PROCESSED_DIR=self.root / "processed", OCR_MODE="auto",
        ))
        self.stack.enter_context(patch.multiple(
            preprocessing, _selected_gemini_model=None, _gemini_model_checked=False,
        ))
        self.stack.enter_context(patch(
            "requests.sessions.Session.request",
            side_effect=AssertionError("External requests must be mocked"),
        ))

    def pdf(self):
        path = self.root / "paper.pdf"
        make_pdf(path)
        return path

    def document(self):
        document = DoclingDocument(name="paper")
        document.add_text(label=DocItemLabel.TEXT, text="Evidence with café and α.")
        return document

    def prepare_processing(self, *, summary=None, vision=False):
        document = self.document()
        self.stack.enter_context(patch.object(
            preprocessing, "should_enable_ocr", return_value=(False, {"low_text_pages": []}),
        ))
        convert = self.stack.enter_context(patch.object(
            preprocessing, "_convert_with_vision_fallback", return_value=(document, vision),
        ))
        self.stack.enter_context(patch.object(
            preprocessing, "_retry_truncated_figure_descriptions", return_value=1,
        ))
        self.stack.enter_context(patch.object(
            preprocessing, "validate_suspicious_formulas", return_value={"formulas_validated": 2},
        ))
        self.stack.enter_context(patch.object(
            preprocessing, "normalize_document", return_value={"text_items_cleaned": 3},
        ))
        self.stack.enter_context(patch.object(
            preprocessing, "generate_paper_summary", return_value=summary,
        ))
        self.stack.enter_context(patch.object(preprocessing.time, "perf_counter", side_effect=[10.0, 12.5]))
        return document, convert

    def test_processing_uses_canonical_imports_and_preserves_private_globals(self):
        for retired in ("src.preprocessing", "src.extraction", "src.grobid"):
            self.assertIsNone(importlib.util.find_spec(retired))
        for module in (preprocessing, extraction, grobid):
            self.assertIs(module, importlib.import_module(module.__spec__.name))
        self.assertEqual(preprocessing.logger.name, "src.preprocessing")
        self.assertEqual(grobid.logger.name, "src.grobid")
        self.assertEqual(preprocessing.ProcessedDocument.__module__, "src.processing.preprocessing")
        self.assertEqual(extraction.ExtractionProfile.__module__, "src.processing.extraction")
        self.assertEqual(grobid.GrobidError.__module__, "src.processing.grobid")
        profile = extraction.ExtractionProfile("grobid", {}, "a" * 64)
        self.assertEqual(pickle.loads(pickle.dumps(profile)), profile)
        with patch.object(preprocessing, "_selected_gemini_model", "cached"), patch.object(
            preprocessing, "_gemini_model_checked", True,
        ), patch.object(preprocessing.requests, "post") as post:
            self.assertEqual(preprocessing._select_available_gemini_model(), "cached")
        post.assert_not_called()

    def test_streaming_hash_handles_multiple_blocks_and_rejects_strings(self):
        path = self.root / "blocks.bin"
        content = b"x" * (1024 * 1024 + 17)
        path.write_bytes(content)
        self.assertEqual(file_sha256(path), sha256(content).hexdigest())
        with self.assertRaises(AttributeError):
            file_sha256(str(path))
        with self.assertRaises(FileNotFoundError):
            file_sha256(self.root / "missing")

    def test_output_path_sanitizes_names_and_supplied_identity_avoids_io(self):
        with patch.object(preprocessing, "_file_sha256") as digest:
            output = preprocessing.processed_output_directory(
                Path("α paper!.pdf"), self.root, document_id="0123456789abcdef",
            )
            empty = preprocessing.processed_output_directory(
                Path("α.pdf"), self.root, document_id="0123456789abcdef",
            )
        digest.assert_not_called()
        self.assertEqual(output, self.root / "paper-0123456789ab")
        self.assertEqual(empty, self.root / "paper-0123456789ab")

    def test_cache_requires_matching_complete_marker_and_tolerates_corruption(self):
        pdf = self.pdf()
        output = preprocessing.processed_output_directory(pdf)
        output.mkdir(parents=True)
        self.assertIsNone(preprocessing.load_processed_pdf(pdf))
        (output / "document.md").write_text("paper", encoding="utf-8")
        self.document().save_as_json(output / "document.json")
        marker = output / "processing.json"
        for value in ({"document_id": "foreign", "complete": True}, {"document_id": file_sha256(pdf), "complete": False}):
            marker.write_text(json.dumps(value), encoding="utf-8")
            self.assertIsNone(preprocessing.load_processed_pdf(pdf))
        marker.write_text("{broken", encoding="utf-8")
        with self.assertLogs("src.preprocessing", level="WARNING") as logs:
            self.assertIsNone(preprocessing.load_processed_pdf(pdf))
        self.assertIn("Ignoring invalid cached preprocessing", logs.output[0])
        marker.write_text(json.dumps({
            "document_id": file_sha256(pdf), "complete": True,
            "stats": {}, "processing_seconds": "2.5", "vision_enriched": 1,
        }), encoding="utf-8")
        (output / "summary.md").write_text("summary", encoding="utf-8")
        loaded = preprocessing.load_processed_pdf(pdf)
        self.assertEqual(loaded.processing_seconds, 2.5)
        self.assertTrue(loaded.vision_enriched)
        self.assertEqual(loaded.stats["text_items"], 1)
        self.assertEqual(loaded.summary_path, output / "summary.md")

    def test_ocr_modes_keep_inspection_and_invalid_mode_fails_first(self):
        analysis = {"has_reliable_text_layer": False}
        with patch.object(preprocessing, "inspect_text_layer", return_value=analysis) as inspect:
            for mode, expected in (("auto", True), ("OFF", False), ("force", True)):
                with patch.object(CONFIG, "OCR_MODE", mode):
                    self.assertEqual(preprocessing.should_enable_ocr(Path("paper.pdf")), (expected, analysis))
            self.assertEqual(inspect.call_count, 3)
            with patch.object(CONFIG, "OCR_MODE", "invalid"), self.assertRaisesRegex(ValueError, "OCR_MODE must"):
                preprocessing.should_enable_ocr(Path("paper.pdf"))
            self.assertEqual(inspect.call_count, 3)

    def test_pdf_resources_close_when_text_reading_fails(self):
        pdf, page, text = Mock(), Mock(), Mock()
        pdf.__len__ = Mock(return_value=1)
        pdf.__getitem__ = Mock(return_value=page)
        page.get_textpage.return_value = text
        text.get_text_range.side_effect = RuntimeError("read failure")
        with patch.object(preprocessing.pdfium, "PdfDocument", return_value=pdf), self.assertRaisesRegex(RuntimeError, "read failure"):
            preprocessing.inspect_text_layer(Path("paper.pdf"))
        text.close.assert_called_once()
        page.close.assert_called_once()
        pdf.close.assert_called_once()

    def test_vision_failure_retries_once_without_vision(self):
        first, second, document = Mock(), Mock(), self.document()
        first.convert.side_effect = RuntimeError("vision failure")
        second.convert.return_value.document = document
        with patch.object(preprocessing, "build_converter", side_effect=[first, second]) as build, self.assertLogs("src.preprocessing", level="WARNING"):
            result = preprocessing._convert_with_vision_fallback(Path("paper.pdf"), cuda=True, enable_ocr=True)
        self.assertEqual(result, (document, False))
        self.assertEqual(build.call_args_list, [call(cuda=True, enable_vision=True, enable_ocr=True), call(cuda=True, enable_vision=False, enable_ocr=True)])

    def test_plain_conversion_failure_does_not_retry(self):
        with patch.object(CONFIG, "ENABLE_IMAGE_DESCRIPTIONS", False), patch.object(preprocessing, "build_converter") as build:
            build.return_value.convert.side_effect = ValueError("parse failure")
            with self.assertRaisesRegex(ValueError, "parse failure"):
                preprocessing._convert_with_vision_fallback(Path("paper.pdf"), cuda=False, enable_ocr=False)
        build.assert_called_once_with(cuda=False, enable_vision=False, enable_ocr=False)

    def test_failed_plain_fallback_propagates(self):
        first, second = Mock(), Mock()
        first.convert.side_effect = RuntimeError("vision failure")
        second.convert.side_effect = ValueError("plain failure")
        with patch.object(preprocessing, "build_converter", side_effect=[first, second]), self.assertLogs("src.preprocessing", level="WARNING"), self.assertRaisesRegex(ValueError, "plain failure"):
            preprocessing._convert_with_vision_fallback(Path("paper.pdf"), cuda=False, enable_ocr=False)

    def test_model_selection_fallback_and_successful_cache(self):
        with patch.object(preprocessing.requests, "post", side_effect=[Mock(ok=False, status_code=429), Mock(ok=True)]) as post, self.assertLogs("src.preprocessing", level="WARNING"):
            self.assertEqual(preprocessing._select_available_gemini_model(), "fallback")
            self.assertEqual(preprocessing._select_available_gemini_model(), "fallback")
        self.assertEqual(post.call_count, 2)
        self.assertEqual([c.kwargs["json"]["model"] for c in post.call_args_list], ["primary", "fallback"])
        self.assertTrue(all(c.kwargs["timeout"] == 30 for c in post.call_args_list))

    def test_failed_model_selection_is_retried_and_duplicate_models_deduplicate(self):
        with patch.object(CONFIG, "GEMINI_VISION_FALLBACK_MODEL", "primary"), patch.object(preprocessing.requests, "post", side_effect=[requests.Timeout("offline"), Mock(ok=True)]) as post, self.assertLogs("src.preprocessing", level="WARNING"):
            self.assertIsNone(preprocessing._select_available_gemini_model())
            self.assertFalse(preprocessing._gemini_model_checked)
            self.assertEqual(preprocessing._select_available_gemini_model(), "primary")
        self.assertEqual(post.call_count, 2)

    def test_picture_options_keep_gates_classification_and_request_parameters(self):
        with patch.object(CONFIG, "GEMINI_API_KEY", None), patch.object(preprocessing, "_select_available_gemini_model") as select:
            self.assertIsNone(preprocessing.picture_description_options())
        select.assert_not_called()
        with patch.object(CONFIG, "ENABLE_PICTURE_CLASSIFICATION", True):
            options = preprocessing.picture_description_options("chosen", 123)
        self.assertEqual(options.params, {"model": "chosen", "max_tokens": 123, "temperature": 0.1})
        self.assertEqual(options.provenance, "gemini:chosen")
        self.assertEqual(options.timeout, 60)
        self.assertEqual(options.classification_min_confidence, 0.7)
        self.assertTrue(options.classification_deny)

    def test_description_retry_rejects_missing_image_truncation_and_network_errors(self):
        picture = Mock()
        picture.get_image.return_value = None
        with patch.object(preprocessing.requests, "post") as post:
            self.assertIsNone(preprocessing._retry_figure_description(self.document(), picture, "model"))
        post.assert_not_called()
        picture.get_image.return_value = Mock()
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "Still truncated"}}]}
        with patch.object(preprocessing.requests, "post", return_value=response) as post:
            self.assertIsNone(preprocessing._retry_figure_description(self.document(), picture, "model"))
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 400)
        with patch.object(preprocessing.requests, "post", side_effect=requests.Timeout("offline")), self.assertLogs("src.preprocessing", level="WARNING"):
            self.assertIsNone(preprocessing._retry_figure_description(self.document(), picture, "model"))

    def test_description_replacement_counts_only_successful_incomplete_items(self):
        descriptions = [None, SimpleNamespace(text="Complete."), SimpleNamespace(text="Partial"), SimpleNamespace(text="Other partial")]
        document = SimpleNamespace(pictures=[SimpleNamespace(meta=SimpleNamespace(description=d)) for d in descriptions])
        with patch.object(preprocessing, "_selected_gemini_model", "model"), patch.object(preprocessing, "_retry_figure_description", side_effect=["Fixed.", None]) as retry:
            self.assertEqual(preprocessing._retry_truncated_figure_descriptions(document), 1)
        self.assertEqual(retry.call_count, 2)
        self.assertEqual(descriptions[2].text, "Fixed.")
        self.assertEqual(descriptions[3].text, "Other partial")

    def test_formula_validation_bounds_attempts_counts_invalid_responses_and_closes_pdf(self):
        items = [SimpleNamespace(label=DocItemLabel.FORMULA, text=r"\bar { a }", orig="old") for _ in range(3)]
        first, second = Mock(), Mock()
        first.json.return_value = {"choices": [{"message": {"content": r"\vec{a}"}}]}
        second.json.return_value = {"choices": [{"message": {"content": r"\frac{a}{b"}}]}
        pdf = Mock()
        with patch.object(preprocessing, "_selected_gemini_model", "model"), patch.object(preprocessing.pdfium, "PdfDocument", return_value=pdf), patch.object(preprocessing, "_formula_crop_data_url", return_value="data:image/png;base64,eA=="), patch.object(preprocessing.requests, "post", side_effect=[first, second]) as post:
            result = preprocessing.validate_suspicious_formulas(Path("paper.pdf"), SimpleNamespace(texts=items))
        self.assertEqual(result, {"formulas_flagged": 2, "formulas_validated": 2, "formulas_corrected": 1})
        self.assertEqual(items[0].text, r"\vec{a}")
        self.assertEqual(items[0].orig, r"\vec{a}")
        self.assertEqual(items[2].orig, "old")
        self.assertEqual(post.call_count, 2)
        pdf.close.assert_called_once()

    def test_formula_validation_request_failure_warns_and_continues(self):
        item = SimpleNamespace(label=DocItemLabel.FORMULA, text=r"\bar { a }", orig="old")
        pdf = Mock()
        with patch.object(preprocessing, "_selected_gemini_model", "model"), patch.object(preprocessing.pdfium, "PdfDocument", return_value=pdf), patch.object(preprocessing, "_formula_crop_data_url", return_value="image"), patch.object(preprocessing.requests, "post", side_effect=requests.Timeout("offline")), self.assertLogs("src.preprocessing", level="WARNING"):
            result = preprocessing.validate_suspicious_formulas(Path("paper.pdf"), SimpleNamespace(texts=[item]))
        self.assertEqual(result, {"formulas_flagged": 1, "formulas_validated": 0, "formulas_corrected": 0})
        pdf.close.assert_called_once()

    def test_summary_source_excludes_references_and_tolerates_bad_table(self):
        document = self.document()
        document.add_heading(text="References", level=1)
        document.add_text(label=DocItemLabel.PARAGRAPH, text="Excluded reference.")
        source = preprocessing._paper_summary_source(document)
        self.assertIn("café", source)
        self.assertNotIn("Excluded reference", source)
        fake = SimpleNamespace(texts=[], tables=[Mock()])
        fake.tables[0].export_to_markdown.side_effect = RuntimeError("unavailable")
        with self.assertLogs("src.preprocessing", level="DEBUG"):
            self.assertEqual(preprocessing._paper_summary_source(fake), "")

    def test_summary_request_shape_blank_result_and_failure(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": "  "}}]}
        with patch.object(preprocessing, "_selected_gemini_model", "model"), patch.object(preprocessing.requests, "post", return_value=response) as post:
            self.assertIsNone(preprocessing.generate_paper_summary(self.document()))
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 500)
        self.assertEqual(post.call_args.kwargs["timeout"], 60)
        with patch.object(preprocessing, "_selected_gemini_model", "model"), patch.object(preprocessing.requests, "post", side_effect=requests.Timeout("offline")), self.assertLogs("src.preprocessing", level="WARNING"):
            self.assertIsNone(preprocessing.generate_paper_summary(self.document()))

    def test_export_paths_normalize_nested_uris_but_preserve_data_and_other_strings(self):
        markdown, data = self.root / "document.md", self.root / "document.json"
        markdown.write_text(r"![figure](assets\figure.png)", encoding="utf-8")
        data.write_text(json.dumps({"uri": r"assets\α.png", "nested": [{"uri": r"data:x\y"}], "text": r"x\y"}), encoding="utf-8")
        preprocessing.normalize_exported_asset_paths(markdown, data)
        self.assertEqual(markdown.read_text(encoding="utf-8"), "![figure](assets/figure.png)")
        self.assertEqual(json.loads(data.read_text(encoding="utf-8")), {"uri": "assets/α.png", "nested": [{"uri": r"data:x\y"}], "text": r"x\y"})
        self.assertIn("α", data.read_text(encoding="utf-8"))

    def test_process_pdf_writes_exact_metadata_stats_and_navigation_summary(self):
        pdf = self.pdf().rename(self.root / "café.pdf")
        self.prepare_processing(summary="Résumé α", vision=True)
        result = preprocessing.process_pdf(pdf, self.root / "output", cuda=True)
        marker = result.output_dir / "processing.json"
        payload = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(result.processing_seconds, 2.5)
        self.assertEqual(payload["document_id"], file_sha256(pdf))
        self.assertIn('"source_file": "café.pdf"', marker.read_text(encoding="utf-8"))
        self.assertTrue(payload["complete"])
        self.assertTrue(payload["vision_enriched"])
        self.assertEqual(payload["stats"], result.stats)
        self.assertEqual(result.stats["formulas_validated"], 2)
        self.assertEqual(result.stats["text_items_cleaned"], 3)
        self.assertEqual(result.stats["figure_descriptions_retried"], 1)
        self.assertFalse(marker.with_suffix(".json.tmp").exists())
        self.assertEqual(result.summary_path.read_text(encoding="utf-8"), "# AI-generated paper summary\n\n> Navigation aid generated from the extracted paper; verify claims against `document.md`.\n\nRésumé α\n")

    def test_process_pdf_invalidates_marker_before_conversion_and_removes_stale_summary(self):
        pdf = self.pdf()
        output = preprocessing.processed_output_directory(pdf)
        output.mkdir(parents=True)
        marker, summary = output / "processing.json", output / "summary.md"
        marker.write_text('{"complete": true}', encoding="utf-8")
        summary.write_text("stale", encoding="utf-8")
        document, convert = self.prepare_processing()
        def conversion(*args, **kwargs):
            self.assertFalse(marker.exists())
            return document, False
        convert.side_effect = conversion
        result = preprocessing.process_pdf(pdf)
        self.assertIsNone(result.summary_path)
        self.assertFalse(summary.exists())
        self.assertTrue(json.loads(marker.read_text())["complete"])

    def test_failed_export_never_restores_completion_marker(self):
        pdf = self.pdf()
        self.prepare_processing()
        marker = preprocessing.processed_output_directory(pdf) / "processing.json"
        with patch.object(DoclingDocument, "save_as_json", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "disk full"):
            preprocessing.process_pdf(pdf)
        self.assertFalse(marker.exists())

    def test_batch_compatibility_sorts_skips_failure_and_keeps_ignored_model_argument(self):
        for name in ("b.pdf", "a.pdf", "c.PDF"):
            (self.root / name).write_bytes(b"pdf")
        outcomes = [ValueError("bad"), SimpleNamespace(markdown_path=Path("b.md")), SimpleNamespace(markdown_path=Path("c.md"))]
        with patch.object(preprocessing, "process_pdf", side_effect=outcomes) as process, self.assertLogs("src.preprocessing", level="ERROR"):
            result = preprocessing.process_pdfs(self.root, Path("out"), "ignored-model", True)
        expected_names = ["a.pdf", "b.pdf", "c.PDF"] if os.name == "nt" else ["a.pdf", "b.pdf"]
        self.assertEqual(result, [Path("b.md"), Path("c.md")] if os.name == "nt" else [Path("b.md")])
        self.assertEqual(process.call_args_list, [call(self.root / name, Path("out"), cuda=True) for name in expected_names])

    def test_retired_processing_wrappers_are_absent(self):
        for name in ("file_sha256", "convert_pdf_to_markdown", "remove_base64_images"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(preprocessing, name))

    def test_profile_fingerprint_is_sorted_and_missing_version_has_exact_sentinel(self):
        self.assertEqual(extraction._fingerprint({"b": 2, "a": 1}), sha256(json.dumps({"a": 1, "b": 2}, sort_keys=True).encode()).hexdigest())
        with patch.object(extraction, "version", side_effect=extraction.PackageNotFoundError):
            self.assertEqual(extraction._version("missing"), "unavailable")
        with self.assertRaisesRegex(ValueError, "PDF extractor must"):
            extraction.extraction_profile("unknown")

    def test_extraction_stamp_keeps_unicode_and_returns_same_parsed_object(self):
        marker = self.root / "processing.json"
        marker.write_text(json.dumps({"complete": True, "note": "α"}), encoding="utf-8")
        parsed = SimpleNamespace(output_dir=self.root)
        profile = extraction.ExtractionProfile("docling", {"label": "α"}, "abc")
        with patch.object(preprocessing, "process_pdf", return_value=parsed) as parse:
            result = extraction.extract_pdf(Path("paper.pdf"), self.root / "artifacts", profile)
        self.assertIs(result, parsed)
        parse.assert_called_once_with(Path("paper.pdf"), profile.artifact_root(self.root / "artifacts"))
        self.assertEqual(marker.read_text(encoding="utf-8"), json.dumps({"complete": True, "note": "α", "extractor": "docling", "extraction_profile": "abc", "extraction_settings": {"label": "α"}}, ensure_ascii=False, indent=2))
        self.assertFalse(marker.with_suffix(".json.tmp").exists())

    def test_extraction_parser_failure_does_not_fall_back(self):
        profile = extraction.ExtractionProfile("docling", {}, "abc")
        with patch.object(preprocessing, "process_pdf", side_effect=RuntimeError("parser failed")), patch.object(grobid, "process_pdf") as fallback, self.assertRaisesRegex(RuntimeError, "parser failed"):
            extraction.extract_pdf(Path("paper.pdf"), self.root, profile)
        fallback.assert_not_called()

    def test_extraction_failed_atomic_replace_keeps_previous_marker_and_temporary_file(self):
        marker = self.root / "processing.json"
        previous = '{"complete": true}'
        marker.write_text(previous, encoding="utf-8")
        profile = extraction.ExtractionProfile("docling", {}, "abc")
        with patch.object(preprocessing, "process_pdf", return_value=SimpleNamespace(output_dir=self.root)), patch.object(Path, "replace", side_effect=OSError("replace failed")), self.assertRaisesRegex(OSError, "replace failed"):
            extraction.extract_pdf(Path("paper.pdf"), self.root, profile)
        self.assertEqual(marker.read_text(encoding="utf-8"), previous)
        self.assertEqual(json.loads(marker.with_suffix(".json.tmp").read_text())["extraction_profile"], "abc")

    def test_grobid_direct_marker_keeps_existing_ascii_serialization(self):
        pdf = self.pdf().rename(self.root / "café.pdf")
        with patch.object(grobid.GrobidClient, "extract", return_value=TEI):
            processed = grobid.process_pdf(pdf, self.root / "grobid")
        marker = processed.output_dir / "processing.json"
        self.assertIn(r'"source_file": "caf\u00e9.pdf"', marker.read_text(encoding="utf-8"))
        self.assertIsNone(processed.summary_path)
        self.assertFalse(processed.vision_enriched)
        self.assertEqual(processed.stats["limitations"], ["No OCR", "No image descriptions", "Formula text is not validated LaTeX", "No AI navigation summary"])
        self.assertFalse(marker.with_suffix(".json.tmp").exists())

    def test_grobid_rejects_invalid_service_urls_without_requesting(self):
        for url in ("file:///tmp/a", "https:///missing", "https://service/path?q=x", "https://service/#fragment"):
            with self.subTest(url=url), patch.object(CONFIG, "GROBID_URL", url), self.assertRaisesRegex(ValueError, "GROBID_URL"):
                grobid.GrobidClient()

    def test_grobid_request_failure_preserves_cause_and_session_ownership(self):
        pdf, owned, borrowed = self.pdf(), Mock(), Mock()
        error = requests.Timeout("offline")
        for session, external in ((owned, False), (borrowed, True)):
            session.post.side_effect = error
            with self.subTest(external=external), patch.object(grobid.requests, "Session", return_value=session):
                client = grobid.GrobidClient(session if external else None)
                with self.assertRaisesRegex(grobid.GrobidError, "Grobid request failed \\(Timeout\\)") as raised:
                    client.extract(pdf)
                self.assertIs(raised.exception.__cause__, error)
        owned.close.assert_called_once()
        borrowed.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
