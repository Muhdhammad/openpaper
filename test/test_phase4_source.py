"""Official-source identity, query, XML, redirect and bounded-download checks."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import unittest

from src.discovery.arxiv import ArxivClient, ArxivError, paper_urls, search_query, version_id, year_filters
from src.core.config import CONFIG


def feed(identifier="2401.01234v2", published="2024-01-01T00:00:00Z", updated="2026-01-01T00:00:00Z"):
    """Make an Atom record containing an untrusted PDF link that must be ignored."""
    return f'''<feed xmlns="http://www.w3.org/2005/Atom"><entry>
    <id>http://arxiv.org/abs/{identifier}</id><title>AI agents</title>
    <published>{published}</published><updated>{updated}</updated><summary>Fixture abstract</summary>
    <author><name>Fixture Author</name></author><link title="pdf" href="http://127.0.0.1/private"/>
    </entry></feed>'''.encode()


class ArxivBoundaryTests(unittest.TestCase):
    """Never let remote metadata or model strings define an arbitrary fetch target."""

    def response(self, status=200, headers=None, blocks=None):
        reply = Mock(status_code=status, headers=headers or {})
        reply.iter_content.return_value = blocks if blocks is not None else [b"%PDF-fixture"]
        wrapper = Mock()
        wrapper.__enter__ = Mock(return_value=reply)
        wrapper.__exit__ = Mock(return_value=False)
        return wrapper

    def test_year_ranges_and_api_query_keep_first_submission_filters(self):
        filters = year_filters("find AI agents between 2020-26")
        self.assertEqual((filters["start_year"], filters["end_year"]), (2020, 2026))
        query = search_query(["AI agents", "language model agents"], filters)
        self.assertIn("submittedDate:[202001010000 TO 202612312359]", query)
        self.assertIn('all:"AI agents" OR all:"language model agents"', query)
        self.assertEqual(year_filters("in 2024")["end_year"], 2024)
        self.assertEqual(year_filters("since 2020")["start_year"], 2020)
        with self.assertRaises(ValueError):
            year_filters("between 2026-2020")

    def test_keyword_operators_and_nonversioned_identifiers_are_rejected(self):
        for value in ('AI" OR all:*', "", "x" * 101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                search_query([value], {})
        for value in ("https://evil.test/paper", "2401.01234", "../../privatev1", "2401.01234v0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                version_id(value)
        self.assertEqual(paper_urls("cs/9901001v1")["pdf_url"], "https://arxiv.org/pdf/cs/9901001v1")

    def test_xml_uses_published_year_and_constructed_exact_version_urls(self):
        rows = ArxivClient.parse_feed(feed(), {"start_year": 2024, "end_year": 2024})
        self.assertEqual(rows[0]["arxiv_id"], "2401.01234v2")
        self.assertEqual(rows[0]["pdf_url"], "https://arxiv.org/pdf/2401.01234v2")
        self.assertEqual(ArxivClient.parse_feed(feed(published="2019-01-01T00:00:00Z"), {"start_year": 2020}), [])
        self.assertEqual(ArxivClient.parse_feed(feed(identifier="2401.01234"), {}), [])
        with self.assertRaises(ArxivError):
            ArxivClient.parse_feed(b'<!DOCTYPE feed [<!ENTITY x SYSTEM "file:///secret">]><feed/>', {})

    def test_redirects_cannot_reach_local_hosts_or_change_the_approved_version(self):
        for target in ("http://127.0.0.1/private", "https://evil.test/file", "https://arxiv.org/pdf/9999.01234v1"):
            session = Mock()
            session.get.return_value = self.response(302, {"Location": target})
            source = ArxivClient(session=session, gate=lambda: nullcontext())
            with TemporaryDirectory() as folder:
                with self.assertRaises(ArxivError):
                    source.download("2401.01234v2", Path(folder) / "paper.pdf")
            self.assertEqual(session.get.call_count, 1)

    def test_bad_mime_magic_and_oversized_downloads_leave_no_partial_pdf(self):
        cases = [({"Content-Type": "text/html"}, [b"<html>"]), ({"Content-Type": "application/pdf"}, [b"not-a-pdf"]),
                 ({"Content-Type": "application/pdf"}, [b"%PDF-" + b"a" * 1024 * 1024])]
        for headers, blocks in cases:
            with TemporaryDirectory() as folder, patch.object(CONFIG, "MAX_UPLOAD_MB", 1):
                session = Mock()
                session.get.return_value = self.response(headers=headers, blocks=blocks)
                source = ArxivClient(session=session, gate=lambda: nullcontext())
                destination = Path(folder) / "paper.pdf"
                with self.assertRaises(ArxivError):
                    source.download("2401.01234v2", destination)
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_valid_streamed_download_commits_only_complete_pdf(self):
        session = Mock()
        session.get.return_value = self.response(headers={"Content-Type": "application/pdf"}, blocks=[b"%P", b"DF-fixture"])
        source = ArxivClient(session=session, gate=lambda: nullcontext())
        with TemporaryDirectory() as folder:
            destination = Path(folder) / "paper.pdf"
            source.download("2401.01234v2", destination)
            self.assertEqual(destination.read_bytes(), b"%PDF-fixture")
            self.assertFalse(destination.with_suffix(".part").exists())
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])


if __name__ == "__main__":
    unittest.main()
