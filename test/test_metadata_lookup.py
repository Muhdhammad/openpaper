"""Verify private hints and conservative matches without provider credentials."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.core.config import CONFIG
from src.discovery.metadata import lookup_metadata


def record(title, doi, **fields):
    return {"title": title, "year": 2024, "externalIds": {"DOI": doi}, **fields}


class MetadataLookupTests(unittest.TestCase):
    def setUp(self):
        self.source = self.enterContext(patch("src.discovery.metadata.PaperDiscovery")).return_value
        self.source._crossref_search.return_value = []
        self.source._openalex_search.return_value = []
        self.source.bibliographic_scholar.return_value = []
        self.source.arxiv.search.return_value = []
        self.source.arxiv.resolve_versions.return_value = []
        self.enterContext(patch.object(CONFIG, "SEMANTIC_SCHOLAR_API_KEY", None))

    def test_filename_match_combines_crossref_and_openalex_and_keeps_zero(self):
        title = "A Large Study of Testing Research"
        self.source._crossref_search.return_value = [
            record("A Different Study of Testing Research", "10.1234/other"),
            record(title, "10.1234/paper", publisher="Example Press", authors=[{"name": "A. Researcher"}]),
        ]
        self.source._openalex_search.return_value = [record(title, "10.1234/paper", citationCount=0)]
        found = lookup_metadata({"file_name": "2024-ALargeStudyofTestingResearch.pdf"}, "owner", None, {})
        self.assertEqual((found["title"], found["publisher"], found["citation_count"]), (title, "Example Press", 0))
        self.assertEqual(found["citation_source"], "OpenAlex")
        self.assertEqual(found["abstract_url"], "https://doi.org/10.1234/paper")
        self.source.bibliographic_scholar.assert_not_called()

    def test_two_different_dois_with_the_same_title_are_not_auto_matched(self):
        title = "Observations from the Original Experiment"
        self.source._crossref_search.return_value = [record(title, "10.1234/first")]
        self.source._openalex_search.return_value = [record(title, "10.1234/second")]
        self.assertEqual(lookup_metadata({"file_name": f"{title}.pdf"}, "owner", None, {}), {})

    def test_owned_tei_doi_uses_exact_lookup_and_enables_scholar_with_a_key(self):
        title = "Testing Local Extraction Metadata"
        self.source._crossref_search.return_value = [record(title, "10.1234/target", publisher="Example Press")]
        self.source._openalex_search.return_value = [record(title, "10.1234/unrelated", citationCount=120)]
        self.source.bibliographic_scholar.return_value = [record(title, "10.1234/target", citationCount=19)]
        with TemporaryDirectory() as tmp, patch.multiple(CONFIG, PROCESSED_DIR=Path(tmp), SEMANTIC_SCHOLAR_API_KEY="fixture"):
            owner_dir = Path(tmp) / sha256(b"owner").hexdigest()[:24]
            owner_dir.mkdir()
            tei = owner_dir / "document.tei.xml"
            tei.write_text(
                '<TEI xmlns="http://www.tei-c.org/ns/1.0"><teiHeader><fileDesc>'
                f'<titleStmt><title>{title}</title></titleStmt>'
                '<sourceDesc><biblStruct><idno type="DOI">10.1234/Target</idno></biblStruct>'
                '</sourceDesc></fileDesc></teiHeader></TEI>', encoding="utf-8",
            )
            found = lookup_metadata({"file_name": "paper.pdf"}, "owner", None, {"tei": str(tei)})
            self.assertEqual(lookup_metadata({"file_name": "paper.pdf"}, "another-owner", None, {"tei": str(tei)}), {})
        self.source._crossref_search.assert_called_once_with(title, None, None, 5, doi="10.1234/target")
        self.source.bibliographic_scholar.assert_called_once_with(title, "10.1234/target", None)
        self.assertEqual((found["citation_count"], found["citation_source"]), (19, "Semantic Scholar"))

    def test_arxiv_filename_looks_up_the_existing_version(self):
        self.source.arxiv.resolve_versions.return_value = [{
            "arxiv_id": "2401.12345v2", "title": "A Versioned Research Paper", "abstract": "Paper abstract",
            "authors": ["A. Researcher"], "published": "2024-01-02T00:00:00+00:00",
        }]
        found = lookup_metadata({"file_name": "2401.12345v2.pdf"}, "owner", None, {})
        self.source.arxiv.resolve_versions.assert_called_once_with(["2401.12345v2"])
        self.assertEqual((found["year"], found["publisher"], found["arxiv_id"]), (2024, "arXiv", "2401.12345v2"))
        self.assertNotIn("pdf_url", found)
