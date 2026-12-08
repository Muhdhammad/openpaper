"""Exercise external API contracts without credentials or live provider traffic."""

import unittest
from unittest.mock import patch

import requests

from src.core.config import CONFIG
from src.discovery.paper_search import GRAPH, PaperDiscovery


def paper(letter, year=2024, arxiv=None):
    return {"paperId": letter * 40, "year": year, "title": "Paper " + letter,
            "abstract": "Paper abstract", "authors": [{"name": "Example"}],
            "externalIds": {"ArXiv": arxiv}, "citationCount": 11}


class DiscoveryTransportTests(unittest.TestCase):
    def setUp(self):
        self.client = PaperDiscovery()
        self.addCleanup(self.client.close)
        self.fetch = self.enterContext(patch.object(self.client, "_json"))
        self.enterContext(patch("src.discovery.paper_search.sleep"))
        self.resolve = self.enterContext(patch.object(self.client.arxiv, "resolve_versions"))
        self.enterContext(patch.object(CONFIG, "TAVILY_API_KEY", "fixture"))

    def test_merges_web_search_and_both_citation_directions(self):
        seed, web = paper("a", arxiv="2401.12345"), paper("b")
        def response(method, url, **kwargs):
            if url == GRAPH + "/search":
                self.assertEqual(kwargs["params"]["year"], "2022-2026")
                return {"data": [seed]}
            if url == "https://api.tavily.com/search":
                self.assertEqual(method, "POST")
                return {"results": [{"url": "https://doi.org/10.1234/example", "title": "Paper b"}]}
            if url == GRAPH + "/batch":
                self.assertEqual(kwargs["json"]["ids"], ["DOI:10.1234/example"])
                return [web]
            if url == GRAPH + "/" + seed["paperId"] + "/citations":
                return {"data": [{"citingPaper": web}, {"citingPaper": paper("c")}]}
            if url == GRAPH + "/" + seed["paperId"] + "/references":
                return {"data": [{"citedPaper": paper("d", 2000)}, {"citedPaper": paper("e")}]}
            self.fail(url)
        self.fetch.side_effect = response
        self.resolve.return_value = [{"arxiv_id": "2401.12345v3", "published": "2024-01-01", "updated": "2024-02-01"}]
        result = self.client.search(["agentic frameworks"], {"start_year": 2022, "end_year": 2026})
        self.assertEqual(result.gaps, [])
        rows = {p["scholar_id"]: p for p in result.papers}
        self.assertEqual(set(rows), {c * 40 for c in "abce"})
        self.assertEqual(rows["b" * 40]["origins"], ["Tavily", "Forward citation"])
        self.assertEqual(rows["a" * 40]["arxiv_id"], "2401.12345v3")
        self.assertNotIn("arxiv_id", rows["b" * 40])
        self.resolve.assert_called_once_with(["2401.12345"])

    def test_named_seed_can_predate_results_and_expand_backwards_only(self):
        self.enterContext(patch.object(CONFIG, "TAVILY_API_KEY", None))
        self.fetch.side_effect = [{"data": []}, {"data": [paper("b", 2010)]}, {"data": [{"citedPaper": paper("c", 2008)}]}]
        result = self.client.search(["academic planning"], {"start_year": 2007, "end_year": 2009},
                                    directions=["references"], seed_title="Named study")
        self.assertEqual(result.papers[0]["scholar_id"], "c" * 40)
        self.assertEqual(self.fetch.call_args.args[1], GRAPH + "/" + "b" * 40 + "/references")
        self.assertTrue(any("Tavily" in gap for gap in result.gaps))

    def test_scholar_outage_still_resolves_verified_arxiv_hits_from_tavily(self):
        def response(method, url, **kwargs):
            if url.startswith(GRAPH):
                raise requests.HTTPError("rate limited")
            return {"results": [{"url": "https://arxiv.org/abs/2401.12345", "title": "Paper A"}]}
        self.fetch.side_effect = response
        self.resolve.return_value = [{"arxiv_id": "2401.12345v1", "published": "2024-01-01"}]
        result = self.client.search(["AI agents"], {})
        self.assertEqual(result.papers[0]["origins"], ["Tavily"])
        self.assertTrue(any("Semantic Scholar" in gap for gap in result.gaps))
