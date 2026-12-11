"""Exercise external API contracts without credentials or live provider traffic."""

import unittest
from unittest.mock import patch

import requests

from src.core.config import CONFIG
from src.discovery.paper_search import ARXIV_DOI, CROSSREF_WORKS, GOOGLE_SCHOLAR, GRAPH, OPENALEX_WORKS, PaperDiscovery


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
        self.fallback = self.enterContext(patch.object(self.client.arxiv, "search", return_value=[]))
        self.enterContext(patch.object(CONFIG, "TAVILY_API_KEY", "fixture"))
        self.enterContext(patch.object(CONFIG, "SERPAPI_API_KEY", None))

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
            if url == OPENALEX_WORKS:
                return {"results": []}
            if url == CROSSREF_WORKS:
                return {"message": {"items": []}}
            self.fail(url)
        self.fetch.side_effect = response
        self.resolve.return_value = [{"arxiv_id": "2401.12345v3", "published": "2024-01-01", "updated": "2024-02-01"}]
        result = self.client.search(["agentic frameworks"], {"start_year": 2022, "end_year": 2026})
        self.assertEqual(result.gaps, [])
        rows = {p["scholar_id"]: p for p in result.papers}
        self.assertEqual(set(rows), {c * 40 for c in "abce"})
        self.assertEqual(rows["b" * 40]["origins"], ["Tavily", "Forward citation"])
        self.assertEqual(rows["a" * 40]["arxiv_id"], "2401.12345v3")
        self.assertEqual(rows["a" * 40]["citations"], 11)
        self.assertEqual(rows["a" * 40]["citation_source"], "Semantic Scholar")
        self.assertFalse(any("doi:" in call.kwargs.get("params", {}).get("filter", "") for call in self.fetch.call_args_list))
        self.assertNotIn("arxiv_id", rows["b" * 40])
        self.resolve.assert_called_once_with(["2401.12345"])

    def test_named_seed_can_predate_results_and_expand_backwards_only(self):
        self.enterContext(patch.object(CONFIG, "TAVILY_API_KEY", None))
        self.fetch.side_effect = [{"data": []}, {"results": []}, {"message": {"items": []}},
                                  {"data": [paper("b", 2010)]}, {"data": [{"citedPaper": paper("c", 2008)}]}]
        result = self.client.search(["academic planning"], {"start_year": 2007, "end_year": 2009},
                                    directions=["references"], seed_title="Named study")
        self.assertEqual(result.papers[0]["scholar_id"], "c" * 40)
        self.assertEqual(self.fetch.call_args.args[1], GRAPH + "/" + "b" * 40 + "/references")
        self.assertTrue(any("Tavily" in gap for gap in result.gaps))

    def test_scholar_outage_still_resolves_verified_arxiv_hits_from_tavily(self):
        def response(method, url, **kwargs):
            if url.startswith(GRAPH):
                raise requests.HTTPError("rate limited")
            if url == OPENALEX_WORKS:
                if "search" in kwargs["params"]:
                    return {"results": []}
                self.assertEqual(kwargs["params"]["filter"], "doi:" + ARXIV_DOI + "2401.12345")
                return {"results": [{"doi": ARXIV_DOI + "2401.12345", "cited_by_count": 12}]}
            if url == CROSSREF_WORKS:
                return {"message": {"items": []}}
            return {"results": [{"url": "https://arxiv.org/abs/2401.12345", "title": "Paper A"}]}
        self.fetch.side_effect = response
        self.resolve.return_value = [{"arxiv_id": "2401.12345v1", "published": "2024-01-01"}]
        result = self.client.search(["AI agents"], {})
        self.assertEqual(result.papers[0]["origins"], ["Tavily"])
        self.assertEqual(result.papers[0]["citations"], 12)
        self.assertEqual(result.papers[0]["citation_source"], "OpenAlex")
        self.assertTrue(any("Semantic Scholar" in gap for gap in result.gaps))

    def test_arxiv_fallback_matches_journal_copy_and_preserves_known_zero(self):
        self.enterContext(patch.object(CONFIG, "TAVILY_API_KEY", None))
        self.fallback.return_value = [
            {"arxiv_id": "2401.12345v3"}, {"arxiv_id": "2402.02345v1"}, {"arxiv_id": "2403.03456v2"},
        ]
        self.fetch.side_effect = [
            {"data": []},
            {"results": []},
            {"message": {"items": []}},
            {"results": [
                {"doi": "https://doi.org/10.1234/journal.article", "cited_by_count": 19,
                 "locations": [{"landing_page_url": "http://arxiv.org/abs/2401.12345"}]},
                {"doi": ARXIV_DOI + "2402.02345", "cited_by_count": 0},
                {"doi": ARXIV_DOI + "2403.03456", "cited_by_count": None},
            ]},
        ]
        result = self.client.search(["AI agents"], {})
        self.assertEqual([item.get("citations") for item in result.papers], [19, 0, None])
        self.assertEqual(self.fetch.call_count, 4)

    def test_scholar_openalex_and_crossref_share_one_doi_and_keep_provider_metadata(self):
        seed = paper("a")
        seed["externalIds"]["DOI"] = "10.1234/Shared"
        with patch.multiple(CONFIG, TAVILY_API_KEY=None, SEMANTIC_SCHOLAR_API_KEY=" scholar-fixture ",
                            OPENALEX_API_KEY="alex-fixture", CROSSREF_MAILTO="fixture@example.org"):
            self.fetch.side_effect = [
                {"data": [seed]},
                {"results": [{"id": "https://openalex.org/W42", "doi": "https://doi.org/10.1234/shared",
                              "display_name": "Shared", "publication_year": 2024, "cited_by_count": 100,
                              "best_oa_location": {"is_oa": True, "landing_page_url": "https://library.example/shared"},
                              "locations": [{"is_oa": True, "pdf_url": "https://library.example/shared.pdf"}]}]},
                {"message": {"items": [
                    {"DOI": "10.1234/shared", "title": ["Shared"], "published": {"date-parts": [[2024]]},
                     "container-title": ["Journal"], "is-referenced-by-count": 20},
                    {"DOI": "10.1234/unique", "title": ["Another paper"], "published": {"date-parts": [[2024]]}},
                    {"DOI": "10.1234/closed", "title": ["Closed paper"], "published": {"date-parts": [[2024]]}},
                ]}},
                {"results": [
                    {"doi": "https://doi.org/10.1234/unique", "best_oa_location": {
                        "is_oa": True, "landing_page_url": "https://library.example/unique", "pdf_url": "javascript:alert(1)"}},
                    {"doi": "https://doi.org/10.1234/closed", "locations": [{"is_oa": False, "pdf_url": "https://publisher.example/closed.pdf"}]},
                ]},
            ]
            rows = self.client.search(["search query"], {"start_year": 2024, "end_year": 2025}, directions=[]).papers
        shared, crossref, closed = rows
        self.assertEqual(shared["origins"], ["Semantic Scholar", "OpenAlex", "Crossref"])
        self.assertEqual((shared["venue"], shared["citation_source"], shared["citations"]), ("Journal", "Semantic Scholar", 11))
        self.assertEqual(shared["oa_pdf_url"], "https://library.example/shared.pdf")
        self.assertEqual((crossref["doi"], crossref["origins"]), ("10.1234/unique", ["Crossref"]))
        self.assertEqual(crossref["oa_landing_url"], "https://library.example/unique")
        self.assertNotIn("oa_pdf_url", crossref)
        self.assertNotIn("oa_pdf_url", closed)
        scholar_request, openalex_request, crossref_request, open_access_request = [call.kwargs for call in self.fetch.call_args_list]
        self.assertEqual(scholar_request["headers"]["x-api-key"], "scholar-fixture")
        self.assertEqual(openalex_request["params"]["api_key"], "alex-fixture")
        self.assertEqual(crossref_request["params"]["mailto"], "fixture@example.org")
        self.assertEqual(crossref_request["params"]["filter"], "from-pub-date:2024-01-01,until-pub-date:2025-12-31")
        self.assertEqual(open_access_request["params"]["filter"], "doi:https://doi.org/10.1234/unique|https://doi.org/10.1234/closed")

    def test_open_access_lookup_failure_keeps_the_doi_result(self):
        with patch.object(CONFIG, "TAVILY_API_KEY", None):
            self.fetch.side_effect = [
                {"data": []}, {"results": []},
                {"message": {"items": [{"DOI": "10.1234/unique", "title": ["An article"]}]}},
                requests.Timeout(),
            ]
            result = self.client.search(["AI agents"], {}, directions=[])
        self.assertEqual(result.papers[0]["doi"], "10.1234/unique")
        self.assertIn("OpenAlex open-access lookup was unavailable for this search.", result.gaps)

    def test_google_scholar_reports_the_query_and_merges_known_papers(self):
        seed = {**paper("a"), "title": "Language models for software testing"}
        matches = [
            {"result_id": "Example-id_1", "title": seed["title"],
             "publication_info": {"summary": "A Example - Journal of Testing, 2024 - example.org"}},
            {"result_id": "Example-id_2", "title": "A Scholar-only paper",
             "publication_info": {"summary": "B Example - 2024 - example.org", "authors": [{"name": "B Example"}]},
             "inline_links": {"versions": {"cluster_id": "1234567890"}, "cited_by": {"total": 3}}},
        ]
        events = []
        with patch.multiple(CONFIG, TAVILY_API_KEY=None, SERPAPI_API_KEY="private-key"):
            self.fetch.side_effect = [{"data": [seed]}, {"results": []}, {"message": {"items": []}}, {"organic_results": matches}]
            result = self.client.search(["LLMs and software testing"], {"start_year": 2024}, directions=[],
                                        on_activity=lambda rows: events.append(rows[-1].copy()))
        request = self.fetch.call_args
        self.assertEqual(request.args, ("GET", GOOGLE_SCHOLAR))
        self.assertEqual(request.kwargs["params"]["as_ylo"], 2024)
        self.assertEqual(result.papers[0]["origins"], ["Semantic Scholar", "Google Scholar"])
        self.assertEqual(result.papers[1]["google_scholar_id"], "Example-id_2")
        self.assertEqual(result.papers[1]["citations"], 3)
        scholar_steps = [event for event in events if event["source"] == "Google Scholar"]
        self.assertEqual([step["status"] for step in scholar_steps], ["running", "complete"])
        self.assertEqual(scholar_steps[-1]["query"], "LLMs and software testing")
        self.assertEqual(scholar_steps[-1]["count"], 2)
        self.assertNotIn("private-key", repr(events))

    def test_google_scholar_rate_limit_does_not_block_other_results(self):
        response = requests.Response()
        response.status_code = 429
        with patch.multiple(CONFIG, TAVILY_API_KEY=None, SERPAPI_API_KEY="fixture"):
            self.fetch.side_effect = [{"data": [paper("a")]}, {"results": []}, {"message": {"items": []}},
                                      requests.HTTPError(response=response)]
            result = self.client.search(["AI agents"], {}, directions=[])
            self.fetch.reset_mock(side_effect=True)
            self.fetch.side_effect = [{"data": []}, {"results": []}, {"message": {"items": []}}]
            refined = self.client.search(["agent planning"], {}, directions=[], include_google_scholar=False)
        self.assertEqual(len(result.papers), 1)
        step = next(item for item in result.activity if item["source"] == "Google Scholar")
        self.assertEqual(step["status"], "failed")
        self.assertIn("rate limited", step["detail"])
        self.assertFalse(any(item["source"] == "Google Scholar" for item in refined.activity))
