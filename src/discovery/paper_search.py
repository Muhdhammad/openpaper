"""Research-only paper discovery and citation metadata."""

from dataclasses import dataclass, field
from itertools import zip_longest
import re
from time import monotonic, sleep
from urllib.parse import quote, unquote, urlsplit

import requests
from redis.exceptions import RedisError
from lxml.etree import XMLSyntaxError

from src.core.config import CONFIG
from src.discovery.arxiv import ArxivClient, ArxivError

GRAPH = "https://api.semanticscholar.org/graph/v1/paper"
OPENALEX_WORKS = "https://api.openalex.org/works"
ARXIV_DOI = "https://doi.org/10.48550/arxiv."
FIELDS = "paperId,title,abstract,authors,year,externalIds,citationCount,venue"
SCHOLAR_ID = re.compile(r"[a-f0-9]{40}", re.I)
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][\w.-]*/\d{7})(?:v[1-9]\d*)?", re.I)


@dataclass
class DiscoveryResult:
    papers: list = field(default_factory=list)
    gaps: list = field(default_factory=list)

    def collect(self, label, operation):
        """A source failure leaves other providers' candidates available for review."""
        try:
            rows = operation()
            if not isinstance(rows, list):
                raise ValueError("Expected a list of paper records")
            return rows
        except requests.HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            reason = "was rate limited" if status == 429 else "was unavailable"
            self.gaps.append(f"{label} {reason} for this search.")
        except (requests.RequestException, ArxivError, RedisError, XMLSyntaxError, ValueError, KeyError, TypeError):
            self.gaps.append(f"{label} was unavailable for this search.")
        return []


def _arxiv_base(identifier):
    if isinstance(identifier, str) and ARXIV_ID.fullmatch(identifier):
        return re.sub(r"v\d+$", "", identifier, flags=re.I)
    return None


def _web_ids(url):
    """Extract a known paper identifier without opening a search-result URL."""
    parsed = urlsplit(url)
    host, path = parsed.hostname, unquote(parsed.path)
    if host in {"arxiv.org", "www.arxiv.org"}:
        match = re.fullmatch(r"/(?:abs|pdf)/(.+?)(?:\.pdf)?/?", path)
        identifier = _arxiv_base(match[1]) if match else None
        if identifier:
            return "ARXIV:" + identifier, identifier
    if host in {"semanticscholar.org", "www.semanticscholar.org"}:
        identifier = path.rstrip("/").rsplit("/", 1)[-1]
        if SCHOLAR_ID.fullmatch(identifier):
            return identifier, None
    if host in {"doi.org", "dx.doi.org"} and re.fullmatch(r"/10\.\d{4,9}/\S{1,200}", path):
        return "DOI:" + path[1:], None
    return None, None


class PaperDiscovery:
    def __init__(self):
        self.http = requests.Session()
        self.arxiv = ArxivClient()
        self.last_graph_request = 0.0

    def close(self):
        self.http.close()
        self.arxiv.close()

    def references_for(self, arxiv_id, abstract_url):
        scholar_id, linked_arxiv = _web_ids(abstract_url) if abstract_url else (None, None)
        base = _arxiv_base(arxiv_id) or linked_arxiv
        identifier = scholar_id or (f"ARXIV:{base}" if base else None)
        if identifier is None:
            return None
        data = self._graph(f"/{quote(identifier, safe='')}/references", params={"fields": "paperId,title,year", "limit": 20})
        return [
            {"title": paper["title"], "year": paper.get("year"),
             "url": f"https://www.semanticscholar.org/paper/{paper['paperId']}"
                    if SCHOLAR_ID.fullmatch(paper.get("paperId") or "") else None}
            for row in data.get("data", []) if (paper := row.get("citedPaper")) and paper.get("title")
        ]

    def _json(self, method, url, **kwargs):
        with self.http.request(method, url, timeout=(3, 6), allow_redirects=False, **kwargs) as reply:
            if reply.status_code != 200:
                raise requests.HTTPError(f"Discovery service returned HTTP {reply.status_code}", response=reply)
            return reply.json()

    def _graph(self, path, *, params=None, ids=None):
        # Space successive graph calls made by this search.
        delay = 1.05 - (monotonic() - self.last_graph_request)
        if delay > 0:
            sleep(delay)
        self.last_graph_request = monotonic()
        headers = {"x-api-key": CONFIG.SEMANTIC_SCHOLAR_API_KEY} if CONFIG.SEMANTIC_SCHOLAR_API_KEY else {}
        query = {"fields": FIELDS, **(params or {})}
        if ids is not None:
            return self._json("POST", GRAPH + path, params=query, headers=headers, json={"ids": ids})
        return self._json("GET", GRAPH + path, params=query, headers=headers)

    def _tavily(self, query):
        data = self._json("POST", "https://api.tavily.com/search",
            headers={"Authorization": "Bearer " + CONFIG.TAVILY_API_KEY},
            json={"query": query[:400], "max_results": 6, "search_depth": "basic",
                  "include_answer": False, "include_raw_content": False})
        return data["results"]

    def _web_candidates(self, keywords, result):
        web_arxiv, web_ids, titles = [], [], []
        if CONFIG.TAVILY_API_KEY:
            hits = result.collect("Tavily", lambda: self._tavily("Research papers: " + "; ".join(keywords)))
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                try:
                    scholar, arxiv = _web_ids(hit.get("url") or "")
                except ValueError:
                    continue
                if arxiv:
                    web_arxiv.append(arxiv)
                if scholar:
                    web_ids.append(scholar)
                elif hit.get("title"):
                    titles.append(hit["title"][:300])
                for identifier in re.findall(r"\barXiv\s*:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", (hit.get("content") or "")[:2000], re.I):
                    base = _arxiv_base(identifier)
                    web_arxiv.append(base)
                    web_ids.append("ARXIV:" + base)
        else:
            result.gaps.append("Tavily web discovery is unavailable until TAVILY_API_KEY is configured.")
        web_papers = []
        if web_ids:
            web_papers = result.collect("Tavily paper lookup", lambda: self._graph("/batch", ids=list(dict.fromkeys(web_ids))[:20]))
        # Publisher and university landing pages can still identify a real paper.
        # The match endpoint supplies scholarly metadata rather than web snippets.
        if titles:
            match = result.collect("Web title lookup", lambda: self._graph("/search/match", params={"query": titles[0]})["data"])
            web_papers.extend(match[:1])
        return web_papers, web_arxiv

    def _citation_groups(self, seed_pool, seed_title, directions, limit, result):
        if seed_title and directions:
            seed_pool = result.collect("Citation seed lookup", lambda: self._graph("/search/match", params={"query": seed_title})["data"])
            if not seed_pool:
                result.gaps.append("The named citation seed could not be resolved.")
        seed = next((p for p in seed_pool if isinstance(p, dict)
                     and SCHOLAR_ID.fullmatch(p.get("paperId") or "")), None)
        if seed:
            for direction in dict.fromkeys(directions):
                field_name, label = {"citations": ("citingPaper", "Forward citation"),
                                     "references": ("citedPaper", "Backward citation")}[direction]
                rows = result.collect(label, lambda: self._graph(f"/{seed['paperId']}/{direction}", params={"limit": limit})["data"])
                yield label, [row.get(field_name) for row in rows if isinstance(row, dict)]

    @staticmethod
    def _merge(groups, low, high, limit):
        # Interleave sources so a full page of keyword hits cannot crowd out citations.
        by_scholar = {}
        for batch in zip_longest(*(rows for _, rows in groups)):
            for (label, _), paper in zip(groups, batch):
                if not isinstance(paper, dict) or not paper.get("title"):
                    continue
                sid, year = paper.get("paperId"), paper.get("year")
                if not isinstance(sid, str) or not SCHOLAR_ID.fullmatch(sid):
                    continue
                if (low or high) and (not isinstance(year, int) or low and year < low or high and year > high):
                    continue
                if sid not in by_scholar:
                    by_scholar[sid] = {"scholar_id": sid, "title": paper["title"][:1000],
                        "abstract": (paper.get("abstract") or "")[:8000],
                        "authors": [a["name"][:200] for a in (paper.get("authors") or [])[:100] if a.get("name")],
                        "arxiv_base": _arxiv_base((paper.get("externalIds") or {}).get("ArXiv")),
                        "year": year, "origins": []}
                venue = paper.get("venue")
                if isinstance(venue, str) and venue.strip() and not by_scholar[sid].get("venue"):
                    by_scholar[sid]["venue"] = venue.strip()[:500]
                doi = (paper.get("externalIds") or {}).get("DOI")
                if isinstance(doi, str) and re.fullmatch(r"10\.\d{4,9}/\S{1,200}", doi):
                    by_scholar[sid].setdefault("doi", doi)
                count = paper.get("citationCount")
                if by_scholar[sid].get("citations") is None and type(count) is int and count >= 0:
                    by_scholar[sid].update(citations=count, citation_source="Semantic Scholar")
                if label not in by_scholar[sid]["origins"]:
                    by_scholar[sid]["origins"].append(label)

        return list(by_scholar.values())[:2 * limit]

    def _attach_versions(self, papers, web_arxiv, low, high, result):
        bases = list(dict.fromkeys([*web_arxiv, *(p["arxiv_base"] for p in papers if p["arxiv_base"])]))
        versions = result.collect("arXiv version lookup", lambda: self.arxiv.resolve_versions(bases)) if bases else []
        verified = {_arxiv_base(p["arxiv_id"]): p for p in versions}
        represented = set()
        for paper in papers:
            base = paper.pop("arxiv_base")
            if base and base in verified:
                paper.update({k: verified[base][k] for k in ("arxiv_id", "published", "updated")})
                represented.add(base)
            result.papers.append(paper)
        for base in dict.fromkeys(web_arxiv):
            if base in verified and base not in represented:
                item = verified[base]
                year = int(item["published"][:4])
                if (not low or year >= low) and (not high or year <= high):
                    result.papers.append({**item, "year": year, "origins": ["Tavily"]})

    def _fill_arxiv_citations(self, result):
        """Resolve missing counts with one exact, version-independent DOI lookup."""
        pending = {}
        for paper in result.papers:
            base = _arxiv_base(paper.get("arxiv_id"))
            if base and paper.get("citations") is None:
                pending.setdefault(base.lower(), []).append(paper)
        if not pending:
            return
        dois = "|".join(ARXIV_DOI + base for base in pending)
        matches = result.collect("OpenAlex citation lookup", lambda: self._json("GET", OPENALEX_WORKS, params={
            "filter": "doi:" + dois, "select": "doi,cited_by_count,locations", "per_page": len(pending),
        })["results"])
        for work in matches:
            if not isinstance(work, dict):
                continue
            count = work.get("cited_by_count")
            if type(count) is not int or count < 0:
                continue
            doi = work["doi"].lower() if isinstance(work.get("doi"), str) else ""
            bases = {doi.removeprefix(ARXIV_DOI)} if doi.startswith(ARXIV_DOI) else set()
            # OpenAlex can group an arXiv copy under its journal article DOI.
            for location in work.get("locations") or []:
                url = location.get("landing_page_url") if isinstance(location, dict) else None
                if not isinstance(url, str):
                    continue
                try:
                    _, base = _web_ids(url)
                except ValueError:
                    continue
                if base:
                    bases.add(base.lower())
            for base in bases:
                for paper in pending.pop(base, []):
                    paper.update(citations=count, citation_source="OpenAlex")

    def search(self, keywords, filters, *, directions=("citations", "references"), seed_title=None):
        result = DiscoveryResult()
        limit = CONFIG.ARXIV_SEARCH_LIMIT
        low, high = filters.get("start_year"), filters.get("end_year")
        params = {"query": keywords[0], "limit": limit}
        if low or high:
            params["year"] = f"{low or ''}-{high or ''}"
        seeds = result.collect("Semantic Scholar search", lambda: self._graph("/search", params=params)["data"])
        web_papers, web_arxiv = self._web_candidates(keywords, result)
        groups = [("Semantic Scholar", seeds), ("Tavily", web_papers)]
        groups.extend(self._citation_groups([*seeds, *web_papers], seed_title, directions, limit, result))
        self._attach_versions(self._merge(groups, low, high, limit), web_arxiv, low, high, result)
        if not result.papers:
            result.papers = result.collect("arXiv search", lambda: self.arxiv.search(keywords, filters))
        self._fill_arxiv_citations(result)
        return result
