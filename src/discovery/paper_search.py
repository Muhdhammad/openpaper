"""Research-only paper discovery and citation metadata."""

from dataclasses import dataclass, field
from html import unescape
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
CROSSREF_WORKS = "https://api.crossref.org/works"
ARXIV_DOI = "https://doi.org/10.48550/arxiv."
FIELDS = "paperId,title,abstract,authors,year,externalIds,citationCount,venue"
SCHOLAR_ID = re.compile(r"[a-f0-9]{40}", re.I)
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][\w.-]*/\d{7})(?:v[1-9]\d*)?", re.I)
DOI = re.compile(r"10\.\d{4,9}/\S{1,200}", re.I)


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
            reason = {401: "rejected its credentials", 403: "denied access", 429: "was rate limited"}.get(status, "was unavailable")
            self.gaps.append(f"{label} {reason} for this search.")
        except (requests.RequestException, ArxivError, RedisError, XMLSyntaxError, ValueError, KeyError, TypeError):
            self.gaps.append(f"{label} was unavailable for this search.")
        return []


def _arxiv_base(identifier):
    if isinstance(identifier, str) and ARXIV_ID.fullmatch(identifier):
        return re.sub(r"v\d+$", "", identifier, flags=re.I)
    return None


def paper_doi(value):
    if isinstance(value, str):
        value = value.strip().lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
        if DOI.fullmatch(value):
            return value
    return None


def within_years(year, low, high):
    return not (low or high) or (
        type(year) is int and (not low or year >= low) and (not high or year <= high)
    )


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
        key = (CONFIG.SEMANTIC_SCHOLAR_API_KEY or "").strip()
        headers = {"x-api-key": key} if key else {}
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

    def _openalex(self, **params):
        if CONFIG.OPENALEX_API_KEY:
            params["api_key"] = CONFIG.OPENALEX_API_KEY.strip()
        return self._json("GET", OPENALEX_WORKS, params=params)["results"]

    def _openalex_search(self, query, low, high, limit, *, doi=None):
        dates = [value for value in (
            f"from_publication_date:{low}-01-01" if low else None,
            f"to_publication_date:{high}-12-31" if high else None,
        ) if value]
        params = {"filter": f"doi:https://doi.org/{doi}"} if doi else {"search": query}
        if dates and not doi:
            params["filter"] = ",".join(dates)
        works = self._openalex(per_page=limit, **params)
        papers = []
        for work in works:
            location = work.get("primary_location") or {}
            doi = paper_doi(work.get("doi"))
            arxiv = _arxiv_base(doi.removeprefix("10.48550/arxiv.")) if doi and doi.startswith("10.48550/arxiv.") else None
            for copy in [location, *(work.get("locations") or [])]:
                try:
                    _, base = _web_ids(copy.get("landing_page_url") or "")
                except ValueError:
                    continue
                if base:
                    arxiv = base
                    break
            words = sorted((index, word) for word, indices in (work.get("abstract_inverted_index") or {}).items()
                           for index in indices)
            openalex_id = (work.get("id") or "").removeprefix("https://openalex.org/")
            papers.append({
                "source": "OpenAlex", "openalex_id": openalex_id if re.fullmatch(r"W\d+", openalex_id) else None,
                "title": work.get("display_name"), "year": work.get("publication_year"),
                "abstract": " ".join(word for _, word in words), "citationCount": work.get("cited_by_count"),
                "authors": [{"name": (a.get("author") or {}).get("display_name")} for a in (work.get("authorships") or [])],
                "externalIds": {"DOI": doi, "ArXiv": arxiv},
                "venue": (location.get("source") or {}).get("display_name"),
            })
        return papers

    def _crossref_search(self, query, low, high, limit, *, doi=None):
        params = {} if doi else {"query.bibliographic": query, "rows": limit}
        dates = [value for value in (
            f"from-pub-date:{low}-01-01" if low else None,
            f"until-pub-date:{high}-12-31" if high else None,
        ) if value]
        if dates and not doi:
            params["filter"] = ",".join(dates)
        if CONFIG.CROSSREF_MAILTO:
            params["mailto"] = CONFIG.CROSSREF_MAILTO.strip()
        if doi:
            try:
                works = [self._json("GET", f"{CROSSREF_WORKS}/{quote(doi, safe='')}", params=params)["message"]]
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404:
                    raise
                works = []
        else:
            works = self._json("GET", CROSSREF_WORKS, params=params)["message"]["items"]
        papers = []
        for work in works:
            dates = (work.get("published") or work.get("issued") or {}).get("date-parts") or [[]]
            doi = paper_doi(work.get("DOI"))
            papers.append({
                "source": "Crossref", "title": next(iter(work.get("title") or []), None),
                "year": next(iter(dates[0]), None), "citationCount": work.get("is-referenced-by-count"),
                "abstract": unescape(re.sub(r"<[^>]+>", " ", (work.get("abstract") or "")[:16000])).strip(),
                "authors": [{"name": " ".join(filter(None, (a.get("given"), a.get("family")))) or a.get("name")}
                            for a in (work.get("author") or [])],
                "externalIds": {"DOI": doi, "ArXiv": doi.removeprefix("10.48550/arxiv.")
                                if doi and doi.startswith("10.48550/arxiv.") else None},
                "venue": next(iter(work.get("container-title") or []), None) or work.get("publisher"),
                "publisher": work.get("publisher"),
            })
        return papers

    def bibliographic_scholar(self, title, doi=None, arxiv=None):
        identifier = f"DOI:{doi}" if doi else f"ARXIV:{arxiv}" if arxiv else None
        if identifier:
            try:
                return [self._graph(f"/{quote(identifier, safe='')}")]
            except requests.HTTPError as exc:
                if exc.response is None or exc.response.status_code != 404:
                    raise
                return []
        return self._graph("/search", params={"query": title, "limit": 5})["data"]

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
        by_key = {}
        merged = []
        for batch in zip_longest(*(rows for _, rows in groups)):
            for (label, _), paper in zip(groups, batch):
                if not isinstance(paper, dict) or not paper.get("title"):
                    continue
                sid, year = paper.get("paperId"), paper.get("year")
                sid = sid.lower() if isinstance(sid, str) and SCHOLAR_ID.fullmatch(sid) else None
                external_ids = paper.get("externalIds") or {}
                doi = paper_doi(external_ids.get("DOI"))
                base = _arxiv_base(external_ids.get("ArXiv"))
                openalex_id = paper.get("openalex_id")
                keys = [(kind, value.lower()) for kind, value in (
                    ("scholar", sid), ("doi", doi), ("arxiv", base), ("openalex", openalex_id),
                ) if value]
                if not keys or not within_years(year, low, high):
                    continue
                matches = sorted({by_key[key] for key in keys if key in by_key})
                if not matches:
                    matches = [len(merged)]
                    merged.append({"title": paper["title"][:1000], "origins": []})
                index, *duplicates = matches
                row = merged[index]
                for duplicate in duplicates:
                    previous = merged[duplicate]
                    for key, value in previous.items():
                        if key != "origins" and row.get(key) is None:
                            row[key] = value
                    row["origins"].extend(previous["origins"])
                    merged[duplicate] = None
                    by_key = {key: index if value == duplicate else value for key, value in by_key.items()}
                by_key.update(dict.fromkeys(keys, index))
                for key, value in {
                    "scholar_id": sid, "openalex_id": openalex_id, "doi": doi, "arxiv_base": base,
                    "year": year, "venue": (paper.get("venue") or "").strip()[:500],
                    "abstract": (paper.get("abstract") or "")[:8000],
                    "authors": [a["name"][:200] for a in (paper.get("authors") or [])[:100] if a.get("name")],
                }.items():
                    if value and not row.get(key):
                        row[key] = value
                count = paper.get("citationCount")
                source = paper.get("source", "Semantic Scholar")
                if type(count) is int and count >= 0 and (row.get("citations") is None or source == "Semantic Scholar"):
                    row.update(citations=count, citation_source=source)
                row["origins"] = list(dict.fromkeys([*row["origins"], label]))

        return [row for row in merged if row is not None][:2 * limit]

    def _attach_versions(self, papers, web_arxiv, low, high, result):
        bases = list(dict.fromkeys([*web_arxiv, *(p["arxiv_base"] for p in papers if p.get("arxiv_base"))]))
        versions = result.collect("arXiv version lookup", lambda: self.arxiv.resolve_versions(bases)) if bases else []
        verified = {_arxiv_base(p["arxiv_id"]): p for p in versions}
        represented = set()
        for paper in papers:
            base = paper.pop("arxiv_base", None)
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
        matches = result.collect("OpenAlex citation lookup", lambda: self._openalex(
            filter="doi:" + dois, select="doi,cited_by_count,locations", per_page=len(pending),
        ))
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
        openalex = result.collect("OpenAlex search", lambda: self._openalex_search(keywords[0], low, high, limit))
        crossref = result.collect("Crossref search", lambda: self._crossref_search(keywords[0], low, high, limit))
        groups = [("Semantic Scholar", seeds), ("OpenAlex", openalex), ("Crossref", crossref), ("Tavily", web_papers)]
        groups.extend(self._citation_groups([*seeds, *web_papers], seed_title, directions, limit, result))
        self._attach_versions(self._merge(groups, low, high, limit), web_arxiv, low, high, result)
        if not any(paper.get("arxiv_id") for paper in result.papers):
            preprints = result.collect("arXiv search", lambda: self.arxiv.search(keywords, filters))
            by_doi = {p["doi"]: p for p in result.papers if p.get("doi")}
            for preprint in preprints:
                base = _arxiv_base(preprint.get("arxiv_id"))
                metadata = by_doi.get(f"10.48550/arxiv.{base}".lower())
                if metadata is None:
                    result.papers.append(preprint)
                else:
                    metadata.update({key: preprint[key] for key in ("arxiv_id", "published", "updated")})
                    metadata["origins"].append("arXiv")
        self._fill_arxiv_citations(result)
        return result
