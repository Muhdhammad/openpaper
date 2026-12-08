"""arXiv metadata search and bounded, exact-version PDF transport."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re
import time
from urllib.parse import urljoin, urlsplit

from lxml import etree
import redis
import requests

from src.core.config import CONFIG

ATOM = {"a": "http://www.w3.org/2005/Atom"}
VERSION = re.compile(r"(?:\d{4}\.\d{4,5}|[A-Za-z][A-Za-z0-9.-]*/\d{7})v[1-9]\d*\Z")
HOSTS = {"arxiv.org", "export.arxiv.org", "www.arxiv.org"}


class ArxivError(RuntimeError):
    """Report a source failure with an explicit acquisition retry classification."""

    def __init__(self, message, *, retryable=False):
        super().__init__(message)
        self.retryable = retryable


def version_id(value: str) -> str:
    """Require a canonical identifier and explicit version, never an arbitrary URL."""
    if not isinstance(value, str) or not VERSION.fullmatch(value) or len(value) > 100:
        raise ValueError("Expected an exact arXiv identifier including vN")
    return value


def paper_urls(identifier):
    """Construct source URLs from validated identifiers rather than feed links."""
    identifier = version_id(identifier)
    return {"abstract_url": f"https://arxiv.org/abs/{identifier}", "pdf_url": f"https://arxiv.org/pdf/{identifier}"}


def year_filters(question, start=None, end=None):
    """Preserve explicit year spans (including 2020–26) and simple relative ranges."""
    current = datetime.now(timezone.utc).year
    span = re.search(r"\b((?:19|20)\d{2})\s*(?:[-–—/]|to|and)\s*((?:19|20)\d{2}|\d{2})\b", question, re.I)
    years = [int(x) for x in re.findall(r"\b(?:19|20)\d{2}\b", question)]
    if span:
        first, last = int(span[1]), int(span[2])
        if last < 100:
            last += (first // 100) * 100
        parsed = (first, last)
    elif years:
        parsed = (min(years), max(years))
        if len(years) == 1 and re.search(r"\b(since|from|after)\s+" + str(years[0]), question, re.I):
            parsed = (years[0] + (1 if re.search(r"\bafter\b", question, re.I) else 0), current)
        elif len(years) == 1 and re.search(r"\bbefore\s+" + str(years[0]), question, re.I):
            parsed = (1991, years[0] - 1)
    else:
        relative = re.search(r"\blast\s+(\d{1,2})\s+years?\b", question, re.I)
        parsed = (current - int(relative[1]) + 1, current) if relative else (None, None)
    low, high = start if start is not None else parsed[0], end if end is not None else parsed[1]
    if low is not None and not 1991 <= low <= current:
        raise ValueError("First-submission start year is outside the supported range")
    if high is not None and not 1991 <= high <= current:
        raise ValueError("First-submission end year is outside the supported range")
    if low is not None and high is not None and low > high:
        raise ValueError("Start year must not follow end year")
    return {"start_year": low, "end_year": high, "date_basis": "first_submission"}


def search_query(keywords, filters):
    """Quote bounded phrases so model text cannot inject arXiv query operators."""
    if not 1 <= len(keywords) <= 8:
        raise ValueError("Provide between one and eight search phrases")
    phrases = []
    for value in keywords:
        if not isinstance(value, str) or not value.strip() or len(value) > 100 or any(c in value for c in '\x00\r\n"\\'):
            raise ValueError("Invalid arXiv search phrase")
        phrases.append('all:"' + value.strip() + '"')
    query = "(" + " OR ".join(phrases) + ")"
    if filters.get("start_year") or filters.get("end_year"):
        low = filters.get("start_year") or 1991
        high = filters.get("end_year") or datetime.now(timezone.utc).year
        query += f" AND submittedDate:[{low}01010000 TO {high}12312359]"
    return query


@contextmanager
def source_slot():
    """Serialize arXiv connections across API/workers and separate starts by 3s."""
    connection = redis.Redis.from_url(CONFIG.CELERY_BROKER_URL, socket_connect_timeout=3, socket_timeout=3)
    try:
        with connection.lock("openpaper:arxiv:connection", timeout=90, blocking_timeout=8):
            last = float(connection.get("openpaper:arxiv:last-request") or 0)
            wait = max(0, min(3, 3 - (time.time() - last)))
            if wait:
                time.sleep(wait)
            connection.set("openpaper:arxiv:last-request", time.time())
            yield
    finally:
        connection.close()


class ArxivClient:
    """Read only the official API/PDF endpoints with bounded content and redirects."""

    def __init__(self, *, session=None, gate=source_slot):
        """Allow transport fixtures without introducing configurable remote hosts."""
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.gate = gate

    @contextmanager
    def response(self, url, *, params=None, pdf_id=None):
        """Validate every redirect before opening it; never use automatic redirects."""
        for _ in range(3):
            target = urlsplit(url)
            if target.scheme != "https" or target.hostname not in HOSTS or target.port not in (None, 443) or target.username or target.password or target.fragment:
                raise ArxivError("Rejected arXiv network target")
            if pdf_id and (target.path.removesuffix(".pdf") != "/pdf/" + pdf_id or target.query):
                raise ArxivError("Rejected redirect to a different arXiv version")
            if not pdf_id and target.path != "/api/query":
                raise ArxivError("Rejected metadata redirect")
            with self.gate():
                with self.session.get(url, params=params, headers={"User-Agent": CONFIG.ARXIV_USER_AGENT},
                    timeout=(5, CONFIG.ARXIV_REQUEST_TIMEOUT), stream=True, allow_redirects=False) as reply:
                    if reply.status_code in {301, 302, 303, 307, 308}:
                        url = urljoin(url, reply.headers.get("Location", ""))
                        params = None
                        continue
                    if reply.status_code != 200:
                        raise ArxivError(f"arXiv returned HTTP {reply.status_code}", retryable=reply.status_code in {429, 500, 502, 503, 504})
                    yield reply
                    return
        raise ArxivError("Too many arXiv redirects")

    def search(self, keywords, filters):
        """Return bounded metadata, verifying first-submission years after parsing."""
        params = {"search_query": search_query(keywords, filters), "start": 0, "max_results": CONFIG.ARXIV_SEARCH_LIMIT, "sortBy": "relevance", "sortOrder": "descending"}
        return self._feed(params, filters)

    def resolve_versions(self, identifiers):
        """Look up canonical versions of identifiers obtained from paper metadata."""
        if not identifiers:
            return []
        for identifier in identifiers:
            version_id(re.sub(r"v\d+$", "", identifier) + "v1")
        return self._feed({"id_list": ",".join(identifiers), "max_results": len(identifiers)}, {}, limit=len(identifiers))

    def _feed(self, params, filters, *, limit=None):
        with self.response("https://export.arxiv.org/api/query", params=params) as reply:
            blocks, size = [], 0
            for block in reply.iter_content(65536):
                size += len(block)
                if size > 2 * 1024 * 1024:
                    raise ArxivError("arXiv metadata response is too large")
                blocks.append(block)
        return self.parse_feed(b"".join(blocks), filters, limit=limit)

    @staticmethod
    def parse_feed(content, filters, *, limit=None):
        """Reject unsafe XML and malformed IDs; ignore externally supplied PDF URLs."""
        if b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper():
            raise ArxivError("Unsafe metadata XML")
        root = etree.fromstring(content, parser=etree.XMLParser(resolve_entities=False, no_network=True))
        if root.tag != "{http://www.w3.org/2005/Atom}feed":
            raise ArxivError("arXiv returned invalid metadata")
        papers, seen = [], set()
        for entry in root.findall("a:entry", ATOM):
            raw = entry.findtext("a:id", "", ATOM)
            if "/api/errors" in raw:
                raise ArxivError("arXiv rejected the metadata query")
            target = urlsplit(raw)
            if target.hostname not in HOSTS or not target.path.startswith("/abs/"):
                continue
            try:
                identifier = version_id(target.path.removeprefix("/abs/"))
                published = datetime.fromisoformat(entry.findtext("a:published", "", ATOM).replace("Z", "+00:00"))
                updated = datetime.fromisoformat(entry.findtext("a:updated", "", ATOM).replace("Z", "+00:00"))
            except ValueError:
                continue
            if published.tzinfo is None or updated.tzinfo is None or identifier in seen:
                continue
            published, updated = published.astimezone(timezone.utc), updated.astimezone(timezone.utc)
            if filters.get("start_year") and published.year < filters["start_year"] or filters.get("end_year") and published.year > filters["end_year"]:
                continue
            title = " ".join(entry.findtext("a:title", "", ATOM).split())[:1000]
            if not title:
                continue
            seen.add(identifier)
            papers.append({"arxiv_id": identifier, "title": title,
                "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split())[:8000],
                "authors": [" ".join(a.findtext("a:name", "", ATOM).split())[:200] for a in entry.findall("a:author", ATOM)][:100],
                "published": published.isoformat(), "updated": updated.isoformat(), **paper_urls(identifier)})
            if len(papers) >= (limit or CONFIG.ARXIV_SEARCH_LIMIT):
                break
        return papers

    def download(self, identifier, destination: Path):
        """Stage only a size-bounded PDF for an exact approved version, atomically."""
        url = paper_urls(identifier)["pdf_url"]
        partial = destination.with_suffix(".part")
        destination.parent.mkdir(parents=True, exist_ok=True)
        started, size, header = time.monotonic(), 0, b""
        try:
            with self.response(url, pdf_id=identifier) as reply:
                kind = reply.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if kind not in {"application/pdf", "application/octet-stream"}:
                    raise ArxivError("arXiv did not return a PDF")
                with partial.open("wb") as output:
                    for block in reply.iter_content(65536):
                        size += len(block)
                        header = (header + block)[:5]
                        if size > CONFIG.MAX_UPLOAD_MB * 1024 * 1024 or time.monotonic() - started > 60:
                            raise ArxivError("Paper exceeds acquisition size/time limit")
                        output.write(block)
            if header != b"%PDF-":
                raise ArxivError("Downloaded content is not a valid PDF")
            partial.replace(destination)
        finally:
            partial.unlink(missing_ok=True)

    def close(self):
        """Release HTTP transport resources after a search or acquisition operation."""
        self.session.close()
