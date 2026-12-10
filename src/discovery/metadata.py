"""Match an owned PDF to bibliographic records using only its identifiers or title."""

from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote

from lxml import etree
import pypdfium2 as pdfium

from src.core.config import CONFIG
from src.discovery.paper_search import DiscoveryResult, PaperDiscovery, SCHOLAR_ID, _arxiv_base, paper_doi

_TEI = {"t": "http://www.tei-c.org/ns/1.0"}
_ARXIV_DOI_PREFIX = "10.48550/arxiv."
_YEAR_PREFIX = re.compile(r"^((?:19|20)\d\d)[-_]\s*")


def _clean(value, limit=1000):
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _title_key(title):
    text = unicodedata.normalize("NFKD", _clean(title)).casefold()
    return "".join(char for char in text if char.isalnum())


def _artifact(raw_path, root, owner_id):
    if not raw_path:
        return None
    root = root.resolve()
    owner_dir = root / sha256(owner_id.encode()).hexdigest()[:24]
    path = (root / raw_path).resolve()
    return path if path.is_relative_to(owner_dir) and path.is_file() else None


def _read_headers(owner_id, pdf_path, artifacts):
    """Use already-generated extraction headers and the PDF's embedded metadata."""
    titles, authors, doi = [], [], None
    tei = _artifact(artifacts.get("tei"), CONFIG.PROCESSED_DIR, owner_id)
    if tei:
        try:
            parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
            root = etree.parse(str(tei), parser)
            if not root.docinfo.doctype:
                title = root.xpath("string((/t:TEI/t:teiHeader/t:fileDesc/t:titleStmt/t:title)[1])", namespaces=_TEI)
                titles.append(title)
                doi = paper_doi(root.xpath(
                    "string((/t:TEI/t:teiHeader/t:fileDesc/t:sourceDesc//t:idno[@type='DOI' or @type='doi'])[1])",
                    namespaces=_TEI,
                ))
                authors = root.xpath("/t:TEI/t:teiHeader/t:fileDesc/t:sourceDesc//t:analytic/t:author//t:surname/text()",
                                     namespaces=_TEI)
        except (OSError, etree.XMLSyntaxError):
            pass
    document = _artifact(artifacts.get("json"), CONFIG.PROCESSED_DIR, owner_id)
    if document:
        try:
            with document.open("rb") as fh:
                raw = fh.read(16 * 1024 * 1024 + 1)
            if len(raw) <= 16 * 1024 * 1024:
                parsed = json.loads(raw)
                titles.extend(node.get("text") for node in parsed.get("texts", [])
                              if node.get("label") == "title" and any(p.get("page_no") == 1 for p in node.get("prov", [])))
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    pdf_path = _artifact(pdf_path, CONFIG.UPLOAD_DIR, owner_id)
    if pdf_path and pdf_path.suffix.lower() == ".pdf":
        try:
            with pdfium.PdfDocument(pdf_path) as pdf:
                titles.append(pdf.get_metadata_value("Title"))
        except (OSError, pdfium.PdfiumError, ValueError):
            pass
    return titles, authors, doi


def _arxiv_row(row):
    return {
        "title": row["title"], "abstract": row["abstract"], "year": int(row["published"][:4]),
        "authors": [{"name": name} for name in row["authors"]], "venue": "arXiv", "publisher": "arXiv",
        "arxiv_id": row["arxiv_id"], "first_submitted": row["published"],
        "externalIds": {"ArXiv": _arxiv_base(row["arxiv_id"])},
    }


def lookup_metadata(card, owner_id, pdf_path, artifacts):
    raw_name = re.sub(r"\.pdf$", "", card["file_name"], flags=re.I)
    filename = re.sub(r"^(?:19|20)\d\d[-_]\s*", "", raw_name).replace("_", " ")
    local_titles, local_authors, local_doi = _read_headers(owner_id, pdf_path, artifacts)
    doi = paper_doi(card.get("doi")) or local_doi
    arxiv_hint = card.get("arxiv_id") or raw_name.removeprefix("arXiv:")
    arxiv = _arxiv_base(arxiv_hint)
    if doi and doi.startswith(_ARXIV_DOI_PREFIX):
        arxiv = arxiv or _arxiv_base(doi.removeprefix(_ARXIV_DOI_PREFIX))
    titles = list(dict.fromkeys(_clean(title) for title in [card.get("title"), *local_titles, filename]
                                if len(_title_key(title)) >= 15 and not _arxiv_base(title)))
    keys = {_title_key(title) for title in titles}
    surnames = {_title_key(name.split()[-1]) for name in [*(card.get("authors") or []), *local_authors] if name.strip()}
    year_prefix = _YEAR_PREFIX.match(raw_name)
    year_hint = card.get("year") or (int(year_prefix[1]) if year_prefix else None)

    def candidate_id(row):
        external = row.get("externalIds") or {}
        return paper_doi(external.get("DOI")), _arxiv_base(external.get("ArXiv"))

    def matches(row):
        if not isinstance(row, dict) or not _clean(row.get("title")):
            return False
        row_doi, row_arxiv = candidate_id(row)
        if doi or arxiv:
            return bool(doi and row_doi == doi or arxiv and row_arxiv == arxiv)
        if _title_key(row.get("title")) not in keys:
            return False
        if type(year_hint) is int and type(row.get("year")) is int and abs(year_hint - row["year"]) > 1:
            return False
        names = [_clean(author.get("name")) for author in row.get("authors") or []]
        row_surnames = {_title_key(name.split()[-1]) for name in names if name}
        return not surnames or not row_surnames or bool(surnames & row_surnames)

    if not (doi or arxiv or titles):
        return {}
    query = titles[0][:300] if titles else ""
    lookup_doi = doi or (f"{_ARXIV_DOI_PREFIX}{arxiv}" if arxiv else None)
    result = DiscoveryResult()
    client = PaperDiscovery()
    try:
        crossref = result.collect("Crossref", lambda: client._crossref_search(query, None, None, 5, doi=lookup_doi))
        openalex = result.collect("OpenAlex", lambda: client._openalex_search(query, None, None, 5, doi=lookup_doi))
        scholar = result.collect("Semantic Scholar", lambda: client.bibliographic_scholar(query, doi, arxiv)) \
            if (CONFIG.SEMANTIC_SCHOLAR_API_KEY or "").strip() else []
        candidates = [(provider, row) for provider, rows in (
            ("Crossref", crossref), ("OpenAlex", openalex), ("Semantic Scholar", scholar),
        ) for row in rows if matches(row)]
        if arxiv or (not candidates and not doi and titles):
            rows = result.collect("arXiv", lambda: client.arxiv.resolve_versions([arxiv_hint if _arxiv_base(arxiv_hint) else arxiv])
                                  if arxiv else client.arxiv.search([query], {}))
            arxiv_rows = [("arXiv", row) for item in rows if matches(row := _arxiv_row(item))]
            if arxiv:
                candidates = arxiv_rows + candidates
            else:
                candidates.extend(arxiv_rows)
    finally:
        client.close()

    identifiers = [candidate_id(row) for _, row in candidates]
    if not doi and not arxiv:
        dois = {value for value, _ in identifiers if value}
        arxiv_ids = {value for _, value in identifiers if value}
        if len(dois) > 1 or len(arxiv_ids) > 1:
            return {}
    if not candidates:
        return {}
    metadata = {}
    for provider, row in candidates:
        row_doi, row_arxiv = candidate_id(row)
        year = row.get("year")
        fields = {
            "title": _clean(row["title"]), "authors": [_clean(author.get("name"), 200)
                for author in (row.get("authors") or [])[:100] if _clean(author.get("name"))],
            "abstract": _clean(row.get("abstract"), 8000), "year": year if type(year) is int and 1600 <= year <= 2100 else None,
            "venue": _clean(row.get("venue"), 500), "publisher": _clean(row.get("publisher"), 500),
            "doi": doi or row_doi, "arxiv_id": row.get("arxiv_id") or row_arxiv, "first_submitted": row.get("first_submitted"),
        }
        for field, value in fields.items():
            if value:
                metadata.setdefault(field, value)
        scholar_id = row.get("paperId") or ""
        if provider == "Semantic Scholar" and SCHOLAR_ID.fullmatch(scholar_id):
            metadata.setdefault("abstract_url", f"https://www.semanticscholar.org/paper/{scholar_id}")
    for provider in ("OpenAlex", "Semantic Scholar", "Crossref"):
        count = next((row["citationCount"] for source, row in candidates if source == provider
                      and type(row.get("citationCount")) is int and row["citationCount"] >= 0), None)
        if count is not None:
            metadata.update(citation_count=count, citation_source=provider)
            break
    if metadata.get("doi"):
        metadata["abstract_url"] = "https://doi.org/" + quote(metadata["doi"], safe="/")
    elif metadata.get("arxiv_id"):
        metadata["abstract_url"] = "https://arxiv.org/abs/" + metadata["arxiv_id"]
    metadata["metadata_sources"] = list(dict.fromkeys(provider for provider, _ in candidates))
    return metadata
