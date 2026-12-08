"""Grobid full-text extraction and a TEI-to-Docling compatibility adapter.

Only Grobid performs PDF extraction here. Constructing a DoclingDocument does
not run Docling models; it preserves the existing structural chunking contract.
Unsupported visual/OCR features are reported rather than silently invented.
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import time
from urllib.parse import urlsplit
from typing import TYPE_CHECKING

from docling_core.types.doc import (
    BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem, Size,
    TableCell, TableData,
)
from lxml import etree
import requests

from src.core.config import CONFIG
from src.utils import file_sha256, write_json_atomically as _write_json_atomically

if TYPE_CHECKING:
    from src.processing.preprocessing import ProcessedDocument

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.grobid")
NS = {"t": "http://www.tei-c.org/ns/1.0"}


class GrobidError(RuntimeError):
    """Report service, input, or TEI conversion failures without hiding fallback."""


class GrobidClient:
    """Send one bounded full-text request; whole-paper retries belong to workers."""

    def __init__(self, session: requests.Session | None = None):
        """Use the configured trusted service URL, never a user-supplied target."""
        self.url = CONFIG.GROBID_URL.rstrip("/")
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("GROBID_URL must be an HTTP(S) service base URL")
        self.session = session

    def extract(self, pdf_path: Path) -> bytes:
        """Upload a PDF and return size-limited TEI with consolidation disabled."""
        parameters = [("consolidateHeader", "0"), ("consolidateCitations", "0")]
        parameters += [("teiCoordinates", name) for name in ("title", "head", "p", "figure", "formula", "biblStruct")]
        limit = CONFIG.GROBID_MAX_TEI_MB * 1024 * 1024
        session = self.session or requests.Session()
        try:
            with Path(pdf_path).open("rb") as handle:
                with session.post(
                    f"{self.url}/api/processFulltextDocument",
                    files={"input": (Path(pdf_path).name, handle, "application/pdf")},
                    data=parameters,
                    headers={"Accept": "application/xml"},
                    timeout=(CONFIG.GROBID_CONNECT_TIMEOUT, CONFIG.GROBID_TIMEOUT),
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    if response.status_code == 204:
                        raise GrobidError("Grobid extracted no content; use Docling for scanned/image-only PDFs")
                    if response.status_code != 200:
                        raise GrobidError(f"Grobid service returned HTTP {response.status_code}")
                    blocks, size = [], 0
                    for block in response.iter_content(chunk_size=65536):
                        size += len(block)
                        if size > limit:
                            raise GrobidError("Grobid TEI exceeds GROBID_MAX_TEI_MB")
                        blocks.append(block)
                    return b"".join(blocks)
        except requests.RequestException as exc:
            # Keep the original exception for the CLI's existing transient classifier.
            raise GrobidError(f"Grobid request failed ({type(exc).__name__})") from exc
        finally:
            if self.session is None:
                session.close()


def _text(node) -> str:
    """Retain inline citation/formula text while normalizing XML whitespace."""
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def _provenance(node, text: str, document: DoclingDocument) -> list[ProvenanceItem]:
    """Translate validated Grobid (page, x, y, width, height) rectangles."""
    coordinates = node.get("coords")
    if not coordinates:
        coordinates = ";".join(node.xpath(".//*[@coords]/@coords"))
    result = []
    for rectangle in (coordinates or "").split(";"):
        try:
            values = rectangle.split(",")
            if len(values) != 5:
                continue
            page = int(values[0])
            left, top, width, height = map(float, values[1:])
            if page not in document.pages or not all(map(math.isfinite, (left, top, width, height))):
                continue
            if min(left, top, width, height) < 0:
                continue
            result.append(ProvenanceItem(
                page_no=page,
                bbox=BoundingBox(l=left, t=top, r=left + width, b=top + height),
                charspan=(0, len(text)),
            ))
        except (ValueError, TypeError):
            continue
    return result


def tei_to_document(tei: bytes, name: str, page_sizes: list[tuple[float, float]]) -> tuple[DoclingDocument, list[str]]:
    """Normalize TEI sections, tables, captions and equations for HybridChunker.

    Page dimensions come from the source PDF; only reported coordinates become
    provenance. DTDs/entities are forbidden, and XML network access is disabled.
    """
    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False, remove_comments=True, remove_pis=True)
    try:
        root = etree.fromstring(tei, parser=parser)
    except etree.XMLSyntaxError as exc:
        raise GrobidError("Grobid returned malformed TEI XML") from exc
    if root.getroottree().docinfo.doctype:
        raise GrobidError("Grobid TEI must not contain a DTD or entity declarations")
    if root.tag != f"{{{NS['t']}}}TEI":
        raise GrobidError("Grobid response is not a TEI document")

    document = DoclingDocument(name=name)
    for number, (width, height) in enumerate(page_sizes, start=1):
        document.add_page(page_no=number, size=Size(width=width, height=height))
    warnings = []

    def add_text(node, parent=None, label=DocItemLabel.PARAGRAPH, value=None):
        """Append one searchable item, retaining all available page rectangles."""
        text = _text(node) if value is None else value
        if not text:
            return None
        prov = _provenance(node, text, document)
        item = document.add_text(label=label, text=text, parent=parent, prov=prov[0] if prov else None)
        item.prov.extend(prov[1:])
        return item

    def heading(node, parent, level, value=None):
        """Use structural nesting rather than guessing hierarchy from numbering."""
        text = value or _text(node)
        if not text:
            return parent
        prov = _provenance(node, text, document)
        item = document.add_heading(text=text, level=min(level, 100), parent=parent, prov=prov[0] if prov else None)
        item.prov.extend(prov[1:])
        return item

    def figure(node, parent):
        """Preserve table cells when supplied and captions without inventing pixels."""
        caption_text = " ".join(_text(child) for child in node if etree.QName(child).localname in {"head", "label", "figDesc"}).strip()
        caption = add_text(node, parent, DocItemLabel.CAPTION, caption_text) if caption_text else None
        prov = _provenance(node, _text(node), document)
        rows = node.findall("t:table/t:row", NS)
        if node.get("type") == "table" or rows:
            cell_rows = [row.findall("t:cell", NS) for row in rows]
            supported = bool(cell_rows) and all(cell_rows) and all(
                cell.get("cols", "1") == "1" and cell.get("rows", "1") == "1"
                for cells in cell_rows for cell in cells
            )
            if supported:
                columns = max(map(len, cell_rows))
                cells = [TableCell(
                    text=_text(cell),
                    start_row_offset_idx=r, end_row_offset_idx=r + 1,
                    start_col_offset_idx=c, end_col_offset_idx=c + 1,
                    column_header=rows[r].get("role") == "label" or cell.get("role") == "label",
                ) for r, row in enumerate(cell_rows) for c, cell in enumerate(row)]
                item = document.add_table(data=TableData(num_rows=len(rows), num_cols=columns, table_cells=cells), caption=caption, parent=parent, prov=prov[0] if prov else None)
            else:
                warnings.append("A Grobid table lacked a supported cell grid; retained as unstructured text.")
                raw_rows = " ; ".join(" | ".join(_text(cell) for cell in cells) for cells in cell_rows)
                add_text(node, parent, value="Table (unstructured): " + (raw_rows or _text(node)))
                return
        else:
            item = document.add_picture(caption=caption, parent=parent, prov=prov[0] if prov else None)
        item.prov.extend(prov[1:])

    def walk(node, parent=None, level=1):
        """Walk supported blocks once; inline nodes stay inside their paragraph."""
        tag = etree.QName(node).localname
        if tag == "div":
            head = node.find("t:head", NS)
            section = heading(head, parent, level) if head is not None else parent
            for child in node:
                if child is not head:
                    walk(child, section, level + (head is not None))
        elif tag == "figure":
            figure(node, parent)
        elif tag in {"p", "note", "item", "formula", "head"}:
            label = DocItemLabel.FORMULA if tag == "formula" else DocItemLabel.PARAGRAPH
            add_text(node, parent, label)
        elif tag == "biblStruct":
            raw = node.find(".//t:note[@type='raw_reference']", NS)
            value = _text(raw) if raw is not None else " ".join(" ".join(node.itertext()).split())
            add_text(node, parent, value=value)
        else:
            for child in node:
                if isinstance(child.tag, str):
                    walk(child, parent, level)

    title = root.find("t:teiHeader/t:fileDesc/t:titleStmt/t:title", NS)
    if title is not None:
        add_text(title, label=DocItemLabel.TITLE)
    abstract = root.find("t:teiHeader/t:profileDesc/t:abstract", NS)
    if abstract is not None:
        section = heading(abstract, None, 1, "Abstract")
        if len(abstract):
            walk(abstract, section)
        else:
            add_text(abstract, section)
    for location in ("t:text/t:body", "t:text/t:back"):
        container = root.find(location, NS)
        if container is not None:
            walk(container)
    if not any(item.text.strip() and item.label != DocItemLabel.TITLE for item in document.texts):
        raise GrobidError("Grobid produced no searchable body text; try Docling")
    return document, list(dict.fromkeys(warnings))


def _pdf_page_sizes(pdf) -> list[tuple[float, float]]:
    """Read an open PDFium document's dimensions, closing every acquired page."""
    page_sizes = []
    for number in range(len(pdf)):
        page = pdf[number]
        try:
            page_sizes.append(page.get_size())
        finally:
            page.close()
    return page_sizes


def process_pdf(pdf_path: Path, output_root: Path) -> ProcessedDocument:
    """Extract a digital PDF once and save TEI plus compatible JSON/Markdown."""
    import pypdfium2 as pdfium
    from src.processing.preprocessing import (
        ProcessedDocument, _document_stats,
        inspect_text_layer, processed_output_directory,
    )

    started = time.perf_counter()
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"A readable PDF file is required: {pdf_path}")
    document_id = file_sha256(pdf_path)
    output_dir = processed_output_directory(pdf_path, output_root, document_id=document_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "processing.json"
    marker.unlink(missing_ok=True)
    analysis = inspect_text_layer(pdf_path)
    if analysis["pages"] == len(analysis["low_text_pages"]):
        raise GrobidError("Grobid has no OCR: PDF has no reliable text layer; choose PDF_EXTRACTOR=docling")
    with pdfium.PdfDocument(pdf_path) as pdf:
        page_sizes = _pdf_page_sizes(pdf)
    tei = GrobidClient().extract(pdf_path)
    document, warnings = tei_to_document(tei, pdf_path.stem, page_sizes)
    if analysis["low_text_pages"]:
        warnings.append(f"Grobid has no OCR; low-text pages may be incomplete: {analysis['low_text_pages']}")
    for warning in warnings:
        logger.warning(warning)
    markdown_path, json_path = output_dir / "document.md", output_dir / "document.json"
    (output_dir / "document.tei.xml").write_bytes(tei)
    document.save_as_markdown(markdown_path)
    document.save_as_json(json_path)
    stats = _document_stats(document)
    stats.update(
        ocr_enabled=False, low_text_pages=analysis["low_text_pages"], summary_generated=False,
        extraction_warnings=warnings,
        limitations=["No OCR", "No image descriptions", "Formula text is not validated LaTeX", "No AI navigation summary"],
    )
    elapsed = time.perf_counter() - started
    metadata = {
        "schema_version": 1, "complete": True, "document_id": document_id,
        "source_file": pdf_path.name, "completed_at": datetime.now(timezone.utc).isoformat(),
        "processing_seconds": elapsed, "vision_enriched": False, "stats": stats,
    }
    _write_json_atomically(marker, metadata)
    logger.info("Parsed %s with Grobid in %.2fs", pdf_path.name, elapsed)
    return ProcessedDocument(
        document_id=document_id, source_path=pdf_path, output_dir=output_dir,
        markdown_path=markdown_path, json_path=json_path, summary_path=None,
        document=document, stats=stats, processing_seconds=elapsed, vision_enriched=False,
    )
