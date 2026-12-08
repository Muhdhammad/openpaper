"""Structure-aware, token-bounded chunking for research papers."""

from __future__ import annotations

from hashlib import sha256
import logging
from uuid import NAMESPACE_URL, uuid5

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc import DoclingDocument
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.core.config import CONFIG

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.chunking")


def _stable_id(value: str) -> str:
    return str(uuid5(NAMESPACE_URL, value))


class ResearchPaperChunker:
    """Use Docling hierarchy first, then enforce the embedding token limit."""

    def __init__(
        self,
        model_name: str = CONFIG.EMBEDDING_MODEL,
        max_tokens: int = CONFIG.CHUNK_MAX_TOKENS,
        merge_peers: bool = True,
    ):
        tokenizer_kwargs = {
            "trust_remote_code": True,
            "cache_dir": CONFIG.EMBEDDING_CACHE_FOLDER,
        }
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True,
                **tokenizer_kwargs,
            )
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer(
                tokenizer=tokenizer,
                max_tokens=max_tokens,
            ),
            merge_peers=merge_peers,
            always_emit_headings=True,
        )

    def create_chunks(
        self,
        document: DoclingDocument,
        document_id: str,
        file_name: str,
    ) -> list[Document]:
        """Emit searchable chunks with stable IDs, heading context and provenance.

        Accepts native Docling extraction or Grobid's normalized DoclingDocument;
        no parser-specific ranking, embedding or splitting branch is introduced.
        """
        raw_chunks = list(self.chunker.chunk(dl_doc=document))
        chunks: list[Document] = []

        for index, chunk in enumerate(raw_chunks):
            searchable_text = self.chunker.contextualize(chunk).strip()
            if not searchable_text:
                continue

            headings = list(chunk.meta.headings or [])
            labels: list[str] = []
            pages: list[int] = []
            boxes: list[dict] = []
            refs: list[str] = []

            for item in chunk.meta.doc_items:
                label = item.label.value if hasattr(item.label, "value") else str(item.label)
                if label not in labels:
                    labels.append(label)
                refs.append(item.self_ref)
                for provenance in item.prov:
                    pages.append(provenance.page_no)
                    left, top, right, bottom = provenance.bbox.as_tuple()
                    boxes.append({
                        "page": provenance.page_no,
                        "bbox": [left, top, right, bottom],
                    })

            element_type = self._element_type(labels)
            parent_key = " > ".join(headings) or "document-root"
            parent_id = _stable_id(f"{document_id}:section:{parent_key}")
            content_hash = sha256(searchable_text.encode("utf-8")).hexdigest()
            chunk_id = _stable_id(f"{document_id}:chunk:{index}:{content_hash}")

            chunks.append(Document(
                page_content=searchable_text,
                metadata={
                    "id": chunk_id,
                    "document_id": document_id,
                    "doc_id": document_id,  # legacy compatibility
                    "file_name": file_name,
                    "chunk_index": index,
                    "content_hash": content_hash,
                    "parent_id": parent_id,
                    "section_path": headings,
                    "section": " > ".join(headings),
                    "element_type": element_type,
                    "element_labels": labels,
                    "page_start": min(pages) if pages else None,
                    "page_end": max(pages) if pages else None,
                    "bounding_boxes": boxes,
                    "doc_item_refs": refs,
                    "chunk_tokens": len(self.tokenizer.encode(searchable_text)),
                    "raw_text": chunk.text,
                },
            ))

        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = index
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.metadata["previous_chunk_id"] = (
                chunks[index - 1].metadata["id"] if index else None
            )
            chunk.metadata["next_chunk_id"] = (
                chunks[index + 1].metadata["id"] if index + 1 < len(chunks) else None
            )

        logger.info("Created %d structure-aware chunks for %s", len(chunks), file_name)
        return chunks

    @staticmethod
    def _element_type(labels: list[str]) -> str:
        label_set = set(labels)
        if "table" in label_set:
            return "table"
        if "picture" in label_set:
            return "figure"
        if "formula" in label_set:
            return "equation"
        return "text"


class MarkdownChunking:
    """Legacy Markdown adapter with heading context and a hard size limit."""

    def __init__(
        self,
        chunker: str = "heading",
        embed_model=None,
        breakpoint_threshold: int = 85,
        min_chunk_size: int = 50,
        max_chunk_size: int = 2800,
    ):
        del embed_model, breakpoint_threshold, min_chunk_size
        if chunker not in {"heading", "semantic"}:
            raise ValueError("chunker must be 'heading' or 'semantic'")
        self.heading_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header 1"),
                ("##", "Header 2"),
                ("###", "Header 3"),
                ("####", "Header 4"),
            ],
            strip_headers=False,
        )
        self.size_splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_chunk_size,
            chunk_overlap=min(300, max_chunk_size // 6),
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def create_chunks(self, markdown_text: str, doc_id: str, file_name: str) -> list[Document]:
        if not markdown_text.strip():
            return []
        heading_chunks = self.heading_splitter.split_text(markdown_text)
        chunks = self.size_splitter.split_documents(heading_chunks)
        total = len(chunks)
        for index, chunk in enumerate(chunks):
            headings = [
                chunk.metadata[key]
                for key in ("Header 1", "Header 2", "Header 3", "Header 4")
                if chunk.metadata.get(key)
            ]
            heading_prefix = " > ".join(headings)
            if heading_prefix and heading_prefix not in chunk.page_content[:300]:
                chunk.page_content = f"Section: {heading_prefix}\n\n{chunk.page_content}"
            content_hash = sha256(chunk.page_content.encode("utf-8")).hexdigest()
            chunk.metadata.update({
                "id": _stable_id(f"{doc_id}:chunk:{index}:{content_hash}"),
                "document_id": doc_id,
                "doc_id": doc_id,
                "file_name": file_name,
                "chunk_index": index,
                "total_chunks": total,
                "section_path": headings,
                "section": heading_prefix,
                "element_type": "text",
                "content_hash": content_hash,
            })
        return chunks
