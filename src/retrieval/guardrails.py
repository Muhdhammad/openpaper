"""Checks shared by retrieval, the answer stream, and Research."""


class DocumentScopeError(ValueError):
    """A retrieval result or source fell outside the authorized paper scope."""


def require_document_scope(document_ids, allowed):
    if allowed is not None and not set(allowed).issuperset(document_ids):
        raise DocumentScopeError("Retrieved content is outside the authorized paper scope")


def public_sources(sources, mapping, references=None):
    require_document_scope((source.get("document_id") for source in sources), mapping)
    result = []
    for source in sources:
        paper_id = mapping[source["document_id"]]
        entry = {**source, "document_id": paper_id}
        if title := (references or {}).get(paper_id, {}).get("title"):
            entry["paper_title"] = title
        result.append(entry)
    return result
