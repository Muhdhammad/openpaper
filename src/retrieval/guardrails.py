"""Checks shared by retrieval, the answer stream, and Research."""


class DocumentScopeError(ValueError):
    """A retrieval result or source fell outside the authorized paper scope."""


def require_document_scope(document_ids, allowed):
    if allowed is not None and not set(allowed).issuperset(document_ids):
        raise DocumentScopeError("Retrieved content is outside the authorized paper scope")


def public_sources(sources, mapping):
    require_document_scope((source.get("document_id") for source in sources), mapping)
    return [{**source, "document_id": mapping[source["document_id"]]} for source in sources]
