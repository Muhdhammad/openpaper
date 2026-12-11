"""Validated, read-only tool contracts with no model-controlled identity."""

from pydantic import BaseModel, ConfigDict, Field
from uuid import UUID
from typing import Annotated, Literal


class InspectLibrary(BaseModel):
    """List a bounded page of ready papers within the run's authorized scope."""

    model_config = ConfigDict(extra="forbid")
    title_contains: str = Field(default="", max_length=120)
    limit: int = Field(default=20, ge=1, le=30)


class AskLibrary(BaseModel):
    """Ask the existing RAG service, optionally narrowing the selected papers."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=12000)
    document_ids: list[UUID] | None = Field(default=None, max_length=100)
    top_k: int = Field(default=10, ge=1, le=30)


TOOLS = {
    "inspect_library": (InspectLibrary, "Inspect ready paper titles, IDs and chunk counts in the user's selected library. This does not search the web or read paper contents."),
    "ask_library": (AskLibrary, "Answer a research question using the selected ready papers through hybrid retrieval and reranking. Use the user's complete question, including constraints. Optional document_ids can only narrow the server-selected scope. The returned answer is delivered directly to the user."),
}


class SearchArxiv(BaseModel):
    """Supply search phrases only; the server preserves the user's year filters."""

    model_config = ConfigDict(extra="forbid")
    keywords: list[str] = Field(min_length=1, max_length=8)


class DiscoveryAssessment(BaseModel):
    """Assess metadata against the original request, with one optional revision."""

    model_config = ConfigDict(extra="forbid")
    adequate: bool
    relevant_ids: list[str] = Field(max_length=40)
    gaps: list[str] = Field(default_factory=list, max_length=5)
    revised_keywords: list[str] = Field(default_factory=list, max_length=8)


class EvidenceAssessment(BaseModel):
    """Check requested coverage and suggest a bounded retrieval correction."""

    model_config = ConfigDict(extra="forbid")
    adequate: bool
    claim_review: Literal["supported", "unsupported", "not_applicable"] | None = None
    verified_citation_ids: list[Annotated[int, Field(strict=True, ge=1)]] = Field(default_factory=list, max_length=60)
    gaps: list[str] = Field(default_factory=list, max_length=5)
    revised_question: str = Field(default="", max_length=12000)
    focus_document_ids: list[UUID] = Field(default_factory=list, max_length=100)


DISCOVERY_TOOLS = {
    "search_arxiv": (SearchArxiv, "Discover arXiv papers using concise topic phrases. Works with an empty library. The server enforces the user's first-submission year filters. Results are metadata only; downloads require human selection and approval."),
}


class SearchPapers(BaseModel):
    """Plan the academic query, web search phrases and one-hop citation expansion."""

    model_config = ConfigDict(extra="forbid")
    keywords: list[Annotated[str, Field(min_length=1, max_length=100)]] = Field(min_length=1, max_length=8)
    seed_title: str | None = Field(default=None, min_length=1, max_length=300)
    directions: list[Literal["citations", "references"]] = Field(default_factory=lambda: ["citations", "references"], max_length=2)


PAPER_TOOLS = {"search_papers": (SearchPapers,
    "Search the user's ready Library and available scholarly providers. Use the first phrase as the main academic search query. "
    "Follow citations for later work and references for earlier work. Supply seed_title for a named work "
    "whose citations or references the user requests. Use both directions for a general literature search.")}
