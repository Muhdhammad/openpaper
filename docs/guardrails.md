# OpenPaper guardrails

## Inputs and access

- **Sign-in and ownership.** The API checks signed Clerk sessions and resolves access from the verified user. Chats, papers, jobs, bookmarks, and research runs are scoped to their owner. [Authentication](../src/core/auth.py) · [API routes](../app.py)
- **Bounded requests.** The API validates IDs, paper selections, question length, and retrieval count. Per-user limits bound questions and uploads. A chat can have one active answer at a time, and a retry can replay a compatible saved turn. [Request models](../app.py) · [Limits](../src/core/config.py) · [Turn reservation](../src/conversations.py)
- **PDF uploads.** Uploads require a `.pdf` filename, a PDF header, and a size within the configured limit. The server generates the storage path. A worker verifies the file hash and index generation before marking a paper ready. Private PDF previews use `no-store`. [Upload and preview](../app.py) · [Ingestion worker](../src/workers/worker.py)

## Retrieval and tools

- **Paper scope.** Search uses only authorized, ready index generations. Retrieval checks returned IDs before passing text to the reranker or answer model. An empty scope returns no passages. Public sources are checked again before publication. [Retriever](../src/retrieval/retriever.py) · [Source checks](../src/retrieval/guardrails.py)
- **Scoped history.** An earlier turn can inform a follow-up only if its recorded index generations are still in scope. Older turns without scope metadata remain visible in chat and are excluded from model history. Internal generation IDs stay out of the chat response. [Chat history](../src/conversations.py)
- **Untrusted content.** Answer generation and query rewriting send system instructions separately from the current question, history, and passages. The Research controller and reviewer are told to treat paper text, metadata, drafts, and tool data as untrusted. This reduces the chance of following embedded instructions. [RAG prompts](../src/retrieval/rag_engine.py) · [Gemini](../src/providers/gemini.py) · [DeepSeek](../src/providers/deepseek.py)
- **Research tools.** The server allowlists tools, validates arguments, and rechecks ownership, readiness, cancellation, and the deadline. Model and tool budgets bound each run. Saved tool results support replay without repeating completed work. [Tool contracts](../src/agent/contracts.py) · [Research service](../src/agent/service.py)
- **Discovery and downloads.** The server preserves search year filters and checks returned candidate IDs. Import requires a user action on stored results. The worker downloads verified arXiv versions from approved hosts and checks redirects, response type, size, and the PDF signature. [Discovery review](../src/agent/workflows.py) · [Approval](../src/discovery/publications.py) · [arXiv transport](../src/discovery/arxiv.py)

## Answers

- **Grounding and citations.** The answer prompt asks for passage-backed claims and explicit evidence gaps. Inline markers resolve only against the current answer's sources. Public results include a bounded excerpt and paper location. [Answer and sources](../src/retrieval/rag_engine.py) · [Citation rendering](../frontend/src/inlineCitations.js)
- **Quick Answer streaming.** The server checks a nonempty source list before sending answer deltas. Empty or failed retrieval cannot produce a paper-backed stream. Quick Answer uses the grounding prompt and source checks. [Streaming route](../app.py)
- **Research claim review.** With evidence review enabled, the reviewer checks the coverage of the question and whether key numbers and comparisons match the passages cited in the draft. The server checks reported citation IDs against the passages sent for review. Research can retrieve once more and withholds a draft with unresolved key claims. Verification is model-based and covers the passages retrieved for this turn. [Evidence review](../src/agent/workflows.py) · [Review schema](../src/agent/contracts.py)
