"""Owned chat lookup and idempotent generation-turn persistence."""

from datetime import timedelta

from fastapi import HTTPException
from sqlalchemy import select

from src.core.config import CONFIG
from src.workers.jobs import aware, ensure_user
from src.core.models import Chat, Message, Paper, PublicationImport, User, utc_now

_HISTORY_SCOPE = "_history_document_generations"


def _public_scope(snapshot):
    return {key: value for key, value in (snapshot or {}).items() if key != _HISTORY_SCOPE}


def scoped_history(history, document_ids):
    """Reuse completed turns only when their entire prior scope is still allowed."""
    allowed = set(document_ids)
    return [{"role": turn["role"], "content": turn["content"]} for turn in history
            if turn.get(_HISTORY_SCOPE) is not None and allowed.issuperset(turn[_HISTORY_SCOPE])]


def owned_chat(db, chat_id: str, owner_id: str, *, lock: bool = False) -> Chat:
    """Return only an owned conversation; foreign and absent IDs look identical."""
    statement = select(Chat).where(Chat.id == chat_id, Chat.owner_id == owner_id)
    chat = db.scalar(statement.with_for_update() if lock else statement)
    if chat is None:
        raise HTTPException(404, "Chat not found")
    return chat


def chat_payload(chat: Chat) -> dict:
    """Serialize sidebar metadata without fetching all conversation messages."""
    return {"id": chat.id, "title": chat.title, "starred": chat.starred, "updated_at": chat.updated_at.isoformat()}


def paper_citation_metadata(db, papers, *, include_abstracts=False):
    """Read citation metadata from the already authorized paper records."""
    references = {paper.id: {"file_name": paper.file_name} for paper in papers}
    fields = ("title", "abstract") if include_abstracts else ("title",)
    for paper in papers:
        details = paper.bibliographic_metadata or {}
        for field in fields:
            if isinstance(details.get(field), str) and details[field].strip():
                references[paper.id][field] = details[field].strip()
    unresolved = [paper.id for paper in papers if not references[paper.id].get("title")
                  or include_abstracts and not references[paper.id].get("abstract")]
    if unresolved:
        imported = db.execute(select(PublicationImport.document_id, PublicationImport.paper_metadata)
                              .where(PublicationImport.document_id.in_(unresolved),
                                     PublicationImport.owner_id.in_({paper.owner_id for paper in papers}))
                              .order_by(PublicationImport.updated_at.desc())).all()
        for document_id, details in imported:
            for field in fields:
                value = (details or {}).get(field)
                if isinstance(value, str) and value.strip():
                    references[document_id].setdefault(field, value.strip())
    return references


def messages_payload(db, chat_id: str, owner_id: str) -> list[dict]:
    """Return the latest saved messages in chronological order for the UI."""
    messages = db.scalars(select(Message).where(Message.chat_id == chat_id).order_by(Message.created_at.desc(), Message.id.desc()).limit(100)).all()
    missing = {source["document_id"] for message in messages for source in (message.sources or [])
               if source.get("document_id") and not source.get("paper_title")}
    papers = db.scalars(select(Paper).where(Paper.owner_id == owner_id, Paper.id.in_(missing))).all() if missing else []
    references = paper_citation_metadata(db, papers)

    def source_with_title(source):
        title = references.get(source.get("document_id"), {}).get("title")
        return {**source, "paper_title": title} if title and not source.get("paper_title") else source

    return [{"id": m.id, "role": m.role, "text": m.content, "sources": [source_with_title(s) for s in (m.sources or [])],
             "status": m.status, "request_id": m.request_id, "created_at": aware(m.created_at).isoformat(),
             **({"scope": scope} if (scope := _public_scope(m.context_snapshot)) else {})} for m in reversed(messages)]


def reserve_turn(db, owner_id: str, chat_id: str | None, request_id: str, question: str, *,
                 commit: bool = True, replay_document_ids=None):
    """Reserve one turn; graph callers can commit it atomically with a new run."""
    ensure_user(db, owner_id)
    user = db.scalar(select(User).where(User.id == owner_id).with_for_update())
    if chat_id is None:
        chat = Chat(owner_id=owner_id, title=question[:100])
        db.add(chat)
        db.flush()
    else:
        chat = owned_chat(db, chat_id, owner_id, lock=True)
    previous = db.scalar(select(Message).where(Message.chat_id == chat.id, Message.request_id == request_id, Message.role == "assistant"))
    current = db.scalar(select(Message).where(Message.chat_id == chat.id, Message.request_id == request_id, Message.role == "user"))
    if current and current.content != question:
        raise HTTPException(409, "This request ID was already used for a different question")
    if previous:
        scope = (previous.context_snapshot or {}).get(_HISTORY_SCOPE)
        if replay_document_ids is not None and (scope is None or not set(replay_document_ids).issuperset(scope)):
            raise HTTPException(409, "This saved response has a different or unknown paper scope; start a new turn")
        db.commit()
        return chat.id, [], {"answer": previous.content, "sources": previous.sources, "chat_id": chat.id,
                             **({"scope": public} if (public := _public_scope(previous.context_snapshot)) else {})}
    if user.query_window_start is None or aware(user.query_window_start) <= utc_now() - timedelta(minutes=1):
        user.query_window_start, user.query_count = utc_now(), 0
    if user.query_count >= CONFIG.QUERY_LIMIT_PER_MINUTE:
        raise HTTPException(429, "Question rate limit reached; try again shortly")
    if chat.pending_request_id and aware(chat.pending_until) > utc_now():
        raise HTTPException(409, "A response is already being generated for this chat")
    if chat.pending_request_id:
        unfinished = db.scalar(select(Message).where(Message.chat_id == chat.id, Message.request_id == chat.pending_request_id, Message.role == "user"))
        if unfinished:
            unfinished.status = "failed"
    history = db.scalars(select(Message).where(Message.chat_id == chat.id, Message.status == "complete").order_by(Message.created_at.desc(), Message.id.desc()).limit(6)).all()
    turn_scopes = {message.request_id: (message.context_snapshot or {}).get(_HISTORY_SCOPE)
                   for message in history if message.role == "assistant"}
    context = [{"role": message.role, "content": message.content, _HISTORY_SCOPE: turn_scopes.get(message.request_id)}
               for message in reversed(history)]
    if current:
        current.status = "pending"
    else:
        db.add(Message(chat_id=chat.id, request_id=request_id, role="user", content=question, status="pending"))
    chat.pending_request_id = request_id
    user.query_count += 1
    chat.pending_until = utc_now() + timedelta(seconds=CONFIG.QUERY_RESERVATION_SECONDS)
    chat.updated_at = utc_now()
    if chat.title == "New chat" and not chat.title_edited:
        chat.title = question[:100]
    if commit:
        db.commit()  # No row lock or DB connection is held during the model call.
    else:
        db.flush()
    return chat.id, context, None


def finish_turn(db, owner_id: str, chat_id: str, request_id: str, result: dict | None, *, document_ids=None):
    """Publish only the still-reserved answer; recover cleanly from failed calls."""
    chat = owned_chat(db, chat_id, owner_id, lock=True)
    if chat.pending_request_id != request_id:
        raise HTTPException(409, "This generation was superseded; reload the saved conversation")
    message = db.scalar(select(Message).where(Message.chat_id == chat.id, Message.request_id == request_id, Message.role == "user"))
    message.status = "complete" if result is not None else "failed"
    if result is not None:
        scope = dict(result.get("scope") or {})
        if document_ids is not None:
            scope[_HISTORY_SCOPE] = sorted(document_ids)
        db.add(Message(chat_id=chat.id, request_id=request_id, role="assistant", content=result["answer"],
                       sources=result["sources"], context_snapshot=scope))
    chat.pending_request_id, chat.pending_until, chat.updated_at = None, None, utc_now()
    db.commit()
