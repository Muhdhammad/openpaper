from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from src.core.config import CONFIG
from collections.abc import Callable
from typing import Optional
import logging

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.rag_engine")


def _source_from_payload(payload: dict) -> dict:
    return {
        "paper": payload.get("file_name"),
        "document_id": payload.get("document_id"),
        "chunk_index": payload.get("chunk_index"),
        "page_start": payload.get("page_start"),
        "page_end": payload.get("page_end"),
        "section": payload.get("section"),
        "element_type": payload.get("element_type", "text"),
    }


def _format_passage(paper, chunk_index, text) -> str:
    return f"[Source: {paper} | Chunk: {chunk_index}]\n[Context: {text}]"


class RAG:
    def __init__(self, retriever, llm_name: str = "gpt-4-turbo", provider: str = "OPENAI", top_k: int = 3, use_hybrid_search: bool = True, reranking: bool = True):
        self.retriever = retriever
        self.top_k = top_k
        self.llm_name = llm_name
        self.provider = provider
        self.use_hybrid_search = use_hybrid_search
        self.llm = self._setup_llm()
        self.reranking = reranking
        self.prompt_template_str = self.prompt_template()

    def _setup_llm(self):
        """Select the configured answer provider while preserving the RAG contract."""
        if self.provider == "GEMINI":
            from src.providers.gemini import GeminiAnswer
            return GeminiAnswer(self.llm_name)

        from src.providers.deepseek import DeepSeekAnswer, is_deepseek_url
        if self.provider == "DEEPSEEK" or self.provider == "OPENAI" and is_deepseek_url(CONFIG.OPENAI_BASE_URL):
            return DeepSeekAnswer(self.llm_name)

        if self.provider == "OPENAI":
            llm =  ChatOpenAI(
                model=self.llm_name,
                api_key=CONFIG.OPENAI_API_KEY,
                base_url=CONFIG.OPENAI_BASE_URL,
                max_completion_tokens=1024,
                timeout=CONFIG.LLM_TIMEOUT_SECONDS,
                max_retries=0,
                temperature=0.1
            )
            return llm

        if self.provider == "GROQ":
            llm = ChatGroq(
                model=self.llm_name or "openai/gpt-oss-20b",
                temperature=0.1,
                max_tokens=1024,
                groq_api_key=CONFIG.GROQ_API_KEY,
                timeout=CONFIG.LLM_TIMEOUT_SECONDS, max_retries=0
            )
            return llm

        raise ValueError(f"Unsupported answer provider: {self.provider}")

    def rewrite_query(self, query: str, chat_history: list):
        """Rewrite follow-up query as a single query using chat_history for retrieval"""

        try:
            history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history])
            prompt = f"""
            Given this conversation history:
            {history}
            Rewrite this follow-up question as a standalone query:
            {query}
            Return only the rewritten query nothing else
            """
            response = self.llm.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            logger.error(f"Error rewriting query: {e}")
            raise

    def prompt_template(self):
        return """You are analyzing a research paper to answer specific questions.

    Chat History:
    {chat_history}

    Paper Context:
    {context}

    Question: {query}

    Provide a clear, accurate answer following these rules:

    1. ANSWER GUIDELINES:
    - Start with the answer itself. Skip preambles such as "Based on the provided context" or "Here is a summary of the paper".
    - Use only the information from the context and chat history above
    - If the question is conversational, answer from chat history directly without needing context
    - Be specific: cite numbers, percentages, method names, or results when relevant
    - Use technical language appropriately for a research audience
    - Do not rephrase unless necessary; prefer wording from the context.

    2. IF INFORMATION IS MISSING:
    - Say which detail the available sources do not establish.
    - Do NOT speculate or use external knowledge

    3. FORMAT:
    - Keep answers concise (2-4 sentences for simple questions, more for complex ones)
    - Use bullet points for lists or multiple components
    - Format mathematical expressions in LaTeX. Use $...$ for inline math and $$ on separate lines for display math. Keep LaTeX commands inside those delimiters.

    Answer:"""


    def generate_context(self, query, top_k: Optional[int] = None, paper_filter: Optional[str] = None, document_ids: Optional[list[str]] = None):
        """Retrieve relevant chunks from qdrant and format them in a single string"""

        k = top_k or self.top_k

        results, _ = self.retriever.search(
            query=query,
            top_k=k,
            paper_filter=paper_filter,
            use_hybrid_search=self.use_hybrid_search,
            reranking=self.reranking,
            document_ids=document_ids,
        )

        formatted_contexts = "\n\n --- \n\n".join(
            _format_passage(point.payload.get("file_name"), point.payload.get("chunk_index"), point.payload.get("text"))
            for point in results
        )
        return formatted_contexts, results

    def _generate_answer(self, prompt: str, on_delta: Callable[[str], None] | None):
        if on_delta is None:
            return self.llm.invoke(prompt).content
        parts = []
        for chunk in self.llm.stream(prompt):
            delta = chunk if isinstance(chunk, str) else chunk.text
            if delta:
                parts.append(delta)
                on_delta(delta)
        answer = "".join(parts)
        if not answer.strip():
            raise RuntimeError("The answer model returned no usable text")
        return answer

    def generate_response(self, query: str, top_k: Optional[int] = None, paper_filter: Optional[str] = None, chat_history: Optional[list] = None, document_ids: Optional[list[str]] = None, include_evidence: bool = False, *, on_delta: Callable[[str], None] | None = None):
        """Answer within server-authorized scope using the existing prompt/model path."""
        try:
            if document_ids == []:
                return {"answer": "No ready papers are available in the selected library.", "sources": []}
            if chat_history:
                search_query = self.rewrite_query(query=query, chat_history=chat_history)
                logger.info(f"Rewritten query: {search_query}")
                history = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history])
            else:
                search_query = query
                history = "No previous conversation"


            contexts, results = self.generate_context(query=search_query, top_k=top_k, paper_filter=paper_filter, document_ids=document_ids)

            if not results:
                return {
                    "answer": "No relevant information found in the database.",
                    "sources": []
                }

            prompt = self.prompt_template_str.format(context=contexts, query=query, chat_history=history)
            answer = {
                "answer": self._generate_answer(prompt, on_delta),
                "sources": [_source_from_payload(point.payload) for point in results],
            }
            if include_evidence:
                answer["evidence"] = [{"source": source, "text": point.payload.get("text", "")} for source, point in zip(answer["sources"], results)]
            return answer
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def refine_response(self, query: str, retrieval_query: str, previous_evidence: list, document_ids: list[str], chat_history: Optional[list] = None, top_k: int = 10, previous_answer: Optional[str] = None):
        """Retrieve once more through the same core and answer from both passes.

        Existing evidence stays in its original order; new, distinct chunks are
        appended in their retrieval order. This is provenance union, not another
        ranking algorithm. The user question and existing answer prompt stay intact.
        """
        if not document_ids:
            return {"answer": "No ready papers are available in the selected library.", "sources": [], "evidence": []}
        _, points = self.generate_context(query=retrieval_query, top_k=top_k, document_ids=document_ids)
        evidence, seen = [], set()
        for entry in previous_evidence:
            source = entry["source"]
            key = (source.get("document_id"), source.get("chunk_index"))
            if key not in seen:
                evidence.append(entry)
                seen.add(key)
        previous_keys = set(seen)
        for point in points:
            source = _source_from_payload(point.payload)
            key = (source["document_id"], source["chunk_index"])
            if key not in seen:
                evidence.append({"source": source, "text": point.payload.get("text", "")})
                seen.add(key)
        if previous_answer is not None and seen == previous_keys:
            return {"answer": previous_answer, "sources": [item["source"] for item in evidence], "evidence": evidence}
        contexts = "\n\n --- \n\n".join(
            _format_passage(item["source"].get("paper"), item["source"].get("chunk_index"), item["text"])
            for item in evidence
        )
        history = "\n".join(f"{item['role']}: {item['content']}" for item in (chat_history or [])) or "No previous conversation"
        if not evidence:
            return {"answer": "No relevant information found in the database.", "sources": [], "evidence": []}
        prompt = self.prompt_template_str.format(context=contexts, query=query, chat_history=history)
        response = self.llm.invoke(prompt)
        return {"answer": response.content, "sources": [item["source"] for item in evidence], "evidence": evidence}
