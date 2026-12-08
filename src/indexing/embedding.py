from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from qdrant_client.models import SparseVector
from fastembed import SparseTextEmbedding
from tqdm import tqdm
from src.utils import batch_iterate
from typing import Protocol
import logging
import math
import time

import requests

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.embedding")


class DenseEmbedder(Protocol):
    """Interface shared by local and hosted dense embedding providers."""

    def embed_text(self, query: str) -> list[float]: ...

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class CloudflareEmbeddingError(RuntimeError):
    """Raised when Workers AI cannot return valid embeddings."""

class Embedding:
    """Dense text embedding using HF model."""

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5",
        batch_size: int = 4,
        device: str = "cpu", # "cuda" if gpu
        cache_folder: str = "./hf_cache",
        truncate_dim: int | None = 768,
        query_prefix: str = "search_query: ",
        document_prefix: str = "search_document: ",
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.cache_folder = cache_folder
        self.truncate_dim = truncate_dim
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.model = self._load_model()
        logger.info("Dense embedding model loaded")
        #self.vector_dim = self.get_vector_dim()


    def _load_model(self):
        encode_kwargs = {
            "batch_size": self.batch_size,
            "normalize_embeddings": True,
        }
        if self.truncate_dim is not None:
            encode_kwargs["truncate_dim"] = self.truncate_dim

        return HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.device,
                          "trust_remote_code": True},
            encode_kwargs=encode_kwargs,
            cache_folder=self.cache_folder
        )

    # def get_vector_dim(self):
        # return self.model.client.get_sentence_embedding_dimension()

    def embed_text(self, query: str) -> list:
        """Embed a single text into a dense vector (768 dims)."""
        return self.model.embed_query(self._with_prefix(query, self.query_prefix))

    def embed_batch(self, texts: list[str]) -> list:
        """Embed documents with the model's retrieval-document instruction."""
        embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        prefixed_texts = [self._with_prefix(text, self.document_prefix) for text in texts]
        for batch in tqdm(batch_iterate(prefixed_texts, self.batch_size), total = total_batches, desc=f"Embedding {total_batches} batches"):
            batch_embeddings = self.model.embed_documents(batch)
            embeddings.extend(batch_embeddings)

        return embeddings

    @staticmethod
    def _with_prefix(text: str, prefix: str) -> str:
        text = text.strip()
        return text if not prefix or text.startswith(prefix) else f"{prefix}{text}"


class CloudflareEmbedding:
    """Dense embeddings served by Cloudflare Workers AI."""

    def __init__(
        self,
        *,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/qwen/qwen3-embedding-0.6b",
        dimension: int = 1024,
        batch_size: int = 32,
        timeout: float = 45.0,
        max_retries: int = 3,
        query_instruction: str = (
            "Given a research question, retrieve relevant passages from research papers."
        ),
        session: requests.Session | None = None,
    ):
        if not account_id or not api_token:
            raise ValueError(
                "Cloudflare embeddings require CLOUDFLARE_ACCOUNT_ID and "
                "CLOUDFLARE_API_TOKEN"
            )
        if dimension <= 0 or batch_size <= 0:
            raise ValueError("Embedding dimension and batch size must be positive")

        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.query_instruction = query_instruction
        self.endpoint = (
            f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
            f"/ai/run/{model_name}"
        )
        self.session = session or requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        })
        logger.info("Cloudflare dense embedding model configured: %s", model_name)

    def embed_text(self, query: str) -> list[float]:
        """Embed a retrieval query using Qwen's query-specific input."""
        query = query.strip()
        if not query:
            raise ValueError("Cannot embed an empty query")
        payload = {
            "queries": [query],
            "instruction": self.query_instruction,
        }
        return self._request_embeddings(payload, expected_count=1)[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in bounded batches."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed empty document text")

        embeddings: list[list[float]] = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        for batch in tqdm(
            batch_iterate(texts, self.batch_size),
            total=total_batches,
            desc=f"Embedding {total_batches} Cloudflare batches",
        ):
            batch = list(batch)
            embeddings.extend(
                self._request_embeddings(
                    {"documents": batch},
                    expected_count=len(batch),
                )
            )
        return embeddings

    def _request_embeddings(
        self,
        payload: dict,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        last_error: Exception | None = None
        attempts = max(1, self.max_retries + 1)

        for attempt in range(attempts):
            try:
                response = self.session.post(
                    self.endpoint,
                    json=payload,
                    timeout=self.timeout,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    raise CloudflareEmbeddingError(
                        f"Workers AI temporarily unavailable ({response.status_code})"
                    )
                if not response.ok:
                    detail = response.text[:500]
                    raise CloudflareEmbeddingError(
                        f"Workers AI rejected the embedding request "
                        f"({response.status_code}): {detail}"
                    )

                body = response.json()
                if body.get("success") is False:
                    raise CloudflareEmbeddingError(
                        f"Workers AI embedding failed: {body.get('errors') or 'unknown error'}"
                    )
                result = body.get("result", body)
                vectors = result.get("data") if isinstance(result, dict) else None
                return self._validate_vectors(vectors, expected_count)
            except (requests.RequestException, ValueError, CloudflareEmbeddingError) as exc:
                last_error = exc
                if attempt == attempts - 1:
                    break
                delay = min(2 ** attempt, 8)
                logger.warning(
                    "Cloudflare embedding attempt %d/%d failed; retrying in %ds: %s",
                    attempt + 1,
                    attempts,
                    delay,
                    exc,
                )
                time.sleep(delay)

        raise CloudflareEmbeddingError(
            f"Cloudflare embedding failed after {attempts} attempts: {last_error}"
        ) from last_error

    def _validate_vectors(
        self,
        vectors,
        expected_count: int,
    ) -> list[list[float]]:
        if not isinstance(vectors, list) or len(vectors) != expected_count:
            raise CloudflareEmbeddingError(
                f"Workers AI returned {len(vectors) if isinstance(vectors, list) else 0} "
                f"vectors; expected {expected_count}"
            )

        normalized: list[list[float]] = []
        for vector in vectors:
            if not isinstance(vector, list) or len(vector) != self.dimension:
                actual = len(vector) if isinstance(vector, list) else 0
                raise CloudflareEmbeddingError(
                    f"Workers AI returned a {actual}-dimensional vector; "
                    f"EMBEDDING_DIMENSION is {self.dimension}"
                )
            numeric_vector = [float(value) for value in vector]
            norm = math.sqrt(sum(value * value for value in numeric_vector))
            if not math.isfinite(norm) or norm == 0:
                raise CloudflareEmbeddingError("Workers AI returned an invalid vector")
            normalized.append([value / norm for value in numeric_vector])
        return normalized


def build_dense_embedding() -> DenseEmbedder:
    """Build the provider selected by EMBEDDING_PROVIDER."""
    from src.core.config import CONFIG

    provider = CONFIG.EMBEDDING_PROVIDER.strip().lower()
    if provider in {"cloudflare", "workers-ai", "workers_ai"}:
        return CloudflareEmbedding(
            account_id=CONFIG.CLOUDFLARE_ACCOUNT_ID or "",
            api_token=CONFIG.CLOUDFLARE_API_TOKEN or "",
            model_name=CONFIG.CLOUDFLARE_EMBEDDING_MODEL,
            dimension=CONFIG.EMBEDDING_DIMENSION,
            batch_size=CONFIG.CLOUDFLARE_EMBEDDING_BATCH_SIZE,
            timeout=CONFIG.CLOUDFLARE_EMBEDDING_TIMEOUT,
            max_retries=CONFIG.CLOUDFLARE_EMBEDDING_MAX_RETRIES,
            query_instruction=CONFIG.CLOUDFLARE_QUERY_INSTRUCTION,
        )

    if provider in {"nomic", "local", "huggingface", "hugging_face"}:
        if (
            CONFIG.EMBEDDING_MODEL == "nomic-ai/nomic-embed-text-v1.5"
            and CONFIG.EMBEDDING_DIMENSION > 768
        ):
            raise ValueError(
                "nomic-embed-text-v1.5 supports at most 768 dimensions; "
                "set EMBEDDING_DIMENSION=768 when EMBEDDING_PROVIDER=nomic"
            )
        return Embedding(
            model_name=CONFIG.EMBEDDING_MODEL,
            batch_size=CONFIG.EMBEDDING_BATCH_SIZE,
            device=CONFIG.EMBEDDING_DEVICE,
            cache_folder=CONFIG.EMBEDDING_CACHE_FOLDER,
            truncate_dim=CONFIG.EMBEDDING_DIMENSION,
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER={CONFIG.EMBEDDING_PROVIDER!r}; "
        "choose 'cloudflare' or 'nomic'"
    )

class SparseEmbedding:
    """Sparse text embedding using BM42 for keyword matching."""

    def __init__(self, model_name: str = "Qdrant/bm42-all-minilm-l6-v2-attentions"):
        self.model_name = model_name
        self.model = SparseTextEmbedding(model_name=self.model_name)
        logger.info(f"Sparse embedding model loaded")

    def embed_text(self, text: str) -> SparseVector:
        """Embed a single text into sparse vector."""
        embeddings = next(self.model.embed([text])) # model.embed returns generator

        return SparseVector(
            indices=embeddings.indices.tolist(),
            values=embeddings.values.tolist()
        )

    def embed_batch(self, texts: list[str]) -> list[SparseVector]:
        """Embed multiple texts into sparse vectors."""
        embeddings = list(self.model.embed(texts))

        return [
            SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist()
            )
            for emb in embeddings
        ]


if __name__ == "__main__":

    test_chunks = [
        Document(
            page_content="I'm Hammad and I have 02 cute cats",
            metadata={"doc_id": "1", "chunk_index": 0, "source": "test.pdf"}
        ),

        Document(
            page_content="# Introduction to Quantum Computing\n\nQuantum computing is an emerging technology that leverages the principles of quantum mechanics to perform computations beyond the capabilities of classical computers.",
            metadata={"doc_id": "2", "chunk_index": 2, "source": "test2.pdf"}
        )

    ]

    texts = [doc.page_content for doc in test_chunks]
    print(texts)

    embed = Embedding(model_name="nomic-ai/nomic-embed-text-v1.5", batch_size=2)

    result = embed.embed_batch(texts=texts)

    for i in result:
        print(i)
