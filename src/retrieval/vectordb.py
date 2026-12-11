from qdrant_client import QdrantClient, models
from src.utils import get_uuid, batch_iterate
from tqdm import tqdm
import logging

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.vectordb")

class CollectionDoesntExist(Exception):
    pass

class CollectionCreationError(Exception):
    pass

class UploadError(Exception):
    pass


def _document_filter(document_id: str) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(
        key="document_id", match=models.MatchValue(value=document_id),
    )])


class QdrantVDB:
    """Store hybrid vectors and coordinate document lifecycle with other writers."""
    def __init__(self, collection_name: str, vector_dim: int = 768, dense_vector_name: str = "dense", sparse_vector_name: str = "sparse", url: str = "http://localhost:6333", api_key: str | None = None):
        self.collection_name = collection_name
        self.vector_dim = vector_dim
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name
        self.client = QdrantClient(
            url=url,
            api_key=api_key,
            prefer_grpc=True
        )

    def create_collection(self):
        if self.client.collection_exists(self.collection_name):
            collection = self.client.get_collection(self.collection_name)
            vectors = collection.config.params.vectors
            dense_config = vectors.get(self.dense_vector_name) if isinstance(vectors, dict) else None
            actual_dimension = getattr(dense_config, "size", None)
            if actual_dimension != self.vector_dim:
                raise CollectionCreationError(
                    f"Collection {self.collection_name!r} uses {actual_dimension}-dimensional "
                    f"dense vectors, but EMBEDDING_DIMENSION is {self.vector_dim}"
                )
            sparse_vectors = collection.config.params.sparse_vectors or {}
            if self.sparse_vector_name not in sparse_vectors:
                raise CollectionCreationError(
                    f"Collection {self.collection_name!r} has no "
                    f"{self.sparse_vector_name!r} sparse vector"
                )
            logger.warning(f"Collection {self.collection_name} already exists, skipping creation.")
            self.ensure_payload_indexes()
            return

        try:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.dense_vector_name: models.VectorParams(
                        size=self.vector_dim,
                        distance=models.Distance.COSINE,
                        on_disk=True
                    )
                },
                sparse_vectors_config={
                    self.sparse_vector_name: models.SparseVectorParams(
                        index=models.SparseIndexParams()
                    )
                },
                optimizers_config=models.OptimizersConfigDiff(
                    default_segment_number=5,
                    indexing_threshold=0
                )
            )
            logger.info(f"Collection {self.collection_name} created with {self.dense_vector_name} and {self.sparse_vector_name}")
            self.ensure_payload_indexes()
        except Exception as e:
            raise CollectionCreationError("Error when creating collection") from e

    def ensure_payload_indexes(self):
        """Create indexes used by filtering and document lifecycle operations."""
        fields = [
            (name, models.PayloadSchemaType.KEYWORD)
            for name in ("document_id", "file_name", "element_type", "ingestion_profile")
        ]
        # These fields also support strict-mode servers' readiness filters.
        fields.append(("total_chunks", models.PayloadSchemaType.INTEGER))
        for field_name, schema in fields:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema,
                    wait=True,
                )
            except Exception as exc:
                # Qdrant may report an already-existing index depending on version.
                if "already exists" not in str(exc).lower():
                    raise

    def document_exists(self, document_id: str) -> bool:
        return self.document_chunk_count(document_id) > 0

    def document_chunk_count(self, document_id: str) -> int:
        """Return the exact number of indexed chunks for one source document."""
        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=_document_filter(document_id),
            exact=True,
        )
        return result.count

    def document_index_status(self, document_id: str, ingestion_profile: str) -> dict | None:
        """Verify completeness and uniform profile metadata before skipping a PDF.

        A content hash alone cannot distinguish parser configurations or partial
        uploads. Check every point against the requested profile and expected
        chunk count. Legacy points deliberately fail verification; this method
        never deletes or migrates them.
        """
        document_filter = _document_filter(document_id)
        total = self.document_chunk_count(document_id)
        if not total:
            return None
        points, _ = self.client.scroll(
            collection_name=self.collection_name, scroll_filter=document_filter,
            limit=1, with_payload=True, with_vectors=False,
        )
        expected = (points[0].payload or {}).get("total_chunks") if points else None
        matched = 0
        if isinstance(expected, int) and expected > 0:
            matched = self.client.count(
                collection_name=self.collection_name,
                count_filter=models.Filter(must=[
                    *document_filter.must,
                    models.FieldCondition(key="ingestion_profile", match=models.MatchValue(value=ingestion_profile)),
                    models.FieldCondition(key="total_chunks", match=models.MatchValue(value=expected)),
                ]), exact=True,
            ).count
        return {
            "indexed_chunks": total,
            "expected_chunks": expected,
            "profile_matches": matched == total,
            "complete": total == expected == matched,
        }

    def upload(self, embed_docs: list[dict], batch_size: int = 32):

        if not embed_docs:
            raise ValueError("No documents found for upload")

        try:
            for batch in tqdm(batch_iterate(embed_docs, batch_size),
                              total=(len(embed_docs) + batch_size - 1) // batch_size,
                              desc="Uploading batches to Qdrant"):

                points = [models.PointStruct(  # Qdrant expects a list of points
                    id=doc.get("id") or get_uuid(),
                    vector={
                        self.dense_vector_name: doc["dense_vector"],
                        self.sparse_vector_name: doc["sparse_vector"]
                    },
                    payload=doc["payload"]
                ) for doc in batch
                ]

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True,
                )

        except Exception as e:
            raise UploadError(f"Failed to upload documents to Qdrant") from e

    def delete_by_document_id(self, document_id: str):
        """Delete an indexed document using its stable content identifier."""
        from src.core.database import index_lock
        with index_lock(self):
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=_document_filter(document_id), wait=True,
            )

    def query_points(self, **kwargs):
        """Keep a vector query outside a CLI/worker's multi-batch replacement."""
        from src.core.database import index_lock
        with index_lock(self, shared=True):
            return self.client.query_points(**kwargs)

    def query_batch_points(self, **kwargs):
        """Apply the same index lock to a batch of scoped vector queries."""
        from src.core.database import index_lock
        with index_lock(self, shared=True):
            return self.client.query_batch_points(**kwargs)

    def check_health(self):
        """Check for broken points without payload"""

        if not self.client.collection_exists(collection_name=self.collection_name):
            raise CollectionDoesntExist(f"No collection exists {self.collection_name}")

        broken_points = 0
        offset = None
        batch_num = 0
        total_points = self.client.count(collection_name=self.collection_name).count
        print(f"Total points: {total_points}")

        while True:
            points, offset = self.client.scroll(collection_name=self.collection_name,
                                                limit=100,
                                                offset=offset)
            if not points:
                break

            batch_num +=1
            for p in points:
                if not p.payload:
                    broken_points += 1
            print(f"Batch {batch_num}: processed {batch_num * 100}, broken so far: {broken_points}")

            if offset is None:
                break

        print(f"Total broken points without payload: {broken_points}")



if __name__ == "__main__":
    qdrantvdb = QdrantVDB(collection_name="research-papers-arxiv")
    qdrantvdb.check_health()
