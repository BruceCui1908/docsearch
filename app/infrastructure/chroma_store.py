import re

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.domain.models import Chunk, SearchFilters, SearchHit


class ChromaVectorStore:
    def __init__(self, client, embedding_name: str):
        # One collection per embedding model: vectors from different models are not
        # comparable.

        # The pattern [^a-zA-Z0-9_-] matches any character that is not a letter,
        # digit, underscore or hyphen, and each match becomes a hyphen. This keeps
        # the name within what Chroma accepts.
        name = "chunks_" + re.sub(r"[^a-zA-Z0-9_-]", "-", embedding_name)
        self._collection = client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}, embedding_function=None,
        )

    @classmethod
    def create(cls, mode: str, path: str, host: str, port: int, embedding_name: str):
        options = ChromaSettings(anonymized_telemetry=False)
        client = (chromadb.HttpClient(
            host=host,
            port=port,
            settings=options,
        ) if mode == "http"
                  else chromadb.PersistentClient(path=path, settings=options))
        return cls(client, embedding_name)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self._collection.upsert(
            ids=[c.id for c in chunks], embeddings=vectors,
            documents=[c.text for c in chunks], metadatas=[c.metadata for c in chunks],
        )

    def delete_document(self, tenant_id: str, document_id: str) -> None:
        self._collection.delete(
            where={
                "$and": [
                    {"tenant_id": tenant_id}, {"document_id": document_id},
                ],
            },
        )

def query(
    self, tenant_id: str, vector: list[float], limit: int,
    filters: SearchFilters,
) -> list[SearchHit]:
    result = self._collection.query(
        query_embeddings=[vector], n_results=limit,
        where=self.build_where(tenant_id, filters),
        include=["documents", "metadatas", "distances"],
    )
    return [
        SearchHit(
            chunk_id=i, document_id=m["document_id"], filename=m["filename"],
            text=text, score=round(1 - distance, 4), page=m.get("page"),
        )
        for i, text, m, distance in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        )
        ]

    @staticmethod
    def build_where(tenant_id: str, f: SearchFilters) -> dict:
        # The tenant clause is added here, server side, so no filter can widen it.
        clauses: list[dict] = [{"tenant_id": tenant_id}]
        if f.document_ids:
            clauses.append({"document_id": {"$in": f.document_ids}})
        if f.content_types:
            clauses.append({"content_type": {"$in": f.content_types}})
        clauses += [{f"tag:{t}": True} for t in f.tags or []]
        clauses += [{f"meta:{k}": v} for k, v in (f.metadata or {}).items()]
        if f.created_after:
            clauses.append({"created_ts": {"$gte": f.created_after.timestamp()}})
        if f.created_before:
            clauses.append({"created_ts": {"$lte": f.created_before.timestamp()}})
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}
