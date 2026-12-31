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

        # Each model gets its own collection because vectors from different models
        # live in unrelated spaces. Comparing them gives meaningless results,
        # even when their dimensions match.
        name = "chunks_" + re.sub(r"[^a-zA-Z0-9_-]", "-", embedding_name)

        # get_or_create_collection makes it safe to run on every startup, so existing
        # data is reused.

        # embedding_function=None tells Chroma not to embed text itself. The app
        # computes vectors with its own Embedder and passes them to upsert and query.
        self._collection = client.get_or_create_collection(
            name, metadata={"hnsw:space": "cosine"}, embedding_function=None,
        )

    @classmethod
    def create(cls, mode: str, path: str, host: str, port: int, embedding_name: str):
        # anonymized_telemetry=False stops Chroma from sending anonymous usage data.
        options = ChromaSettings(anonymized_telemetry=False)
        client = (chromadb.HttpClient(
            host=host,
            port=port,
            settings=options,
        ) if mode == "http"
                  else chromadb.PersistentClient(path=path, settings=options))

        # This calls __init__, the constructor you asked about first. Using cls
        # rather than writing ChromaVectorStore means a subclass calling create gets
        # an instance of the subclass.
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
        self,
        tenant_id: str,
        vector: list[float],
        limit: int,
        filters: SearchFilters,
    ) -> list[SearchHit]:

        # query_embeddings The embedded search query. It's a list because Chroma can
        # run several queries at once.

        # include=[...] The data to return: text, metadata and distances. IDs always
        # come back.
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=limit,
            where=self.build_where(tenant_id, filters),
            include=["documents", "metadatas", "distances"], )

        # Each field is a list of lists, with one inner list per query:

        '''
        {
          "ids": [["3f2a…:0", "9b1c…:4"]],
          "documents": [["Employees get 20 days…", "Leave requests…"]],
          "metadatas": [[{"document_id": "3f2a…", ...}, {"document_id": "9b1c…", ...}]],
          "distances": [[0.18, 0.35]],
        }
        '''
        return [
            # chunk_id i,   the Chroma ID
            # document_id, filename    Chunk metadata
            # text  The stored chunk text
            # score 1 - distance, rounded to 4 decimals
            # page m.get("page")

            # m["document_id"] raises KeyError if the key is missing, which is right
            # for a field that must exist.

            # m.get("page") returns None instead, because only PDF chunks have page
            # numbers.
            SearchHit(
                chunk_id=i, document_id=m["document_id"], filename=m["filename"],
                text=text, score=round(1 - distance, 4), page=m.get("page"),
            )

            # zip walks through the four lists in step, grouping the items at each
            # position:
            for i, text, m, distance in zip(
                result["ids"][0], result["documents"][0],
                result["metadatas"][0], result["distances"][0],
            )
        ]

    # This method turns your SearchFilters into Chroma's where syntax, so a search
    # only considers chunks matching all the conditions.
    @staticmethod
    def build_where(tenant_id: str, f: SearchFilters) -> dict:
        # The tenant clause is added here, server side, so no filter can widen it.
        clauses: list[dict] = [{"tenant_id": tenant_id}]

        # {"document_id": {"$in": [...]}}
        if f.document_ids:
            clauses.append({"document_id": {"$in": f.document_ids}})

        # {"content_type": {"$in": [...]}}
        if f.content_types:
            clauses.append({"content_type": {"$in": f.content_types}})

        # {"tag:hr": True}, one per tag Must have every tag
        clauses += [{f"tag:{t}": True} for t in f.tags or []]

        # {"meta:year": 2026}, one per pair
        clauses += [{f"meta:{k}": v} for k, v in (f.metadata or {}).items()]

        if f.created_after:
            clauses.append({"created_ts": {"$gte": f.created_after.timestamp()}})
        if f.created_before:
            clauses.append({"created_ts": {"$lte": f.created_before.timestamp()}})

        # Chroma requires $and to contain at least two clauses. With only the tenant
        # clause, the method returns it on its own.
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}
