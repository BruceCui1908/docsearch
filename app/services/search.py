from ..domain.models import SearchFilters, SearchHit
from ..domain.ports import DocumentRepository, Embedder, VectorStore


class SearchService:
    def __init__(self, repo: DocumentRepository, store: VectorStore, embedder: Embedder):
        self.repo, self.store, self.embedder = repo, store, embedder

    def search(self, tenant_id: str, query: str, top_k: int, filters: SearchFilters,
               min_score: float | None = None) -> list[SearchHit]:
        vector = self.embedder.embed([query])[0]
        hits = self.store.query(tenant_id, vector, top_k * 2, filters)
        # The database is the source of truth: hide partial or orphaned vectors.
        ready = self.repo.ready_ids(tenant_id, {h.document_id for h in hits})
        return [h for h in hits
                if h.document_id in ready and (min_score is None or h.score >= min_score)][:top_k]
