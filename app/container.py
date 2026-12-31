"""Composition root: the only place that knows which concrete adapters are used."""

from dataclasses import dataclass

from .config import Settings
from .domain.ports import DocumentRepository, TaskQueue
from .infrastructure.chroma_store import ChromaVectorStore
from .infrastructure.embeddings import HashingEmbedder, OpenAIEmbedder
from .infrastructure.repository import SqlDocumentRepository
from .infrastructure.storage import LocalFileStorage
from .services.ingestion import IngestionService
from .services.search import SearchService


@dataclass
class Container:
    settings: Settings
    repo: DocumentRepository
    ingestion: IngestionService
    search: SearchService


def build_container(s: Settings) -> Container:
    if s.database_url.startswith("sqlite:///"):
        from pathlib import Path

        Path(s.database_url.removeprefix("sqlite:///")).parent.mkdir(
            parents=True, exist_ok=True
        )
    repo = SqlDocumentRepository(s.database_url)
    repo.create_schema()
    embedder = (
        HashingEmbedder()
        if s.embedding_provider == "hashing"
        else OpenAIEmbedder(s.openai_api_key, s.embedding_model)
    )
    store = ChromaVectorStore.create(
        s.chroma_mode, s.chroma_path, s.chroma_host, s.chroma_port, embedder.name
    )
    ingestion = IngestionService(
        repo,
        store,
        LocalFileStorage(s.storage_dir),
        embedder,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
        max_upload_bytes=s.max_upload_bytes,
        max_text_chars=s.max_text_chars,
        batch_size=s.embedding_batch_size,
        stale_after=s.stale_processing_seconds,
    )

    return Container(s, repo, ingestion, SearchService(repo, store, embedder))
