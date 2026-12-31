import hashlib
import logging
import uuid
from datetime import UTC, datetime

from app.domain.errors import Busy, InvalidDocument, NotFound, TooLarge, Unavailable
from app.domain.models import Chunk, Document, Scalar, Status
from app.domain.ports import (
    DocumentRepository,
    Embedder,
    FileStorage,
    TaskQueue,
    VectorStore,
)
from .chunking import split_text
from .parsing import content_type_for, parse

log = logging.getLogger(__name__)


# Their types are protocols (interfaces), not concrete classes.
# The service works with anything that has the right methods,
# so you can swap OpenAIEmbedder for HashingEmbedder without changing it.
# Passing these in from outside is called dependency injection, and container.py does
# the wiring.
# The bare * Every argument after it must be passed by name:
class IngestionService:
    # chunk_size  Maximum characters per chunk
    # chunk_overlap  Characters repeated between neighbouring chunks, at most
    # max_upload_bytes  Largest accepted file
    # max_text_chars  Most text extracted from a file
    # batch_size  Chunks embedded per request
    # stale_after  Seconds before a processing claim counts as abandoned
    def __init__(
        self,
        repo: DocumentRepository,
        store: VectorStore,
        files: FileStorage,
        embedder: Embedder,
        *,
        chunk_size: int,
        chunk_overlap: int,
        max_upload_bytes: int,
        max_text_chars: int,
        batch_size: int,
        stale_after: int,
    ):
        self.repo, self.store, self.files, self.embedder = repo, store, files, embedder
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        self.max_upload_bytes, self.max_text_chars = max_upload_bytes, max_text_chars
        self.batch_size, self.stale_after = batch_size, stale_after

    def submit(
        self,
        tenant_id: str,
        filename: str,
        data: bytes,
        tags: list[str],
        metadata: dict[str, Scalar],
        queue: TaskQueue,
    ) -> Document:
        """Store a file and schedule indexing. Identical bytes return the existing
        document."""
        if not data:
            raise InvalidDocument("File is empty")
        if len(data) > self.max_upload_bytes:
            raise TooLarge(f"File exceeds {self.max_upload_bytes} bytes")
        content_type = content_type_for(filename)

        # computes a fingerprint of the file's contents
        digest = hashlib.sha256(data).hexdigest()

        doc = self.repo.find_by_hash(tenant_id, digest)
        if doc is None:
            new = Document(
                id=str(uuid.uuid4()),
                tenant_id=tenant_id,
                filename=filename[:255],
                content_type=content_type,
                sha256=digest,
                size_bytes=len(data),
                created_at=datetime.now(UTC),
                tags=sorted(set(tags)),
                metadata=metadata,
            )
            self.files.save(tenant_id, new.id, data)
            doc = self.repo.add(
                new,
            )  # returns the winner if a concurrent upload beat us
            if doc.id != new.id:
                self.files.delete(tenant_id, new.id)
                return doc
        elif doc.status == Status.READY:
            return doc
        else:
            self.files.save(
                tenant_id,
                doc.id,
                data,
            )  # repair and retry a failed/stuck upload

        try:
            queue.enqueue(tenant_id, doc.id)
        except Exception as exc:
            log.exception("enqueue failed for %s", doc.id)
            self.repo.fail(doc.id, "Could not schedule processing")
            raise Unavailable(
                "Processing queue unavailable; upload again later",
            ) from exc
        return self.repo.get(tenant_id, doc.id) or doc

    def process(self, tenant_id: str, document_id: str) -> None:
        """Index one document. Safe to run repeatedly. Raises on transient errors."""
        if not self.repo.claim(tenant_id, document_id, self.stale_after):
            doc = self.repo.get(tenant_id, document_id)
            if doc and doc.status == Status.PROCESSING:
                raise Busy("Document is being processed")
            return  # deleted or already indexed
        doc = self.repo.get(tenant_id, document_id)
        if doc is None:
            return
        try:
            chunks = self._chunk(doc, self.files.load(tenant_id, document_id))
            self.store.delete_document(
                tenant_id,
                document_id,
            )  # clear any partial attempt
            for i in range(0, len(chunks), self.batch_size):
                batch = chunks[i : i + self.batch_size]
                self.store.upsert(batch, self.embedder.embed([c.text for c in batch]))
        except InvalidDocument as exc:
            self.repo.fail(document_id, str(exc))
            return
        except Exception:
            self.repo.fail(document_id, "Temporary processing error")
            raise
        if not self.repo.finish(document_id, len(chunks)):
            self.store.delete_document(
                tenant_id,
                document_id,
            )  # deleted while we worked

    def delete(self, tenant_id: str, document_id: str) -> None:
        if self.repo.get(tenant_id, document_id) is None:
            raise NotFound("Document not found")
        # Vectors first: if this fails the record remains and the delete can be retried.
        self.store.delete_document(tenant_id, document_id)
        self.files.delete(tenant_id, document_id)
        self.repo.delete(tenant_id, document_id)

    def _chunk(self, doc: Document, data: bytes) -> list[Chunk]:
        base: dict[str, Scalar] = {
            "tenant_id": doc.tenant_id,
            "document_id": doc.id,
            "filename": doc.filename,
            "content_type": doc.content_type,
            "created_ts": doc.created_at.timestamp(),
            **{f"tag:{t}": True for t in doc.tags},
            **{f"meta:{k}": v for k, v in doc.metadata.items()},
        }
        chunks: list[Chunk] = []
        for page in parse(data, doc.content_type, self.max_text_chars):
            for text in split_text(page.text, self.chunk_size, self.chunk_overlap):
                extra: dict[str, Scalar] = {"chunk_index": len(chunks)}
                if page.number is not None:
                    extra["page"] = page.number
                chunks.append(Chunk(f"{doc.id}:{len(chunks)}", text, base | extra))
        return chunks
