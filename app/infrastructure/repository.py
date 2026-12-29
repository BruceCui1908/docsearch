from datetime import UTC, datetime, timedelta

from sqlalchemy import (JSON, DateTime, String, UniqueConstraint, and_, create_engine,
                        delete, or_, select, update)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from ..domain.models import Document, Status


class Base(DeclarativeBase):
    pass


class Row(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("tenant_id", "sha256"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(128))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    tags: Mapped[list] = mapped_column(JSON)
    meta: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16))
    chunk_count: Mapped[int]
    error: Mapped[str | None] = mapped_column(String(500))


def _to_domain(r: Row) -> Document:
    created = r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=UTC)
    return Document(r.id, r.tenant_id, r.filename, r.content_type, r.sha256, r.size_bytes,
                    created, r.tags, r.meta, Status(r.status), r.chunk_count, r.error)


class SqlDocumentRepository:
    def __init__(self, url: str):
        self.engine = create_engine(url, pool_pre_ping=True)
        self._session = sessionmaker(self.engine)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def add(self, d: Document) -> Document:
        try:
            with self._session.begin() as s:
                s.add(Row(id=d.id, tenant_id=d.tenant_id, filename=d.filename,
                          content_type=d.content_type, sha256=d.sha256,
                          size_bytes=d.size_bytes, created_at=d.created_at,
                          updated_at=d.created_at, tags=d.tags, meta=d.metadata,
                          status=d.status, chunk_count=0, error=None))
            return d
        except IntegrityError:
            if existing := self.find_by_hash(d.tenant_id, d.sha256):
                return existing
            raise

    def _one(self, *where) -> Document | None:
        with self._session() as s:
            row = s.scalars(select(Row).where(*where)).first()
            return _to_domain(row) if row else None

    def get(self, tenant_id, document_id):
        return self._one(Row.tenant_id == tenant_id, Row.id == document_id)

    def find_by_hash(self, tenant_id, sha256):
        return self._one(Row.tenant_id == tenant_id, Row.sha256 == sha256)

    def list(self, tenant_id, limit, offset):
        query = (select(Row).where(Row.tenant_id == tenant_id)
                 .order_by(Row.created_at.desc(), Row.id).limit(limit).offset(offset))
        with self._session() as s:
            return [_to_domain(r) for r in s.scalars(query)]

    def _update(self, *where, **values) -> bool:
        with self._session.begin() as s:
            result = s.execute(update(Row).where(*where)
                               .values(updated_at=datetime.now(UTC), **values))
            return result.rowcount == 1

    def claim(self, tenant_id, document_id, stale_after):
        """Atomic compare-and-set so only one worker processes a document."""
        stale = datetime.now(UTC) - timedelta(seconds=stale_after)
        return self._update(
            Row.id == document_id, Row.tenant_id == tenant_id,
            or_(Row.status.in_([Status.PENDING, Status.FAILED]),
                and_(Row.status == Status.PROCESSING, Row.updated_at < stale)),
            status=Status.PROCESSING, error=None)

    def finish(self, document_id, chunk_count):
        return self._update(Row.id == document_id, status=Status.READY,
                            chunk_count=chunk_count, error=None)

    def fail(self, document_id, error):
        self._update(Row.id == document_id, status=Status.FAILED, error=error[:500])

    def delete(self, tenant_id, document_id):
        with self._session.begin() as s:
            s.execute(delete(Row).where(Row.tenant_id == tenant_id, Row.id == document_id))

    def ready_ids(self, tenant_id, ids):
        query = select(Row.id).where(Row.tenant_id == tenant_id, Row.id.in_(ids),
                                     Row.status == Status.READY)
        with self._session() as s:
            return set(s.scalars(query))
