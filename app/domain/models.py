from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

Scalar = str | int | float | bool


class Status(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


@dataclass
class Document:
    id: str
    tenant_id: str
    filename: str
    content_type: str
    sha256: str
    size_bytes: int
    created_at: datetime
    # Creates a new empty list for each instance
    tags: list[str] = field(default_factory=list)
    # Creates a new empty dictionary for each instance
    metadata: dict[str, Scalar] = field(default_factory=dict)
    status: Status = Status.PENDING
    chunk_count: int = 0
    error: str | None = None


@dataclass(frozen=True)
class Page:
    text: str
    number: int | None = None


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, Scalar]


@dataclass(frozen=True)
class SearchFilters:
    document_ids: list[str] | None = None
    content_types: list[str] | None = None
    tags: list[str] | None = None  # a result must carry all of them
    metadata: dict[str, Scalar] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    filename: str
    text: str
    score: float
    page: int | None = None
