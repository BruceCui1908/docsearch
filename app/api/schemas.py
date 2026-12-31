from datetime import datetime
from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from app.domain.models import Status

# Tags and keys must be 1–40 letters, digits, underscores or hyphens, so "hr docs" is rejected.
Tag = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,40}$")]
Key = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,40}$")]
# Value allows only simple values, not null, lists or nested objects,
# which suits how the chunk metadata is used for filtering.
Value = str | int | float | bool


class UploadMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tags: list[Tag] = Field(default_factory=list, max_length=20)
    metadata: dict[Key, Value] = Field(default_factory=dict, max_length=20)


class DocumentOut(BaseModel):
    # This lets Pydantic build the model by reading an object's attributes (doc.id, doc.filename), not just dictionary keys:
    model_config = ConfigDict(from_attributes=True)
    id: str
    filename: str
    content_type: str
    size_bytes: int
    status: Status
    chunk_count: int
    tags: list[str]
    metadata: dict[str, Value]
    created_at: datetime
    error: str | None


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_ids: list[str] | None = Field(None, max_length=100)
    content_types: list[str] | None = Field(None, max_length=10)
    tags: list[Tag] | None = Field(None, max_length=20)
    metadata: dict[Key, Value] | None = Field(None, max_length=20)
    created_after: AwareDatetime | None = None
    created_before: AwareDatetime | None = None


'''
{"query": "how much leave do I get?",
 "top_k": 3,
 "min_score": 0.3,
 "filters": {"tags": ["hr"]}}
 '''
class SearchRequest(BaseModel):
    query: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]
    top_k: int = Field(5, ge=1, le=50)
    min_score: float | None = Field(None, ge=-1, le=1)
    filters: Filters = Field(default_factory=Filters)


class HitOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    score: float
    text: str
