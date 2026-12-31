import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import ValidationError

from app.api.schemas import DocumentOut, HitOut, SearchRequest, UploadMetadata
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.domain.errors import DomainError, InvalidDocument, NotFound
from app.domain.models import SearchFilters

log = logging.getLogger(__name__)
api_key_header = APIKeyHeader(name="X-API-Key")


class InlineQueue:
    """Runs after the response is sent. For development: jobs are lost on restart."""

    def __init__(self, tasks: BackgroundTasks, container: Container):
        self.tasks, self.container = tasks, container

    def enqueue(self, tenant_id: str, document_id: str) -> None:
        self.tasks.add_task(self._run, tenant_id, document_id)

    def _run(self, tenant_id, document_id):
        try:
            self.container.ingestion.process(tenant_id, document_id)
        except Exception:
            log.exception("processing failed for %s", document_id)


def create_app(settings: Settings | None = None) -> FastAPI:
    # This runs once when the server starts, building the database, Chroma store and
    # services.
    # Code after yield would run at shutdown, but there's none.
    # Tests pass their own settings; otherwise they come from the environment.
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.container = build_container(settings or get_settings())
        yield

    app = FastAPI(title="Document search", lifespan=lifespan)

    def container(request: Request) -> Container:
        return request.app.state.container

    Deps = Annotated[Container, Depends(container)]

    def tenant(c: Deps, key: Annotated[str, Depends(api_key_header)]) -> str:
        for known, tenant_id in c.settings.api_keys.items():
            if secrets.compare_digest(known.encode(), key.encode()):
                return tenant_id
        raise HTTPException(401, "Invalid API key")

    Tenant = Annotated[str, Depends(tenant)]

    # This registers the function to run whenever a DomainError or any subclass
    # escapes a route or dependency.
    @app.exception_handler(DomainError)
    async def on_domain_error(_: Request, exc: DomainError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    # Plain `def` endpoints run in a threadpool, so blocking I/O does not stall the
    # event loop.

    # File() and Form() mean the request is multipart/form-data. Because a file can't
    # travel in an ordinary JSON body, the extra details are sent as a JSON string
    # and parsed by hand:
    @app.post("/documents", status_code=202, response_model=DocumentOut)
    def upload(
        c: Deps,
        tenant_id: Tenant,
        background: BackgroundTasks,
        file: Annotated[UploadFile, File()],
        info: Annotated[str, Form()] = "{}",
    ):
        try:
            extra = UploadMetadata.model_validate_json(info)
        except ValidationError as exc:
            raise InvalidDocument(f"Invalid info: {exc.errors()[0]['msg']}") from None

        # It reads at most one byte over the limit. That's enough for submit to
        # detect an oversized file, without loading all of it into the app's bytes.
        data = file.file.read(c.settings.max_upload_bytes + 1)

        if c.settings.task_mode == "celery":
            from ..worker import CeleryQueue

            queue = CeleryQueue()
        else:
            queue = InlineQueue(background, c)

        return c.ingestion.submit(
            tenant_id, file.filename or "", data, extra.tags, extra.metadata, queue,
        )

    # Query(ge=1, le=100) means greater than or equal to 1 and less than or equal to
    # 100. A value outside that range gets a 422 before your function runs.
    @app.get("/documents", response_model=list[DocumentOut])
    def list_documents(
        c: Deps,
        tenant_id: Tenant,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return c.repo.list(tenant_id, limit, offset)

    @app.get("/documents/{document_id}", response_model=DocumentOut)
    def get_document(document_id: str, c: Deps, tenant_id: Tenant):
        if doc := c.repo.get(tenant_id, document_id):
            return doc
        raise NotFound("Document not found")

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: str, c: Deps, tenant_id: Tenant):
        c.ingestion.delete(tenant_id, document_id)

    @app.post("/search", response_model=list[HitOut])
    def search(body: SearchRequest, c: Deps, tenant_id: Tenant):
        return c.search.search(
            tenant_id,
            body.query,
            body.top_k,
            SearchFilters(**body.filters.model_dump()),
            body.min_score,
        )

    return app
