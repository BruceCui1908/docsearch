# Document ingestion and semantic search

Upload TXT, Markdown, PDF or DOCX files and search them in natural language.

## Architecture

    api  ->  services  ->  domain (models, ports)  <-  infrastructure (Chroma, OpenAI, SQL, disk)

`container.py` wires the adapters; `worker.py` runs indexing under Celery.
The SQL database is the source of truth. Search only returns documents marked `ready`.

## Run with Docker

    cp .env.example .env    # set the keys and password
    docker compose up --build

## Run locally (no Docker, no OpenAI)

    pip install -r requirements-dev.txt
    API_KEYS='{"dev-key":"me"}' EMBEDDING_PROVIDER=hashing \
      uvicorn app.api.main:create_app --factory
    pytest

The `hashing` embedder only matches shared words. Use `openai` for semantic search.

## Use

    curl -H "X-API-Key: dev-key" -F file=@notes.pdf \
      -F 'info={"tags":["hr"],"metadata":{"year":2026}}' localhost:8000/documents
    curl -H "X-API-Key: dev-key" localhost:8000/documents
    curl -H "X-API-Key: dev-key" -H "Content-Type: application/json" localhost:8000/search \
      -d '{"query":"how much leave do I get?","top_k":5,"filters":{"tags":["hr"]}}'
    curl -X DELETE -H "X-API-Key: dev-key" localhost:8000/documents/<id>

Interactive API docs are at `/docs`. Uploading a `failed` or stuck file again retries it.
Uploading identical bytes returns the existing document (its original tags are kept).

## Before going to production

- Put a reverse proxy in front for TLS, rate limits and a request body size cap
  (the app checks size only after the server has received the upload).
- Replace `create_all` with Alembic migrations before the schema first changes.
- Replace static API keys with your identity provider.
- For multiple hosts, implement `FileStorage` for object storage.
- Run PDF parsing with memory limits on the worker; hostile files can be expensive.
- No OCR, and `/health` is liveness only (it does not check dependencies).
- Documents are sent to OpenAI for embedding; confirm that is acceptable for your data.
- After changing the embedding model or chunk settings, existing documents must be re-indexed.
