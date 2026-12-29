import io
import json

import pytest
from docx import Document as Docx
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings
from app.domain.errors import Busy
from app.services.chunking import split_text

A, B = {"X-API-Key": "key-a"}, {"X-API-Key": "key-b"}


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        _env_file=None, api_keys={"key-a": "a", "key-b": "b"},
        database_url=f"sqlite:///{tmp_path}/db.sqlite", storage_dir=str(tmp_path / "up"),
        chroma_path=str(tmp_path / "chroma"), embedding_provider="hashing",
        max_upload_bytes=100_000)
    with TestClient(create_app(settings)) as c:
        yield c


def upload(client, name="cats.txt", body=b"Cats purr and sleep all day.", headers=A, **info):
    return client.post("/documents", headers=headers, files={"file": (name, body)},
                       data={"info": json.dumps(info)})


def search(client, query="cats purr", headers=A, **filters):
    return client.post("/search", headers=headers,
                       json={"query": query, "filters": filters}).json()


def test_upload_index_search_delete(client):
    doc_id = upload(client).json()["id"]
    assert client.get(f"/documents/{doc_id}", headers=A).json()["status"] == "ready"
    assert search(client)[0]["document_id"] == doc_id
    assert upload(client).json()["id"] == doc_id  # deduplicated
    assert client.delete(f"/documents/{doc_id}", headers=A).status_code == 204
    assert search(client) == []


def test_tenants_are_isolated(client):
    doc_id = upload(client).json()["id"]
    assert search(client, headers=B) == []
    assert search(client, headers=B, document_ids=[doc_id]) == []
    assert client.get(f"/documents/{doc_id}", headers=B).status_code == 404
    assert client.delete(f"/documents/{doc_id}", headers=B).status_code == 404
    assert client.get("/documents", headers={"X-API-Key": "nope"}).status_code == 401


def test_metadata_filters(client):
    upload(client, tags=["pets"], metadata={"year": 2026})
    upload(client, "dogs.md", b"Dogs bark at cats.", tags=["pets", "dogs"])
    assert [h["filename"] for h in search(client, tags=["dogs"])] == ["dogs.md"]
    assert [h["filename"] for h in search(client, metadata={"year": 2026})] == ["cats.txt"]
    assert len(search(client, tags=["pets"])) == 2
    assert search(client, created_before="2000-01-01T00:00:00Z") == []


def test_docx(client):
    buffer, doc = io.BytesIO(), Docx()
    doc.add_paragraph("Quarterly revenue grew strongly.")
    doc.save(buffer)
    assert upload(client, "r.docx", buffer.getvalue()).status_code == 202
    assert search(client, "quarterly revenue")[0]["filename"] == "r.docx"


def test_bad_input(client):
    assert upload(client, "x.exe").status_code == 415
    assert upload(client, body=b"").status_code == 422
    assert upload(client, body=b"x" * 100_001).status_code == 413
    assert upload(client, tags=["bad tag!"]).status_code == 422
    broken = upload(client, "broken.pdf", b"not a pdf").json()
    assert client.get(f"/documents/{broken['id']}", headers=A).json()["status"] == "failed"


def test_transient_failure_can_be_retried(client):
    embedder = client.app.state.container.ingestion.embedder
    real = embedder.embed
    def boom(_): raise ConnectionError
    embedder.embed = boom
    doc_id = upload(client).json()["id"]
    assert client.get(f"/documents/{doc_id}", headers=A).json()["status"] == "failed"
    embedder.embed = real
    upload(client)
    assert client.get(f"/documents/{doc_id}", headers=A).json()["status"] == "ready"


def test_chunking_respects_size_and_keeps_all_words():
    text = " ".join(f"w{i}." for i in range(500))
    chunks = split_text(text, 120, 30)
    assert all(len(c) <= 120 for c in chunks)
    assert set(text.split()) <= {w for c in chunks for w in c.split()}
    assert split_text("x" * 250, 100, 10)[0] == "x" * 100


def test_crashed_worker_claim_is_recovered(client):
    service = client.app.state.container.ingestion
    real = service.process
    service.process = lambda *_: None  # accept the upload but do not index it
    doc_id = upload(client).json()["id"]
    service.process = real
    assert service.repo.claim("a", doc_id, 900)  # a worker claims it, then "dies"
    with pytest.raises(Busy):
        service.process("a", doc_id)
    service.stale_after = -1
    service.process("a", doc_id)
    assert service.repo.get("a", doc_id).status == "ready"
