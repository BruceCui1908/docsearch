import hashlib
from pathlib import Path


class LocalFileStorage:
    """Paths are built from a tenant hash and a server-generated id, never from user input."""

    def __init__(self, root: str):
        self.root = Path(root)

    def _path(self, tenant_id: str, document_id: str) -> Path:
        return self.root / hashlib.sha256(tenant_id.encode()).hexdigest()[:16] / document_id

    def save(self, tenant_id, document_id, data: bytes) -> None:
        path = self._path(tenant_id, document_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(path)  # atomic

    def load(self, tenant_id, document_id) -> bytes:
        return self._path(tenant_id, document_id).read_bytes()

    def delete(self, tenant_id, document_id) -> None:
        self._path(tenant_id, document_id).unlink(missing_ok=True)
