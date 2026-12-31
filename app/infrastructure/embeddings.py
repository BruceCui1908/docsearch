import hashlib
import math
import re

from openai import OpenAI


# This class is a small wrapper around OpenAI's embeddings API. It turns text into
# vectors, lists of numbers where texts with similar meanings end up close together.
class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str):
        self.name = model
        self._client = OpenAI(api_key=api_key, max_retries=4, timeout=30)

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self.name, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


class HashingEmbedder:
    """Deterministic bag-of-words vectors for tests and offline demos. NOT semantic."""
    name = "hashing-256"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    @staticmethod
    def _one(text: str, dim: int = 256) -> list[float]:
        vector = [0.0] * dim
        for word in re.findall(r"\w+", text.lower()):
            vector[
                int.from_bytes(hashlib.sha256(word.encode()).digest()[:4]) % dim
            ] += 1
        norm = math.sqrt(sum(v * v for v in vector))
        if not norm:
            vector[0] = norm = 1.0
        return [v / norm for v in vector]
