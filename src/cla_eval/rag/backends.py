"""Backend interface, vector utilities, and deterministic offline implementation."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Protocol

from .config import RagConfig

Vector = dict[str, float]
Hit = tuple[str, float]


def validate_vector(vector: object, *, allow_empty: bool = False) -> None:
    if not isinstance(vector, dict) or (not vector and not allow_empty):
        raise ValueError("Expected a nonempty vector mapping")
    for key, value in vector.items():
        if (not isinstance(key, str) or type(value) not in (int, float)
                or not math.isfinite(value)):
            raise ValueError("Vector coordinates must have string keys and finite numeric weights")


def cosine(a: Vector, b: Vector) -> float:
    denominator = math.sqrt(sum(value ** 2 for value in a.values()))
    denominator *= math.sqrt(sum(value ** 2 for value in b.values()))
    return sum(value * b.get(key, 0) for key, value in a.items()) / denominator if denominator else 0.0


def top_hits(vector: Vector, chunks: list[dict], field: str, limit: int) -> list[Hit]:
    scores = [(chunk["id"], cosine(vector, chunk[field])) for chunk in chunks]
    return sorted(scores, key=lambda item: (-item[1], item[0]))[:limit]


def validate_backend(index: dict, backend: Backend) -> None:
    """Reject a different backend, method config, or resource before remote calls."""
    if index["backend"] != backend.name:
        raise ValueError("Index/backend mismatch; rebuild the index for the selected backend")
    if RagConfig.from_dict(index["config"]) != backend.config:
        raise ValueError("Backend configuration differs from the indexed configuration")
    if index["resources"] != backend.resource_identity():
        raise ValueError("Backend resources differ from the indexed resources")


class Backend(Protocol):
    name: str
    config: RagConfig

    def dense(self, text: str) -> Vector: ...
    def sparse(self, text: str) -> Vector: ...
    def dense_hits(self, vector: Vector, top_k: int, chunks: list[dict]) -> list[Hit]: ...
    def rerank(self, query: str, chunks: list[dict]) -> list[float]: ...
    def generate(self, prompt: list[dict], chunks: list[dict]) -> str: ...
    def upload(self, chunks: list[dict]) -> None: ...
    def resource_identity(self) -> dict[str, str]: ...
    def generation_identity(self) -> dict[str, str]: ...


class DemoBackend:
    """Test doubles, never substitutes for live inference after a failure."""

    name = "demo"
    DIMENSIONS = 128

    def __init__(self, config: RagConfig | None = None) -> None:
        self.config = config or RagConfig()

    @staticmethod
    def sparse(text: str) -> Vector:
        return dict(Counter(re.findall(r"[a-z0-9]+", text.lower())))

    def dense(self, text: str) -> Vector:
        # Stable hashing keeps the demonstration independent of Python hash seeds.
        values = {str(i): 0.0 for i in range(self.DIMENSIONS)}
        for word, count in self.sparse(text).items():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            coordinate = int.from_bytes(digest[:4], "big") % self.DIMENSIONS
            values[str(coordinate)] += count
        return values

    def dense_hits(self, vector: Vector, top_k: int, chunks: list[dict]) -> list[Hit]:
        return top_hits(vector, chunks, "dense", top_k)

    def rerank(self, query: str, chunks: list[dict]) -> list[float]:
        query_vector = self.sparse(query)
        return [cosine(query_vector, self.sparse(chunk["text"])) for chunk in chunks]

    @staticmethod
    def generate(prompt: list[dict], chunks: list[dict]) -> str:
        if len(prompt) == 1:
            return "SYNTHETIC MOCK RESPONSE: no retrieved context. No language model was called."
        if not chunks:
            return "SYNTHETIC MOCK RESPONSE: no context available."
        return (
            "SYNTHETIC MOCK RESPONSE (verbatim retrieved excerpt; no language model called): "
            + chunks[0]["text"]
        )

    @staticmethod
    def upload(chunks: list[dict]) -> None:
        """The offline index is persisted locally by the pipeline."""

    @staticmethod
    def resource_identity() -> dict[str, str]:
        return {}

    def generation_identity(self) -> dict[str, str]:
        return self.resource_identity()


def make_backend(name: str, config: RagConfig) -> Backend:
    if name == "demo":
        return DemoBackend(config)
    if name == "azure":
        from .azure import AzureBackend

        return AzureBackend(config)
    raise ValueError(f"Unknown backend: {name}")
