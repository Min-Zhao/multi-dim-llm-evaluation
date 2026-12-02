"""Validated method settings and Azure connection settings."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class RagConfig:
    """Reported study settings plus explicitly identified implementation defaults."""

    chunk_size: int = 1500
    chunk_overlap: int = 150
    dense_top_k: int = 15
    sparse_top_k: int = 15
    context_top_k: int = 5
    dense_model_reported: str = "text-embedding-ada-002"
    generator_model_reported: str = "gpt-4-0125-preview"
    splade_model: str | None = None
    splade_revision: str | None = None
    splade_max_tokens: int = 512
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L12-v2"
    reranker_revision: str | None = None
    temperature: float | None = None
    openai_api_version: str = "2024-10-21"
    search_api_version: str = "2024-07-01"

    def __post_init__(self) -> None:
        for name in ("chunk_size", "dense_top_k", "sparse_top_k", "context_top_k", "splade_max_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.chunk_overlap) is not int or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require 0 <= chunk_overlap < chunk_size")
        for name in (
            "dense_model_reported", "generator_model_reported", "reranker_model",
            "openai_api_version", "search_api_version",
        ):
            self._validate_text(name, getattr(self, name))
        for name in ("splade_model", "splade_revision", "reranker_revision"):
            value = getattr(self, name)
            if value is not None:
                self._validate_text(name, value)
        if self.temperature is not None:
            if (type(self.temperature) not in (int, float)
                    or not math.isfinite(self.temperature)
                    or not 0 <= self.temperature <= 2):
                raise ValueError("temperature must be a finite number between 0 and 2")

    @staticmethod
    def _validate_text(name: str, value: object) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")

    def validate_live(self) -> None:
        for name in ("splade_model", "splade_revision", "temperature"):
            if getattr(self, name) is None:
                raise ValueError(
                    f"Set {name} explicitly; it is not reported in the study supplement"
                )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> RagConfig:
        if not isinstance(values, dict):
            raise ValueError("RAG configuration must be a JSON object")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown RAG configuration fields: {', '.join(sorted(unknown))}")
        return cls(**values)


def load_config(path: str | Path) -> RagConfig:
    return RagConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class AzureSettings:
    """Connection details stay outside method config and are never serialized with keys."""

    openai_endpoint: str
    openai_key: str = field(repr=False)
    embedding_deployment: str
    chat_deployment: str
    search_endpoint: str
    search_key: str = field(repr=False)
    index_name: str

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Azure setting {field.name} must not be empty")
        for endpoint in (self.openai_endpoint, self.search_endpoint):
            parsed = urlsplit(endpoint)
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                    or parsed.password or parsed.query or parsed.fragment or parsed.path.strip("/")):
                raise ValueError(
                    "Use an HTTPS Azure resource endpoint without credentials, paths, or query parameters"
                )
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,126}[a-z0-9]", self.index_name):
            raise ValueError(
                "Azure search index names must contain 3–128 lowercase letters, digits, or hyphens"
            )

    @classmethod
    def from_env(cls) -> AzureSettings:
        variables = {
            "openai_endpoint": "AZURE_OPENAI_ENDPOINT",
            "openai_key": "AZURE_OPENAI_API_KEY",
            "embedding_deployment": "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
            "chat_deployment": "AZURE_OPENAI_CHAT_DEPLOYMENT",
            "search_endpoint": "AZURE_SEARCH_ENDPOINT",
            "search_key": "AZURE_SEARCH_API_KEY",
            "index_name": "AZURE_SEARCH_INDEX",
        }
        missing = [name for name in variables.values() if not os.environ.get(name, "").strip()]
        if missing:
            raise ValueError(f"Set the required environment variables: {', '.join(missing)}")
        values = {field: os.environ[name].strip() for field, name in variables.items()}
        values["openai_endpoint"] = values["openai_endpoint"].rstrip("/")
        values["search_endpoint"] = values["search_endpoint"].rstrip("/")
        return cls(**values)

    def index_identity(self) -> dict[str, str]:
        return {
            "openai_endpoint": self.openai_endpoint.rstrip("/"),
            "embedding_deployment": self.embedding_deployment,
            "search_endpoint": self.search_endpoint.rstrip("/"),
            "index_name": self.index_name,
        }
