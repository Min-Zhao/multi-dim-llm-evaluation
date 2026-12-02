"""Azure dense retrieval with local SPLADE and cross-encoder models.

Neural dependencies and checkpoints load only when their methods are called.
"""
from __future__ import annotations

import math
from urllib.parse import quote

from .backends import Hit, Vector, validate_vector
from .config import AzureSettings, RagConfig
from .transport import JsonClient, ServiceError


def dense_values(vector: Vector) -> list[float]:
    validate_vector(vector)
    if set(vector) != {str(i) for i in range(len(vector))}:
        raise ValueError("Dense coordinates must be contiguous indices starting at zero")
    return [vector[str(i)] for i in range(len(vector))]


class AzureBackend:
    name = "azure"
    UPLOAD_BATCH_SIZE = 16

    def __init__(
        self,
        config: RagConfig,
        settings: AzureSettings | None = None,
        client: JsonClient | None = None,
    ) -> None:
        config.validate_live()
        self.config = config
        self.settings = settings or AzureSettings.from_env()
        self.client = client or JsonClient()
        self._tokenizer = None
        self._splade = None
        self._cross_encoder = None

    def resource_identity(self) -> dict[str, str]:
        return self.settings.index_identity()

    def generation_identity(self) -> dict[str, str]:
        return {**self.resource_identity(), "chat_deployment": self.settings.chat_deployment}

    def openai(self, deployment: str, route: str, payload: dict) -> dict:
        name = quote(deployment, safe="")
        version = quote(self.config.openai_api_version, safe="")
        endpoint = self.settings.openai_endpoint.rstrip("/")
        url = f"{endpoint}/openai/deployments/{name}/{route}?api-version={version}"
        return self.client.request("POST", url, self.settings.openai_key, payload)

    def search(self, route: str, payload: dict, *, retry: bool = True) -> dict:
        version = quote(self.config.search_api_version, safe="")
        endpoint = self.settings.search_endpoint.rstrip("/")
        url = f"{endpoint}/{route}?api-version={version}"
        return self.client.request("POST", url, self.settings.search_key, payload, retry=retry)

    def dense(self, text: str) -> Vector:
        response = self.openai(self.settings.embedding_deployment, "embeddings", {"input": [text]})
        try:
            values = response["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError):
            raise ServiceError("Embedding service returned no embedding") from None
        if not isinstance(values, list) or not values:
            raise ServiceError("Embedding service returned an empty or malformed embedding")
        vector = {str(i): value for i, value in enumerate(values)}
        validate_vector(vector)
        return vector

    def _load_splade(self) -> None:
        if self._splade is not None:
            return
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.splade_model, revision=self.config.splade_revision,
        )
        self._splade = AutoModelForMaskedLM.from_pretrained(
            self.config.splade_model, revision=self.config.splade_revision,
        )
        self._splade.eval()

    def sparse(self, text: str) -> Vector:
        import torch

        self._load_splade()
        encoded = self._tokenizer(
            text, return_tensors="pt", truncation=True,
            max_length=self.config.splade_max_tokens,
        )
        with torch.no_grad():
            logits = self._splade(**encoded).logits
            activations = torch.log1p(torch.relu(logits))
            masked = activations * encoded["attention_mask"].unsqueeze(-1)
            weights = masked.max(dim=1).values[0]
        return {
            str(i): float(weights[i])
            for i in torch.nonzero(weights > 0, as_tuple=True)[0].tolist()
        }

    def rerank(self, query: str, chunks: list[dict]) -> list[float]:
        if not chunks:
            return []
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder

            self._cross_encoder = CrossEncoder(
                self.config.reranker_model, revision=self.config.reranker_revision,
            )
        pairs = [(query, chunk["text"]) for chunk in chunks]
        return [float(score) for score in self._cross_encoder.predict(pairs)]

    def generate(self, prompt: list[dict], chunks: list[dict]) -> str:
        response = self.openai(
            self.settings.chat_deployment,
            "chat/completions",
            {"messages": prompt, "temperature": self.config.temperature},
        )
        try:
            choice = response["choices"][0]
            reason = choice.get("finish_reason")
            answer = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ServiceError("Generation service returned a malformed completion") from None
        if reason != "stop":
            raise ServiceError("Generation did not finish normally; inspect the deployment and token limits")
        if not isinstance(answer, str) or not answer.strip():
            raise ServiceError("Generation returned no answer text")
        return answer

    def index_schema(self, dimensions: int) -> dict:
        return {
            "name": self.settings.index_name,
            "fields": [
                {"name": "id", "type": "Edm.String", "key": True},
                {"name": "source", "type": "Edm.String"},
                {"name": "text", "type": "Edm.String", "searchable": True},
                {
                    "name": "embedding", "type": "Collection(Edm.Single)",
                    "searchable": True, "dimensions": dimensions,
                    "vectorSearchProfile": "cla-vector",
                },
            ],
            "vectorSearch": {
                "algorithms": [{
                    "name": "cla-hnsw", "kind": "hnsw",
                    "hnswParameters": {"metric": "cosine"},
                }],
                "profiles": [{"name": "cla-vector", "algorithm": "cla-hnsw"}],
            },
        }

    def upload(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("Cannot upload an empty corpus")
        vectors = [dense_values(chunk["dense"]) for chunk in chunks]
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise ValueError("All dense embeddings must have the same dimensions")
        # Create instead of update; retries are disabled for this mutation.
        self.search("indexes", self.index_schema(dimensions), retry=False)
        for start in range(0, len(chunks), self.UPLOAD_BATCH_SIZE):
            batch = [
                {
                    "@search.action": "upload", "id": chunk["id"],
                    "source": chunk["source"], "text": chunk["text"],
                    "embedding": vector,
                }
                for chunk, vector in zip(
                    chunks[start:start + self.UPLOAD_BATCH_SIZE],
                    vectors[start:start + self.UPLOAD_BATCH_SIZE],
                )
            ]
            result = self.search(
                f"indexes/{self.settings.index_name}/docs/index", {"value": batch},
            )
            items = result.get("value", [])
            expected = {chunk["id"] for chunk in batch}
            if (not isinstance(items, list) or len(items) != len(batch)
                    or any(not isinstance(item, dict) or item.get("status") is not True for item in items)
                    or {item.get("key") for item in items} != expected):
                raise ServiceError(
                    "Chunk upload was incomplete; inspect the new search index before using it"
                )

    def dense_hits(self, vector: Vector, top_k: int, chunks: list[dict]) -> list[Hit]:
        result = self.search(
            f"indexes/{self.settings.index_name}/docs/search",
            {
                "vectorQueries": [{
                    "kind": "vector", "vector": dense_values(vector),
                    "fields": "embedding", "k": top_k,
                }],
                "select": "id", "top": top_k,
            },
        )
        try:
            hits = [(item["id"], float(item["@search.score"])) for item in result["value"]]
        except (KeyError, TypeError, ValueError):
            raise ServiceError("Search returned malformed vector hits") from None
        if any(not isinstance(key, str) or not math.isfinite(score) for key, score in hits):
            raise ServiceError("Search returned invalid vector hits")
        return hits
