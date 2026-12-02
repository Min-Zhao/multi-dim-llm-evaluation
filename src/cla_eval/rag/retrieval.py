"""Dense/sparse candidate union followed by query–chunk reranking."""
from __future__ import annotations

import math
from .backends import Backend, top_hits, validate_backend, validate_vector
from .config import RagConfig


def retrieve(query: str, index: dict, backend: Backend) -> tuple[list[dict], dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be nonempty text")
    validate_backend(index, backend)
    config = RagConfig.from_dict(index["config"])
    chunks = index["chunks"]
    lookup = {chunk["id"]: chunk for chunk in chunks}
    dense = backend.dense(query)
    sparse = backend.sparse(query)
    validate_vector(dense)
    validate_vector(sparse, allow_empty=True)
    if set(dense) != set(chunks[0]["dense"]):
        raise ValueError("Query embedding dimensions differ from indexed embeddings")
    dense_hits = backend.dense_hits(dense, config.dense_top_k, chunks)
    sparse_hits = top_hits(sparse, chunks, "sparse", config.sparse_top_k)
    # Preserve dense order, then append previously unseen sparse candidates.
    ids = list(dict.fromkeys(key for key, _ in dense_hits + sparse_hits))
    if not ids:
        raise ValueError("No retrieval candidates were returned")
    if any(key not in lookup for key in ids):
        raise ValueError("Remote index contains chunks absent from the local manifest")
    candidates = [lookup[key] for key in ids]
    scores = backend.rerank(query, candidates)
    if len(scores) != len(candidates):
        raise ValueError("Reranker must return exactly one score per candidate")
    if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores):
        raise ValueError("Reranker returned a non-finite or nonnumeric score")
    ranked = sorted(zip(candidates, scores), key=lambda item: (-item[1], item[0]["id"]))
    selected = [
        {
            "id": chunk["id"], "source": chunk["source"], "start": chunk["start"],
            "text": chunk["text"], "rerank_score": float(score),
        }
        for chunk, score in ranked[:config.context_top_k]
    ]
    trace = {
        "dense_hits": dense_hits,
        "sparse_hits": sparse_hits,
        "deduplicated_candidate_ids": ids,
        "selected_chunks": selected,
    }
    return selected, trace


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{number}] {chunk['source']}\n{chunk['text']}"
        for number, chunk in enumerate(chunks, 1)
    )
