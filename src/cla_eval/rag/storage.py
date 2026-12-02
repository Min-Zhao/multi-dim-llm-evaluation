"""Validated index manifests and small JSON persistence helpers."""
from __future__ import annotations

import json
from pathlib import Path

from .backends import validate_vector
from .config import RagConfig

SCHEMA_VERSION = 1


def validate_index(index: dict) -> RagConfig:
    if not isinstance(index, dict) or index.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported index manifest; rebuild it with the current code")
    if index.get("backend") not in {"demo", "azure"}:
        raise ValueError("Index manifest has an unknown backend")
    config = RagConfig.from_dict(index.get("config"))
    resources = index.get("resources")
    if not isinstance(resources, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in resources.items()
    ):
        raise ValueError("Index manifest requires a resource identity mapping")
    chunks = index.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Index manifest requires at least one chunk")
    ids = set()
    coordinates = None
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ValueError("Index chunks must be JSON objects")
        for name in ("id", "source", "text"):
            if not isinstance(chunk.get(name), str) or not chunk[name].strip():
                raise ValueError(f"Index chunk requires nonempty {name}")
        if chunk["id"] in ids:
            raise ValueError("Index manifest contains duplicate chunk IDs")
        ids.add(chunk["id"])
        if type(chunk.get("start")) is not int or chunk["start"] < 0:
            raise ValueError("Index chunk requires a nonnegative source offset")
        validate_vector(chunk.get("dense"))
        validate_vector(chunk.get("sparse"), allow_empty=True)
        if coordinates is None:
            coordinates = set(chunk["dense"])
        elif set(chunk["dense"]) != coordinates:
            raise ValueError("Dense vector dimensions differ across indexed chunks")
    return config


def load_index(path: str | Path) -> dict:
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_index(index)
    return index


def save_new_json(path: str | Path, value: dict) -> None:
    """Exclusive create; remove our incomplete write if serialization fails."""
    path = Path(path)
    encoded = json.dumps(value, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        try:
            stream.write(encoded)
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def update_json(path: Path, value: dict) -> None:
    """Replace an owned run metadata file atomically, including failure status."""
    encoded = json.dumps(value, indent=2, allow_nan=False)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(path)
