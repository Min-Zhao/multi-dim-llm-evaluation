"""Build a retrieval index and generate a traceable three-condition answer set."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TextIO

from .backends import Backend, validate_backend
from .config import RagConfig
from .documents import chunk_documents
from .prompts import MODES, messages
from .retrieval import format_context, retrieve
from .storage import SCHEMA_VERSION, load_index, save_new_json, update_json, validate_index

ANSWER_COLUMNS = ["question_id", "question", "model", "answer_order", "answer"]
RUNTIME_PACKAGES = (
    "langchain-text-splitters", "transformers", "torch", "sentence-transformers",
    "pypdf", "python-docx",
)


def build(
    documents: str | Path,
    index_path: str | Path,
    config: RagConfig,
    backend: Backend,
) -> dict:
    index_path = Path(index_path)
    if index_path.exists():
        raise FileExistsError("Choose a new index file; existing files are not overwritten")
    if config != backend.config:
        raise ValueError("Build configuration must match the selected backend")
    chunks = chunk_documents(documents, config, backend.name)
    for chunk in chunks:
        chunk["dense"] = backend.dense(chunk["text"])
        chunk["sparse"] = backend.sparse(chunk["text"])
    index = {
        "schema_version": SCHEMA_VERSION,
        "backend": backend.name,
        "config": config.to_dict(),
        "resources": backend.resource_identity(),
        "chunks": chunks,
    }
    validate_index(index)
    backend.upload(chunks)
    save_new_json(index_path, index)
    return index


def read_questions(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"question_id", "question"}.issubset(reader.fieldnames or []):
            raise ValueError("Questions CSV requires question_id and question columns")
        questions = []
        ids = set()
        for row in reader:
            question_id = (row.get("question_id") or "").strip()
            question = row.get("question") or ""
            if not question_id or not question.strip():
                raise ValueError(f"Questions CSV has a missing ID or question on line {reader.line_num}")
            if question_id in ids:
                raise ValueError(f"Duplicate question_id on line {reader.line_num}")
            ids.add(question_id)
            questions.append({"question_id": question_id, "question": question})
    if not questions:
        raise ValueError("Questions CSV is empty")
    return questions


def runtime_versions() -> dict:
    packages = {}
    for name in RUNTIME_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "packages": packages}


def write_event(stream: TextIO, record: dict) -> None:
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def generate_question(
    question: dict[str, str],
    selected: list[dict],
    backend: Backend,
    writer: csv.DictWriter,
    answers: TextIO,
    generation: TextIO,
    metadata: dict,
) -> None:
    context = format_context(selected)
    for order, mode in enumerate(MODES, 1):
        prompt = messages(question["question"], context, mode)
        record = {"question_id": question["question_id"], "model": mode, "messages": prompt}
        try:
            answer = backend.generate(prompt, [] if mode == "gpt4" else selected)
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Generator returned no answer text")
        except Exception as error:
            write_event(generation, {**record, "status": "error", "error_type": type(error).__name__})
            raise
        write_event(generation, {**record, "status": "ok", "answer": answer})
        writer.writerow({**question, "model": mode, "answer_order": order, "answer": answer})
        answers.flush()
        metadata["answers_written"] += 1


def run(
    questions_path: str | Path,
    index_path: str | Path,
    output: str | Path,
    backend: Backend,
) -> dict:
    index = load_index(index_path)
    validate_backend(index, backend)
    questions = read_questions(questions_path)
    output = Path(output)
    # Reserving a fresh directory prevents two runs from interleaving their logs.
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        **runtime_versions(),
        "backend": backend.name,
        "config": index["config"],
        "resources": backend.generation_identity(),
        "index_sha256": hashlib.sha256(Path(index_path).read_bytes()).hexdigest(),
        "questions_sha256": hashlib.sha256(Path(questions_path).read_bytes()).hexdigest(),
        "status": "running",
        "expected_answers": len(questions) * len(MODES),
        "answers_written": 0,
        "notice": (
            "MOCK answers; no LLM calls" if backend.name == "demo"
            else "Live generation; reconstructed implementation"
        ),
    }
    metadata_path = output / "run_metadata.json"
    save_new_json(metadata_path, metadata)
    try:
        with (
            (output / "answers.csv").open("x", newline="", encoding="utf-8") as answers,
            (output / "retrieval.jsonl").open("x", encoding="utf-8") as retrieval,
            (output / "generation.jsonl").open("x", encoding="utf-8") as generation,
        ):
            writer = csv.DictWriter(answers, fieldnames=ANSWER_COLUMNS)
            writer.writeheader()
            for question in questions:
                try:
                    selected, trace = retrieve(question["question"], index, backend)
                except Exception as error:
                    write_event(retrieval, {
                        "question_id": question["question_id"],
                        "status": "error", "error_type": type(error).__name__,
                    })
                    raise
                write_event(retrieval, {"question_id": question["question_id"], "status": "ok", **trace})
                generate_question(question, selected, backend, writer, answers, generation, metadata)
    except BaseException as error:
        metadata.update(status="failed", error_type=type(error).__name__)
        update_json(metadata_path, metadata)
        raise
    metadata["status"] = "completed"
    update_json(metadata_path, metadata)
    return metadata
