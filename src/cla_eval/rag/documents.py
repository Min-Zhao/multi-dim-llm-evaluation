"""Document extraction and chunking, independent of retrieval and generation."""
from __future__ import annotations

import hashlib
from pathlib import Path
from .config import RagConfig

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        from pypdf import PdfReader

        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        from docx import Document

        document = Document(path)
        # Include table cells, which can contain important source content.
        # Layout order is not preserved between paragraphs and tables.
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        tables = [" | ".join(cell.text for cell in row.cells)
                  for table in document.tables for row in table.rows]
        return "\n\n".join(paragraphs + tables)
    raise ValueError(f"Unsupported document extension: {suffix}")


def demo_split(text: str, size: int, overlap: int) -> list[tuple[int, str]]:
    """Character windows for the offline fixture, not the study's recursive splitter."""
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    pieces = []
    for start in range(0, len(text), size - overlap):
        pieces.append((start, text[start:start + size]))
        if start + size >= len(text):
            break
    return pieces


def chunk_documents(directory: str | Path, config: RagConfig, backend: str) -> list[dict]:
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Document directory does not exist: {root}")
    if backend not in {"demo", "azure"}:
        raise ValueError(f"Unknown backend: {backend}")
    splitter = None
    if backend == "azure":
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            add_start_index=True,
        )
    chunks = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = read_document(path)
        if not text.strip():
            raise ValueError(f"No extractable text in {path.name}; OCR is not included")
        source = path.relative_to(root).as_posix()
        if splitter is None:
            pieces = demo_split(text, config.chunk_size, config.chunk_overlap)
        else:
            pieces = [(part.metadata["start_index"], part.page_content)
                      for part in splitter.create_documents([text])]
        for position, content in pieces:
            if not content.strip():
                continue
            if position < 0:
                raise ValueError(f"Could not determine a chunk's source offset in {source}")
            identity = f"{source}\0{position}\0{content}"
            chunks.append({
                "id": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                "source": source,
                "start": position,
                "text": content,
            })
    if not chunks:
        raise ValueError("No supported documents found")
    return chunks
