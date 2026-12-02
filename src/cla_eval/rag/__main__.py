"""Build or run the RAG pipeline; the offline demo needs only Python."""
from __future__ import annotations

import argparse
from pathlib import Path

from .backends import make_backend
from .config import RagConfig, load_config
from .pipeline import build, run
from .storage import load_index
from .transport import ServiceError


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("demo", "Run the complete synthetic example without models or network access"),
        ("build", "Extract documents, encode chunks, and create an index"),
        ("generate", "Generate three answer configurations from an existing index"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--index", type=Path, default=Path("outputs/rag_index.json"))
        command.add_argument(
            "--backend", choices=["demo"] if name == "demo" else ["demo", "azure"], default="demo",
        )
        if name != "generate":
            command.add_argument("--config", type=Path, default=Path("configs/rag.json"))
            command.add_argument("--documents", type=Path, default=Path("data/synthetic/rag_documents"))
        if name != "build":
            command.add_argument("--questions", type=Path, default=Path("data/synthetic/rag_questions.csv"))
            command.add_argument("--output", type=Path, default=Path("outputs/rag_demo"))
    return root


def main(argv: list[str] | None = None) -> None:
    command_parser = parser()
    args = command_parser.parse_args(argv)
    try:
        if args.command == "generate":
            config = RagConfig.from_dict(load_index(args.index)["config"])
        else:
            config = load_config(args.config)
        if args.command == "demo" and args.output.exists():
            raise FileExistsError("Choose a new output directory; existing results are preserved")
        backend = make_backend(args.backend, config)
        if args.command in {"demo", "build"}:
            build(args.documents, args.index, config, backend)
        if args.command in {"demo", "generate"}:
            result = run(args.questions, args.index, args.output, backend)
            print(f"Wrote {result['answers_written']} answers to {args.output}")
        else:
            print(f"Created {args.backend} index at {args.index}")
    except (ValueError, OSError, ImportError, ServiceError) as error:
        command_parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
