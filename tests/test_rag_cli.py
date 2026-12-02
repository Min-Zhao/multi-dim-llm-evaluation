"""Smoke the same CLI used in the README, including output preservation."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from cla_eval.rag.__main__ import main, parser

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_demo_runs_and_existing_results_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index, output = root / "index.json", root / "run"
            command = [
                "demo", "--index", str(index), "--output", str(output),
                "--config", str(ROOT / "configs/rag.json"),
                "--documents", str(ROOT / "data/synthetic/rag_documents"),
                "--questions", str(ROOT / "data/synthetic/rag_questions.csv"),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                main(command)
            before = (output / "answers.csv").read_bytes()
            self.assertEqual(json.loads((output / "run_metadata.json").read_text())["status"], "completed")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                main(command)
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual((output / "answers.csv").read_bytes(), before)

    def test_generate_rejects_configuration_override(self):
        # Generation must use the config recorded with the existing embeddings.
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["generate", "--config", "different-config.json"])


if __name__ == "__main__":
    unittest.main()
