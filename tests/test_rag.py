"""Core retrieval behavior and deterministic synthetic generation."""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cla_eval.rag.azure import AzureBackend
from cla_eval.rag.backends import DemoBackend, cosine, make_backend
from cla_eval.rag.config import AzureSettings, load_config
from cla_eval.rag.documents import demo_split
from cla_eval.rag.pipeline import build, run
from cla_eval.rag.prompts import AUGMENTED, MODES, RESTRICTED, messages
from cla_eval.rag.retrieval import retrieve

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data/synthetic/rag_documents"
QUESTIONS = ROOT / "data/synthetic/rag_questions.csv"


class RagTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/rag.json")
        self.backend = DemoBackend(self.config)

    def test_windows_cover_input_with_overlap(self):
        text = "abcdefghij" * 451
        pieces = demo_split(text, 1500, 150)
        self.assertEqual([start for start, _ in pieces], [0, 1350, 2700, 4050])
        self.assertTrue(all(len(content) <= 1500 for _, content in pieces))
        for start, content in pieces:
            self.assertEqual(content, text[start:start + len(content)])
        self.assertEqual(pieces[-1][0] + len(pieces[-1][1]), len(text))

    def test_prompt_conditions(self):
        baseline = messages("question", "PRIVATE_CONTEXT", "gpt4")
        self.assertEqual(baseline, [{"role": "user", "content": "question"}])
        restricted = messages("question", "context", "domain_restricted_answer")
        augmented = messages("question", "context", "domain_augmented_answer")
        self.assertEqual(restricted[0], augmented[0])
        self.assertIn(RESTRICTED, restricted[1]["content"])
        self.assertIn(AUGMENTED, augmented[1]["content"])
        self.assertIn("8th-grade", restricted[0]["content"])
        with self.assertRaises(ValueError):
            messages("q", "c", "bad-mode")

    def test_offline_roundtrip_and_repeatability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "index.json"
            index = build(DOCUMENTS, index_path, self.config, self.backend)
            second = build(DOCUMENTS, root / "second.json", self.config, self.backend)
            self.assertEqual(index, second)
            self.assertEqual(len(index["chunks"]), 3)
            selected, trace = retrieve("Luma blue journal", index, self.backend)
            self.assertEqual(selected[0]["source"], "luma.txt")
            self.assertEqual(len(trace["deduplicated_candidate_ids"]), 3)
            self.assertLessEqual(len(selected), 5)
            for name in ("run1", "run2"):
                run(QUESTIONS, index_path, root / name, self.backend)
            for name in ("answers.csv", "retrieval.jsonl", "generation.jsonl", "run_metadata.json"):
                self.assertEqual((root / "run1" / name).read_bytes(), (root / "run2" / name).read_bytes())
            with (root / "run1/answers.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 9)
            self.assertEqual({row["model"] for row in rows}, set(MODES))
            self.assertTrue(all(row["answer"].startswith("SYNTHETIC MOCK RESPONSE") for row in rows))
            with self.assertRaises(FileExistsError):
                run(QUESTIONS, index_path, root / "run1", self.backend)
            with self.assertRaises(FileExistsError):
                build(DOCUMENTS, index_path, self.config, self.backend)
            index["backend"] = "azure"
            with self.assertRaises(ValueError):
                retrieve("question", index, self.backend)

    def test_both_retrievers_contribute_and_rerank(self):
        class FixtureBackend(DemoBackend):
            def dense(self, text):
                return {"dense": 1.0, "other": 0.0}

            def sparse(self, text):
                return {"sparse": 1.0}

            def rerank(self, query, chunks):
                return [float(chunk["id"] == "sparse") for chunk in chunks]

        config = replace(self.config, dense_top_k=1, sparse_top_k=1, context_top_k=1)
        chunks = [
            {
                "id": "dense", "source": "d", "start": 0, "text": "dense",
                "dense": {"dense": 1, "other": 0}, "sparse": {"other": 1},
            },
            {
                "id": "sparse", "source": "s", "start": 0, "text": "sparse",
                "dense": {"dense": 0, "other": 1}, "sparse": {"sparse": 1},
            },
        ]
        index = {"backend": "demo", "config": config.to_dict(), "resources": {}, "chunks": chunks}
        selected, trace = retrieve("query", index, FixtureBackend(config))
        self.assertEqual(trace["deduplicated_candidate_ids"], ["dense", "sparse"])
        self.assertEqual(selected[0]["id"], "sparse")

    def test_missing_live_settings_fail_before_network(self):
        with self.assertRaisesRegex(ValueError, "splade_model"):
            make_backend("azure", self.config)
        self.assertEqual(cosine({}, {}), 0)

    def test_azure_vector_payload_and_failed_upload(self):
        config = replace(self.config, splade_model="fixture", splade_revision="fixture", temperature=0)
        settings = AzureSettings(
            "https://fixture.openai.azure.com", "key", "embedding", "chat",
            "https://fixture.search.windows.net", "key", "test-index",
        )
        backend = AzureBackend(config, settings)
        hits = {"value": [{"id": "chunk", "@search.score": 0.8}]}
        with patch.object(backend, "search", return_value=hits) as request:
            self.assertEqual(backend.dense_hits({"0": 0.2, "1": 0.4}, 15, []), [("chunk", 0.8)])
            payload = request.call_args.args[1]
            self.assertEqual(payload["vectorQueries"][0]["k"], 15)
            self.assertEqual(payload["vectorQueries"][0]["vector"], [0.2, 0.4])
            self.assertNotIn("search", payload)
        chunk = {"id": "c", "source": "s", "text": "t", "dense": {"0": 0.2}}
        with patch.object(backend, "search", side_effect=[{}, {"value": [{"status": False}]}]):
            with self.assertRaises(RuntimeError):
                backend.upload([chunk])

    def test_generation_failure_is_logged_without_fabricated_answer(self):
        class FailureBackend(DemoBackend):
            def generate(self, prompt, chunks):
                raise RuntimeError("simulated service error")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "i.json"
            build(DOCUMENTS, index_path, self.config, self.backend)
            with self.assertRaises(RuntimeError):
                run(QUESTIONS, index_path, root / "run", FailureBackend())
            events = [json.loads(line) for line in (root / "run/generation.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["status"], "error")
            with (root / "run/answers.csv").open() as stream:
                self.assertEqual(list(csv.DictReader(stream)), [])


if __name__ == "__main__":
    unittest.main()
