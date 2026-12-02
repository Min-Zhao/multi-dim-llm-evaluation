"""Check validation and failure paths without scientific or cloud dependencies."""
import copy
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from cla_eval.rag.backends import DemoBackend
from cla_eval.rag.config import AzureSettings, RagConfig
from cla_eval.rag.pipeline import build, read_questions, run
from cla_eval.rag.retrieval import retrieve
from cla_eval.rag.storage import load_index

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ROOT / "data/synthetic/rag_documents"
QUESTIONS = ROOT / "data/synthetic/rag_questions.csv"


class ValidationTests(unittest.TestCase):
    def test_invalid_method_configurations_are_rejected(self):
        for values in (
            {"chunk_size": True}, {"chunk_overlap": 1500}, {"chunk_overlap": -1},
            {"dense_top_k": 0}, {"context_top_k": 1.5}, {"splade_max_tokens": False},
            {"temperature": float("nan")}, {"temperature": True}, {"temperature": 3},
            {"splade_model": " "}, {"search_api_version": None}, {"unexpected_setting": 1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                RagConfig.from_dict(values)
        self.assertEqual(RagConfig.from_dict(RagConfig().to_dict()), RagConfig())

    def test_azure_connections_validate_without_loading_models(self):
        values = dict(
            openai_endpoint="https://fixture.openai.azure.com", openai_key="private-openai-key",
            embedding_deployment="embedding", chat_deployment="chat",
            search_endpoint="https://fixture.search.windows.net", search_key="private-search-key",
            index_name="test-index",
        )
        settings = AzureSettings(**values)
        self.assertNotIn(values["openai_key"], repr(settings))
        self.assertNotIn(values["search_key"], repr(settings))
        for endpoint in ("http://example.com", "https://user:pass@example.com", "https://example.com?key=secret"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                AzureSettings(**{**values, "openai_endpoint": endpoint})

    def test_question_ids_are_normalized_before_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.csv"
            path.write_text("question_id,question\n1,one\n 1 ,two\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_questions(path)
            path.write_text("question_id,question\n1,\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing"):
                read_questions(path)

    def test_malformed_manifests_fail_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            index = build(DOCUMENTS, path, RagConfig(), DemoBackend())
            duplicate = copy.deepcopy(index)
            duplicate["chunks"].append(copy.deepcopy(duplicate["chunks"][0]))
            invalid_vector = copy.deepcopy(index)
            invalid_vector["chunks"][0]["dense"]["0"] = float("nan")
            wrong_dimensions = copy.deepcopy(index)
            wrong_dimensions["chunks"][0]["dense"].pop("0")
            for broken in ({}, duplicate, invalid_vector, wrong_dimensions):
                with self.subTest(broken=broken.get("schema_version")):
                    path.write_text(json.dumps(broken), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_index(path)

    def test_configuration_mismatch_does_not_call_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            config = RagConfig()
            index = build(DOCUMENTS, Path(directory) / "i.json", config, DemoBackend(config))
            backend = DemoBackend(replace(config, context_top_k=1))
            with patch.object(backend, "dense") as encoder:
                with self.assertRaisesRegex(ValueError, "configuration differs"):
                    retrieve("question", index, backend)
                encoder.assert_not_called()

    def test_nonfinite_reranker_scores_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            backend = DemoBackend()
            index = build(DOCUMENTS, Path(directory) / "i.json", backend.config, backend)
            with patch.object(backend, "rerank", return_value=[float("nan")] * 3):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    retrieve("question", index, backend)

    def test_run_metadata_distinguishes_partial_from_completed_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = DemoBackend()
            index_path = root / "i.json"
            build(DOCUMENTS, index_path, backend.config, backend)
            completed = run(QUESTIONS, index_path, root / "complete", backend)
            self.assertEqual(completed["status"], "completed")
            self.assertEqual(completed["answers_written"], completed["expected_answers"])
            with patch.object(backend, "generate", side_effect=["first answer", RuntimeError("failure")]):
                with self.assertRaises(RuntimeError):
                    run(QUESTIONS, index_path, root / "partial", backend)
            metadata = json.loads((root / "partial/run_metadata.json").read_text())
            self.assertEqual(metadata["status"], "failed")
            self.assertEqual(metadata["answers_written"], 1)
            self.assertEqual(metadata["error_type"], "RuntimeError")
            with (root / "partial/answers.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_retrieval_failure_is_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            backend = DemoBackend()
            index_path = root / "i.json"
            build(DOCUMENTS, index_path, backend.config, backend)
            with patch.object(backend, "dense_hits", side_effect=RuntimeError("failure")):
                with self.assertRaises(RuntimeError):
                    run(QUESTIONS, index_path, root / "failed", backend)
            event = json.loads((root / "failed/retrieval.jsonl").read_text())
            metadata = json.loads((root / "failed/run_metadata.json").read_text())
            self.assertEqual(event["status"], "error")
            self.assertEqual(metadata["status"], "failed")
            self.assertEqual(metadata["answers_written"], 0)


if __name__ == "__main__":
    unittest.main()
