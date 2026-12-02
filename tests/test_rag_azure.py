"""Cloud adapter contracts using mocked services, with no credentials or models."""
import unittest
from dataclasses import replace
from unittest.mock import patch

from cla_eval.rag.azure import AzureBackend
from cla_eval.rag.config import AzureSettings, RagConfig
from cla_eval.rag.transport import ServiceError


def backend():
    config = replace(RagConfig(), splade_model="fixture", splade_revision="fixture", temperature=0)
    settings = AzureSettings(
        openai_endpoint="https://fixture.openai.azure.com",
        openai_key="test-key",
        embedding_deployment="embedding",
        chat_deployment="chat",
        search_endpoint="https://fixture.search.windows.net",
        search_key="test-key",
        index_name="test-index",
    )
    return AzureBackend(config, settings)


class AzureAdapterTests(unittest.TestCase):
    def test_partial_or_empty_upload_results_are_rejected(self):
        service = backend()
        chunks = [{"id": "chunk", "source": "source", "text": "text", "dense": {"0": 0.2}}]
        for value in ([], [{"key": "wrong-id", "status": True}], [{"key": "chunk", "status": False}]):
            with self.subTest(value=value):
                with patch.object(service, "search", side_effect=[{}, {"value": value}]) as request:
                    with self.assertRaises(ServiceError):
                        service.upload(chunks)
                    self.assertFalse(request.call_args_list[0].kwargs["retry"])
        with patch.object(service, "search", side_effect=[{}, {"value": [{"key": "chunk", "status": True}]}]):
            service.upload(chunks)

    def test_truncated_or_missing_completions_are_rejected(self):
        service = backend()
        for result in (
            {}, {"choices": []},
            {"choices": [{"finish_reason": "length", "message": {"content": "partial"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": None}}]},
        ):
            with self.subTest(result=result), patch.object(service, "openai", return_value=result):
                with self.assertRaises(ServiceError):
                    service.generate([{"role": "user", "content": "question"}], [])
        result = {"choices": [{"finish_reason": "stop", "message": {"content": "complete"}}]}
        with patch.object(service, "openai", return_value=result):
            self.assertEqual(service.generate([], []), "complete")

    def test_embedding_and_resource_identity_are_validated(self):
        service = backend()
        for result in ({}, {"data": [{"embedding": []}]}, {"data": [{"embedding": [float("nan")]}]}):
            with self.subTest(result=result), patch.object(service, "openai", return_value=result):
                with self.assertRaises((ServiceError, ValueError)):
                    service.dense("question")
        identity = service.resource_identity()
        self.assertEqual(identity["openai_endpoint"], service.settings.openai_endpoint)
        self.assertNotIn("chat_deployment", identity)
        self.assertEqual(service.generation_identity()["chat_deployment"], "chat")
        self.assertNotIn("test-key", str(identity))


if __name__ == "__main__":
    unittest.main()
