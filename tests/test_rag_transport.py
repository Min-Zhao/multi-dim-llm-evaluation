"""Exercise HTTP retries with fake responses; these tests never access the network."""
import io
import json
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

from cla_eval.rag.transport import JsonClient, ServiceError


def response(payload):
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


def http_error(code, headers=None):
    return HTTPError("https://example.com/?private=secret", code, "private error body", headers, io.BytesIO(b"private error body"))


class TransportTests(unittest.TestCase):
    def test_throttled_request_retries_then_succeeds(self):
        opener = Mock(side_effect=[http_error(429, {"Retry-After": "1"}), response({"ok": True})])
        sleep = Mock()
        client = JsonClient(opener=opener, sleep=sleep)
        self.assertEqual(client.request("POST", "https://example.com", "key", {}), {"ok": True})
        self.assertEqual(opener.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_exhausted_retries_do_not_expose_credentials_or_response_body(self):
        opener = Mock(side_effect=[http_error(503) for _ in range(3)])
        sleep = Mock()
        client = JsonClient(retries=2, opener=opener, sleep=sleep)
        with self.assertRaises(ServiceError) as caught:
            client.request("POST", "https://example.com/?key=secret", "secret-key", {})
        self.assertEqual(opener.call_count, 3)
        self.assertEqual(str(caught.exception), "Remote service returned HTTP 503")
        self.assertEqual(sleep.call_count, 2)

    def test_nonretryable_and_mutating_requests_are_not_repeated(self):
        for status, retry in ((401, True), (429, False)):
            with self.subTest(status=status, retry=retry):
                opener = Mock(side_effect=http_error(status))
                sleep = Mock()
                client = JsonClient(opener=opener, sleep=sleep)
                with self.assertRaises(ServiceError):
                    client.request("POST", "https://example.com", "key", {}, retry=retry)
                opener.assert_called_once()
                sleep.assert_not_called()

    def test_ambiguous_network_failure_is_not_repeated(self):
        opener = Mock(side_effect=URLError("private connection info"))
        client = JsonClient(opener=opener)
        with self.assertRaises(ServiceError):
            client.request("POST", "https://example.com", "key", {})
        opener.assert_called_once()

    def test_invalid_json_is_not_a_success(self):
        for data in (b"not json", b"[]"):
            with self.subTest(data=data):
                client = JsonClient(opener=Mock(return_value=io.BytesIO(data)))
                with self.assertRaises(ServiceError):
                    client.request("POST", "https://example.com", "key", {})


if __name__ == "__main__":
    unittest.main()
