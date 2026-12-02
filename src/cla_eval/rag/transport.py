"""Small JSON transport with bounded retries and credential-free errors."""
from __future__ import annotations

import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ServiceError(RuntimeError):
    """A remote service failed; response bodies and credentials are not included."""


class JsonClient:
    """Retry transient HTTP failures, without retrying ambiguous network failures.

    Index creation disables retries to avoid repeating a mutation. Request payloads,
    keys, URLs, and server error bodies are deliberately absent from exception text.
    """

    TRANSIENT_STATUSES = {429, 502, 503, 504}

    def __init__(self, timeout: float = 60, retries: int = 3, opener=urlopen, sleep=time.sleep) -> None:
        if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
                or type(retries) is not int or retries < 0):
            raise ValueError("timeout must be positive and retries nonnegative")
        self.timeout = timeout
        self.retries = retries
        self.opener = opener
        self.sleep = sleep

    def request(self, method: str, url: str, key: str, payload: dict, *, retry: bool = True) -> dict:
        request = Request(
            url,
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            method=method,
            headers={"api-key": key, "Content-Type": "application/json"},
        )
        attempts = self.retries + 1 if retry else 1
        for attempt in range(attempts):
            try:
                with self.opener(request, timeout=self.timeout) as response:
                    result = json.load(response)
                if not isinstance(result, dict):
                    raise ServiceError("Expected a JSON object from the remote service")
                return result
            except HTTPError as error:
                status = error.code
                header = error.headers.get("Retry-After") if error.headers else None
                error.close()
                if status not in self.TRANSIENT_STATUSES or attempt + 1 == attempts:
                    raise ServiceError(f"Remote service returned HTTP {status}") from None
                try:
                    delay = float(header) if header else 2 ** attempt
                except ValueError:
                    delay = 2 ** attempt
                self.sleep(max(0, min(delay, 30)))
            except (URLError, TimeoutError):
                raise ServiceError(
                    "Remote service could not be reached; request was not automatically repeated"
                ) from None
            except (ValueError, UnicodeError):
                raise ServiceError("Remote service returned invalid JSON") from None
        raise AssertionError("Unreachable retry state")
