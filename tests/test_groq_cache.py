import json

import requests

from src.baselines_groq import _cache_key, cached_chat_completion


class FakeResponse:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self._body = body or {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._body


def test_groq_retries_rate_limit_then_caches_response(tmp_path, monkeypatch):
    messages = [{"role": "user", "content": "classify"}]
    cache_path = tmp_path / "cache.jsonl"
    responses = [
        FakeResponse(429, headers={"retry-after": "0"}),
        FakeResponse(
            200,
            {"choices": [{"message": {"content": '{"category":"Software","priority":null}'}}]},
        ),
    ]
    calls = []

    def fake_post(*args, **kwargs):
        calls.append((args, kwargs))
        return responses.pop(0)

    monkeypatch.setattr("src.baselines_groq.requests.post", fake_post)
    monkeypatch.setattr("src.baselines_groq.time.sleep", lambda _: None)
    first = cached_chat_completion("test-model", messages, "key", cache_path)
    second = cached_chat_completion("test-model", messages, "key", cache_path)

    assert first[0] == second[0]
    assert first[2] is False
    assert second[2] is True
    assert len(calls) == 2
    cached_row = json.loads(cache_path.read_text(encoding="utf-8").strip())
    assert cached_row["key"] == _cache_key("test-model", messages)
