"""Record Groq baseline availability without making paid or unsupported calls."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import time
from typing import Any

import requests

from src.evaluate import ROOT


MODEL_ID = "llama-3.3-70b-versatile"
API_BASE = "https://api.groq.com/openai/v1"


def _cache_key(model_id: str, messages: list[dict[str, str]]) -> str:
    serialized = json.dumps(
        {"model": model_id, "messages": messages},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def cached_chat_completion(
    model_id: str,
    messages: list[dict[str, str]],
    api_key: str,
    cache_path: Path,
    max_retries: int = 5,
) -> tuple[str, float, bool]:
    """Fetch once per prompt; retry transient responses with exponential backoff."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    key = _cache_key(model_id, messages)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            cached[record["key"]] = record
    if key in cached:
        record = cached[key]
        return record["output"], float(record["latency_seconds"]), True

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 64,
    }
    for attempt in range(max_retries + 1):
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{API_BASE}/chat/completions",
                headers=headers,
                json=payload,
                timeout=45,
            )
        except requests.RequestException:
            if attempt == max_retries:
                raise
            time.sleep(min(2**attempt, 30))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == max_retries:
                response.raise_for_status()
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after else 2**attempt
            time.sleep(min(delay, 30))
            continue
        response.raise_for_status()
        result = response.json()["choices"][0]["message"]["content"]
        latency = time.perf_counter() - started
        record = {
            "key": key,
            "model": model_id,
            "output": result,
            "latency_seconds": latency,
        }
        with cache_path.open("a", encoding="utf-8") as cache_file:
            cache_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return result, latency, False
    raise RuntimeError("Groq retry loop ended without a response.")


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    has_key = bool(os.environ.get("GROQ_API_KEY"))
    status = {
        "run_name": "groq_llama_3_3_70b",
        "model": MODEL_ID,
        "status": "blocked",
        "metrics": None,
        "groq_api_key_present": has_key,
        "reason": (
            "Not run: Groq currently classifies this model as Enterprise, lists "
            "pricing as Contact Sales, and documents that Free/Developer access "
            "ended on 2026-08-16. The project forbids paid API usage."
        ),
        "source_urls": [
            "https://console.groq.com/docs/model/llama-3.3-70b-versatile",
            "https://console.groq.com/docs/deprecations",
            "https://console.groq.com/docs/rate-limits",
        ],
    }
    output = results_dir / f"{status['run_name']}_status.json"
    output.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()

