"""FastAPI wrapper for a local llama.cpp OpenAI-compatible server."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from src.prompts import build_messages, parse_prediction


ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("ticket_triage.api")
SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
TIMEOUT_SECONDS = float(os.environ.get("MODEL_TIMEOUT_SECONDS", "30"))
MAX_TICKET_CHARS = int(os.environ.get("MAX_TICKET_CHARS", "5000"))
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "32"))
TRAIN_CONFIG = yaml.safe_load((ROOT / "configs/train.yaml").read_text(encoding="utf-8"))
CATEGORIES = TRAIN_CONFIG["dataset"]["active_categories"]


class TicketRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TICKET_CHARS)


class BatchTicketRequest(BaseModel):
    tickets: list[TicketRequest] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class TicketResponse(BaseModel):
    category: str | None
    priority: str | None = None
    invalid_output: bool
    error: str | None = None
    latency_ms: float


class BatchTicketResponse(BaseModel):
    results: list[TicketResponse]
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as client:
        app.state.client = client
        yield


app = FastAPI(title="IT Ticket Triage API", version="1.0.0", lifespan=lifespan)


async def request_prediction(client: httpx.AsyncClient, text: str) -> TicketResponse:
    start = time.perf_counter()
    try:
        response = await client.post(
            f"{SERVER_URL}/v1/chat/completions",
            json={
                "model": "local-gguf",
                "messages": build_messages(text, CATEGORIES),
                "temperature": 0,
                "max_tokens": 64,
            },
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Model server timed out.") from exc
    except httpx.HTTPStatusError as exc:
        logger.error(
            json.dumps(
                {
                    "event": "model_server_error",
                    "status_code": exc.response.status_code,
                }
            )
        )
        raise HTTPException(status_code=502, detail="Model server returned an error.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Model server is unavailable.") from exc

    try:
        raw_output: Any = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        logger.error(json.dumps({"event": "malformed_model_response"}))
        raise HTTPException(
            status_code=502,
            detail="Model server returned a malformed completion response.",
        ) from exc
    parsed = parse_prediction(str(raw_output), CATEGORIES)
    elapsed_ms = (time.perf_counter() - start) * 1000
    result = TicketResponse(
        category=parsed.category,
        priority=parsed.priority,
        invalid_output=not parsed.valid,
        error=parsed.error,
        latency_ms=elapsed_ms,
    )
    logger.info(
        json.dumps(
            {
                "event": "classification",
                "invalid_output": result.invalid_output,
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    )
    return result


@app.get("/health")
async def health(request: Request) -> dict[str, str]:
    try:
        response = await request.app.state.client.get(f"{SERVER_URL}/health")
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Model health check timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=503, detail="Model server is not healthy.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail="Model server is unavailable.") from exc
    return {"status": "ok", "backend": "llama.cpp"}


@app.post("/classify", response_model=TicketResponse)
async def classify(ticket: TicketRequest, request: Request) -> TicketResponse:
    return await request_prediction(request.app.state.client, ticket.text)


@app.post("/classify/batch", response_model=BatchTicketResponse)
async def classify_batch(
    batch: BatchTicketRequest, request: Request
) -> BatchTicketResponse:
    started = time.perf_counter()
    semaphore = asyncio.Semaphore(4)

    async def limited_prediction(text: str) -> TicketResponse:
        async with semaphore:
            return await request_prediction(request.app.state.client, text)

    results = await asyncio.gather(
        *(limited_prediction(ticket.text) for ticket in batch.tickets)
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    logger.info(
        json.dumps(
            {
                "event": "batch_classification",
                "count": len(results),
                "latency_ms": round(elapsed_ms, 3),
            }
        )
    )
    return BatchTicketResponse(results=results, latency_ms=elapsed_ms)
