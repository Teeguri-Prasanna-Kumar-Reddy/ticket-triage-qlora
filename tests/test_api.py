import asyncio

import httpx
import pytest
from pydantic import ValidationError

from src.serve import (
    BatchTicketRequest,
    TicketRequest,
    TicketResponse,
    request_prediction,
)


def test_request_and_response_schema():
    request = TicketRequest(text="VPN is unavailable")
    response = TicketResponse(
        category="Software",
        priority=None,
        invalid_output=False,
        latency_ms=12.5,
    )
    assert request.text == "VPN is unavailable"
    assert response.model_dump()["priority"] is None


def test_api_rejects_empty_or_oversized_input_and_batches():
    with pytest.raises(ValidationError):
        TicketRequest(text="")
    with pytest.raises(ValidationError):
        TicketRequest(text="x" * 5001)
    with pytest.raises(ValidationError):
        BatchTicketRequest(tickets=[])
    with pytest.raises(ValidationError):
        BatchTicketRequest(tickets=[TicketRequest(text="ticket")] * 33)


def test_invalid_backend_json_is_returned_as_an_explicit_error():
    async def run():
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "not valid json"}}
                    ]
                },
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            return await request_prediction(client, "VPN is down")

    response = asyncio.run(run())
    assert response.category is None
    assert response.invalid_output is True
    assert response.error == "invalid_json"

