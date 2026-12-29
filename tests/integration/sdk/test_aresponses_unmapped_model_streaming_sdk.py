import json
from collections.abc import AsyncIterable
from typing import Final

import pytest
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

import litellm

_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_UNMAPPED_MODEL: Final = "gemini-4-neon-rollout"
_EXPECTED_TEXT: Final = "Hello, world!"


def _completed_response_payload(model: str, text: str) -> dict[str, JsonValue]:
    return {
        "id": "resp_test_stream_1",
        "object": "response",
        "created_at": 1750000000,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": model,
        "output": [
            {
                "id": "msg_test_stream_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": 5,
            "output_tokens": 4,
            "total_tokens": 9,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
        "user": None,
        "metadata": {},
    }


def _sse_event(event_type: str, payload: dict[str, JsonValue]) -> bytes:
    return f"event: {event_type}\ndata: {json.dumps(payload)}\n\n".encode()


def _streaming_reply(model: str, text: str) -> Reply:
    completed: Final = _completed_response_payload(model=model, text=text)
    in_progress: Final[dict[str, JsonValue]] = {**completed, "status": "in_progress", "output": [], "usage": None}
    message_in_progress: Final[dict[str, JsonValue]] = {
        "id": "msg_test_stream_1",
        "type": "message",
        "status": "in_progress",
        "role": "assistant",
        "content": [],
    }
    chunks: Final = (
        b": keepalive\n\n",
        _sse_event("response.created", {"type": "response.created", "response": in_progress}),
        _sse_event(
            "response.output_item.added",
            {"type": "response.output_item.added", "output_index": 0, "item": message_in_progress},
        ),
        _sse_event(
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "item_id": "msg_test_stream_1",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
        _sse_event(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_test_stream_1",
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            },
        ),
        _sse_event(
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "item_id": "msg_test_stream_1",
                "output_index": 0,
                "content_index": 0,
                "text": text,
            },
        ),
        _sse_event("response.completed", {"type": "response.completed", "response": completed}),
    )
    return Reply(status=200, content_type="text/event-stream", chunks=chunks)


def _respond_by_stream_flag(request: Request) -> Reply:
    assert request.method == "POST" and request.target == "/v1/responses", (request.method, request.target)
    body: Final = _JSON_OBJECT.validate_json(request.body)
    model: Final = str(body["model"])
    if body.get("stream") is True:
        return _streaming_reply(model=model, text=_EXPECTED_TEXT)
    return Reply(
        status=200,
        content_type="application/json",
        body=json.dumps(_completed_response_payload(model=model, text=_EXPECTED_TEXT)).encode(),
    )


async def test_aresponses_unmapped_model_uses_native_streaming_and_handles_keepalive() -> None:
    with wire_server(_respond_by_stream_flag) as wire:
        response: Final = await litellm.aresponses(
            model=_UNMAPPED_MODEL,
            custom_llm_provider="openai",
            api_base=f"{wire.url}/v1",
            api_key="test-key",
            input=[{"role": "user", "content": "hi"}],
            stream=True,
            max_retries=0,
        )
        assert isinstance(response, AsyncIterable), response
        events: Final = [event async for event in response]
        requests: Final = wire.drain()

    assert len(requests) == 1
    upstream_body: Final = _JSON_OBJECT.validate_json(requests[0].body)
    deltas: Final = [
        getattr(event, "delta", None)
        for event in events
        if getattr(event, "type", None) == "response.output_text.delta"
    ]
    assert upstream_body.get("stream") is True, (
        f"expected upstream stream=True, got body={upstream_body!r}; observed deltas={deltas!r}"
    )
    assert deltas == [_EXPECTED_TEXT], deltas
    assert any(getattr(event, "type", None) == "response.completed" for event in events), events


@pytest.mark.parametrize("model", ("o1-pro", "gpt-5-pro"))
async def test_aresponses_explicit_non_streaming_model_still_uses_fake_stream(model: str) -> None:
    with wire_server(_respond_by_stream_flag) as wire:
        response: Final = await litellm.aresponses(
            model=model,
            custom_llm_provider="openai",
            api_base=f"{wire.url}/v1",
            api_key="test-key",
            input=[{"role": "user", "content": "hi"}],
            stream=True,
            max_retries=0,
        )
        assert isinstance(response, AsyncIterable), response
        events: Final = [event async for event in response]
        requests: Final = wire.drain()

    assert len(requests) == 1
    upstream_body: Final = _JSON_OBJECT.validate_json(requests[0].body)
    assert upstream_body.get("stream") is not True, upstream_body
    deltas: Final = [
        getattr(event, "delta", "") for event in events if getattr(event, "type", None) == "response.output_text.delta"
    ]
    assert "".join(deltas) == _EXPECTED_TEXT, deltas
    assert len(deltas) > 1, deltas
    assert any(getattr(event, "type", None) == "response.completed" for event in events), events
