from __future__ import annotations

import json
import logging

import httpx
import pytest

from llama_index.core.base.llms.types import ChatMessage
from llama_index.llms.gmicloud import GMICloud

REASONING = [{"reasoning_content": "17 "}, {"reasoning_content": "* 19"}]
TOOL_CALL = {
    "tool_calls": [
        {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "add", "arguments": "{}"},
        }
    ]
}
METHODS = [
    "stream_chat",
    "stream_complete",
    "astream_chat",
    "astream_complete",
]


def _llm(deltas: list[dict], finish_reason: str, usage_chunk: bool) -> GMICloud:
    def chunk(choices: list[dict], **extra: object) -> str:
        body = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": choices,
            **extra,
        }
        return f"data: {json.dumps(body)}\n\n"

    events = [
        chunk([{"index": 0, "delta": delta, "finish_reason": None}])
        for delta in [{"role": "assistant", "content": ""}, *deltas]
    ]
    events.append(chunk([{"index": 0, "delta": {}, "finish_reason": finish_reason}]))
    if usage_chunk:
        usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
        events.append(chunk([], usage=usage))
    body = "".join(events) + "data: [DONE]\n\n"

    def handle(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, text=body, headers={"content-type": "text/event-stream"}
        )

    return GMICloud(
        api_key="test-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


async def _consume(llm: GMICloud, method: str) -> None:
    arg = [ChatMessage(role="user", content="hi")] if "chat" in method else "hi"
    if method.startswith("a"):
        async for _ in await getattr(llm, method)(arg):
            pass
    else:
        for _ in getattr(llm, method)(arg):
            pass


@pytest.mark.parametrize("usage_chunk", [False, True])
@pytest.mark.parametrize("method", METHODS)
async def test_stream_warns_once_on_reasoning_only(
    method: str, usage_chunk: bool, caplog: pytest.LogCaptureFixture
) -> None:
    llm = _llm(REASONING, "length", usage_chunk)
    with caplog.at_level(logging.WARNING, logger="llama_index.llms.gmicloud.base"):
        await _consume(llm, method)
    records = [r for r in caplog.records if "empty content" in r.getMessage()]
    assert len(records) == 1
    assert "finish_reason=length, reasoning_chars=7" in records[0].getMessage()


@pytest.mark.parametrize(
    ("deltas", "finish_reason"),
    [
        ([*REASONING, {"content": "323"}], "stop"),
        ([{"content": "323"}], "stop"),
        ([], "stop"),
        ([*REASONING, TOOL_CALL], "tool_calls"),
    ],
    ids=["visible-answer", "no-reasoning", "empty-stream", "tool-call"],
)
@pytest.mark.parametrize("method", METHODS)
async def test_stream_does_not_warn(
    method: str,
    deltas: list[dict],
    finish_reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    llm = _llm(deltas, finish_reason, usage_chunk=False)
    with caplog.at_level(logging.WARNING, logger="llama_index.llms.gmicloud.base"):
        await _consume(llm, method)
    assert "empty content" not in caplog.text
