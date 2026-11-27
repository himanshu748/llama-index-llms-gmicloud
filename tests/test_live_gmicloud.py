"""Live GMI Cloud checks. Skipped unless GMI_LIVE_TEST=1 and GMI_API_KEY are set."""

from __future__ import annotations

import os

import pytest

from llama_index.core.llms import ChatMessage
from llama_index.llms.gmicloud import GMICloud

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("GMI_LIVE_TEST") != "1" or not os.environ.get("GMI_API_KEY"),
        reason="Set GMI_LIVE_TEST=1 and GMI_API_KEY to run live API checks",
    ),
]


@pytest.fixture
def llm() -> GMICloud:
    return GMICloud(
        temperature=0, max_tokens=256, request_timeout=60, reuse_client=False
    )


def test_live_complete(llm: GMICloud) -> None:
    response = llm.complete("Reply with exactly the word pong and nothing else.")
    text = str(response).strip()
    assert text, "complete() returned empty text"
    assert "pong" in text.lower()


def test_live_stream_complete(llm: GMICloud) -> None:
    pieces: list[str] = []
    last = None
    for chunk in llm.stream_complete(
        "Reply with exactly the word pong and nothing else."
    ):
        if chunk.delta:
            pieces.append(chunk.delta)
        last = chunk
    text = "".join(pieces).strip() or (str(last) if last is not None else "")
    assert text, "stream_complete() returned empty text"
    assert "pong" in text.lower()


def test_live_chat(llm: GMICloud) -> None:
    response = llm.chat(
        [
            ChatMessage(role="system", content="Reply with one word only."),
            ChatMessage(role="user", content="Say pong."),
        ]
    )
    text = (response.message.content or "").strip()
    assert text, "chat() returned empty content"
    assert "pong" in text.lower()


@pytest.mark.asyncio
async def test_live_acomplete(llm: GMICloud) -> None:
    response = await llm.acomplete("Reply with exactly the word pong and nothing else.")
    text = str(response).strip()
    assert text, "acomplete() returned empty text"
    assert "pong" in text.lower()


@pytest.mark.asyncio
async def test_live_function_agent(llm: GMICloud) -> None:
    from llama_index.core.agent.workflow import FunctionAgent

    def add(a: int, b: int) -> int:
        """Add two integers and return their sum."""
        return a + b

    agent = FunctionAgent(
        tools=[add],
        llm=llm,
        system_prompt="You are a helpful assistant. Use the add tool for arithmetic.",
        streaming=False,
        timeout=60,
    )
    response = await agent.run("What is 17 plus 19? Use the add tool.")
    text = str(response)
    assert "36" in text, f"unexpected agent output: {text!r}"


@pytest.mark.asyncio
async def test_live_react_agent(llm: GMICloud) -> None:
    from llama_index.core.agent.workflow import ReActAgent

    def add(a: int, b: int) -> int:
        """Add two integers and return their sum."""
        return a + b

    agent = ReActAgent(
        tools=[add],
        llm=llm,
        streaming=False,
        timeout=60,
    )
    response = await agent.run("What is 17 plus 19? Use the add tool.")
    text = str(response)
    assert "36" in text, f"unexpected agent output: {text!r}"
