#!/usr/bin/env python3
"""Run a live smoke check against GMI Cloud and print short, redacted outputs.

Requires GMI_API_KEY. Does not print the key.
"""

from __future__ import annotations

import asyncio
import os
import sys


def _require_key() -> None:
    if not os.environ.get("GMI_API_KEY"):
        print("GMI_API_KEY is not set", file=sys.stderr)
        sys.exit(1)


def _preview(label: str, text: str, limit: int = 240) -> None:
    cleaned = (text or "").replace("\n", " ").strip()
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    print(f"{label}: {cleaned or '<empty>'}")


async def main() -> None:
    _require_key()
    from llama_index.core.agent.workflow import FunctionAgent
    from llama_index.core.llms import ChatMessage
    from llama_index.llms.gmicloud import GMICloud

    llm = GMICloud(temperature=0, max_tokens=256, request_timeout=60)
    print(f"model={llm.model} api_base={llm.api_base}")

    complete = llm.complete("Reply with exactly the word pong and nothing else.")
    _preview("complete", str(complete))

    pieces: list[str] = []
    for chunk in llm.stream_complete(
        "Reply with exactly the word pong and nothing else."
    ):
        if chunk.delta:
            pieces.append(chunk.delta)
    _preview("stream_complete", "".join(pieces))

    chat = llm.chat(
        [
            ChatMessage(role="system", content="Reply with one word only."),
            ChatMessage(role="user", content="Say pong."),
        ]
    )
    _preview("chat", chat.message.content or "")

    acomplete = await llm.acomplete(
        "Reply with exactly the word pong and nothing else."
    )
    _preview("acomplete", str(acomplete))

    def add(a: int, b: int) -> int:
        """Add two integers and return their sum."""
        return a + b

    agent = FunctionAgent(
        tools=[add],
        llm=llm,
        system_prompt="You are a helpful assistant. Use the add tool for arithmetic.",
    )
    agent_response = await agent.run("What is 17 plus 19? Use the add tool.")
    _preview("function_agent", str(agent_response))

    try:
        from llama_index.core.agent.workflow import ReActAgent

        react = ReActAgent(
            tools=[add],
            llm=llm,
        )
        react_response = await react.run("What is 17 plus 19? Use the add tool.")
        _preview("react_agent", str(react_response))
    except Exception as exc:
        print(f"react_agent: skipped ({type(exc).__name__}: {exc})")


if __name__ == "__main__":
    asyncio.run(main())
