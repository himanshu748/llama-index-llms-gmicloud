from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.base.llms.types import ChatMessage
from llama_index.llms.gmicloud import GMICloud
from llama_index.llms.gmicloud.base import (
    MISSING_API_KEY_ERROR_MESSAGE,
    warn_if_reasoning_only,
)
from llama_index.llms.gmicloud.utils import (
    CONTEXT_WINDOWS,
    DEFAULT_API_BASE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    get_context_window,
)


def test_llm_class() -> None:
    names_of_base_classes = [b.__name__ for b in GMICloud.__mro__]
    assert BaseLLM.__name__ in names_of_base_classes
    assert "OpenAILike" in names_of_base_classes
    assert GMICloud.class_name() == "GMICloud"


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GMI_API_KEY", raising=False)
    llm = GMICloud(api_key="test-key")
    assert llm.model == DEFAULT_MODEL
    assert str(llm.api_base).rstrip("/") == DEFAULT_API_BASE
    assert llm.api_key == "test-key"
    assert llm.metadata.is_chat_model is True
    assert llm.metadata.is_function_calling_model is True
    assert llm.metadata.context_window == get_context_window(DEFAULT_MODEL)
    assert llm.max_tokens == DEFAULT_MAX_TOKENS


def test_reads_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GMI_API_KEY", "from-env")
    llm = GMICloud()
    assert llm.api_key == "from-env"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GMI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GMI_API_KEY"):
        GMICloud()
    with pytest.raises(ValueError) as exc:
        GMICloud(api_key=None)
    assert str(exc.value) == MISSING_API_KEY_ERROR_MESSAGE


def test_context_window_lookup_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GMI_API_KEY", "test-key")
    assert get_context_window("zai-org/GLM-5.3-Flash") == 1_048_576
    assert get_context_window("Qwen/Qwen3.8-27B") == 1_000_000
    assert get_context_window("gmicloud/Ripple-65B-Preview") == 1_048_576
    assert get_context_window("unknown-model-xyz") == 1_048_576
    assert len(CONTEXT_WINDOWS) == 71
    llm = GMICloud(model="unknown-model-xyz")
    assert llm.metadata.context_window == 1_048_576
    llm = GMICloud(context_window=32_000)
    assert llm.metadata.context_window == 32_000


def test_function_calling_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GMI_API_KEY", "test-key")
    llm = GMICloud(is_function_calling_model=False)
    assert llm.metadata.is_function_calling_model is False


@pytest.mark.parametrize(
    ("config", "expected_limits"),
    [
        ({}, [32, 4096, DEFAULT_MAX_TOKENS]),
        ({"max_tokens": 512}, [32, 4096, 512]),
        ({"additional_kwargs": {"max_tokens": 128}}, [128, 128, 128]),
    ],
)
async def test_per_call_max_tokens(config: dict, expected_limits: list[int]) -> None:
    limits = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        limits.append(body["max_tokens"])
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "pong"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        llm = GMICloud(
            api_key="test-key",
            api_base="https://example.invalid/v1",
            async_http_client=client,
            **config,
        )
        await llm.achat([ChatMessage(role="user", content="ping")], max_tokens=32)
        await llm.acomplete("ping", max_tokens=4096)
        await llm.acomplete("ping")

    assert limits == expected_limits


def _completion_response(
    content: str, reasoning: str | None, finish: str
) -> SimpleNamespace:
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish)
    raw = SimpleNamespace(choices=[choice])
    return SimpleNamespace(text=content, raw=raw)


def test_warns_when_content_empty_and_reasoning_present(
    caplog: pytest.LogCaptureFixture,
) -> None:
    response = _completion_response("", "17 * 19 = 323", "length")
    with caplog.at_level(logging.WARNING, logger="llama_index.llms.gmicloud.base"):
        warn_if_reasoning_only(response)
    assert "empty content" in caplog.text
    assert "Raise max_tokens" in caplog.text


def test_no_warning_when_content_present(caplog: pytest.LogCaptureFixture) -> None:
    response = _completion_response("pong", "thinking...", "stop")
    with caplog.at_level(logging.WARNING, logger="llama_index.llms.gmicloud.base"):
        warn_if_reasoning_only(response)
    assert caplog.text == ""


def test_complete_warns_on_reasoning_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GMI_API_KEY", "test-key")
    llm = GMICloud()
    empty = _completion_response("", "hidden thinking", "length")
    with patch(
        "llama_index.llms.gmicloud.base.OpenAILike.complete", return_value=empty
    ):
        with caplog.at_level(logging.WARNING, logger="llama_index.llms.gmicloud.base"):
            out = llm.complete("What is 17 * 19?")
    assert out.text == ""
    assert "empty content" in caplog.text


def test_chat_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GMI_API_KEY", "test-key")
    llm = GMICloud()
    messages = [ChatMessage(role="user", content="hi")]
    ok = _completion_response("hello", None, "stop")
    # ChatResponse-like: warn_if_reasoning_only uses .text or .message.content
    ok.message = SimpleNamespace(content="hello")
    with patch(
        "llama_index.llms.gmicloud.base.OpenAILike.chat", return_value=ok
    ) as mocked:
        out = llm.chat(messages)
    mocked.assert_called_once()
    assert out.message.content == "hello"
