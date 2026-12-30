"""GMI Cloud LLM integration for LlamaIndex."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
)
from llama_index.llms.gmicloud.utils import (
    DEFAULT_API_BASE,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    get_context_window,
)
from llama_index.llms.openai_like import OpenAILike

logger = logging.getLogger(__name__)

MISSING_API_KEY_ERROR_MESSAGE = (
    "No API key found for GMI Cloud. Set the GMI_API_KEY environment "
    "variable or pass api_key=... when constructing GMICloud. "
    "Create a key at https://console.gmicloud.ai"
)


def _response_text(response: Any) -> str:
    if hasattr(response, "text") and response.text:
        return str(response.text)
    message = getattr(response, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content:
            return str(content)
    return ""


def _raw_message_fields(response: Any) -> tuple[str | None, str | None, str | None]:
    """Return (content, reasoning_content, finish_reason) from a raw OpenAI response."""
    raw = getattr(response, "raw", None)
    if raw is None:
        return None, None, None
    try:
        choices = getattr(raw, "choices", None) or raw.get("choices")  # type: ignore[union-attr]
        choice = choices[0]
    except Exception:
        return None, None, None
    if isinstance(choice, dict):
        message = choice.get("message") or {}
        return (
            message.get("content"),
            message.get("reasoning_content") or message.get("reasoning"),
            choice.get("finish_reason"),
        )
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    reasoning = None
    if message is not None:
        reasoning = getattr(message, "reasoning_content", None) or getattr(
            message, "reasoning", None
        )
    return content, reasoning, getattr(choice, "finish_reason", None)


def warn_if_reasoning_only(response: Any) -> None:
    """
    Log a warning when GMI returned empty visible content but filled reasoning_content.

    Some GMI Cloud models spend max_tokens on hidden thinking and only then write
    the user-visible reply. A low max_tokens value can therefore yield an empty
    completion even though the request succeeded.
    """
    text = _response_text(response)
    _, reasoning, finish_reason = _raw_message_fields(response)
    if text or not reasoning:
        return
    reasoning_len = len(reasoning) if isinstance(reasoning, str) else 0
    logger.warning(
        "GMI Cloud returned empty content with reasoning_content present "
        "(finish_reason=%s, reasoning_chars=%s). Some models spend max_tokens "
        "on hidden thinking and only then write the visible reply. "
        "Raise max_tokens (the GMICloud default is %s) and retry.",
        finish_reason,
        reasoning_len,
        DEFAULT_MAX_TOKENS,
    )


class GMICloud(OpenAILike):
    """
    GMI Cloud LLM.

    A LlamaIndex wrapper around GMI Cloud's OpenAI-compatible inference API
    (https://api.gmi-serving.com/v1). Any model id from GET /v1/models works.

    Examples:
        `pip install llama-index-llms-gmicloud`

        ```python
        from llama_index.llms.gmicloud import GMICloud

        llm = GMICloud()  # reads GMI_API_KEY
        response = llm.complete("Explain the importance of low latency LLMs")
        print(response)
        ```

    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        api_base: str = DEFAULT_API_BASE,
        is_chat_model: bool = True,
        is_function_calling_model: bool = True,
        context_window: int | None = None,
        max_tokens: int | None = DEFAULT_MAX_TOKENS,
        **kwargs: Any,
    ) -> None:
        api_key = api_key or os.environ.get("GMI_API_KEY")
        if not api_key:
            raise ValueError(MISSING_API_KEY_ERROR_MESSAGE)
        if context_window is None:
            context_window = get_context_window(model)
        super().__init__(
            model=model,
            api_key=api_key,
            api_base=api_base,
            is_chat_model=is_chat_model,
            is_function_calling_model=is_function_calling_model,
            context_window=context_window,
            max_tokens=max_tokens,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "GMICloud"

    def _get_model_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        model_kwargs = super()._get_model_kwargs(**kwargs)
        # OpenAI overwrites per-call limits with the instance default. Preserve
        # its model-specific token field conversions and additional_kwargs priority.
        if (
            kwargs.get("max_tokens") is not None
            and "max_tokens" in model_kwargs
            and "max_tokens" not in self.additional_kwargs
        ):
            model_kwargs["max_tokens"] = kwargs["max_tokens"]
        return model_kwargs

    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        response = super().complete(prompt, formatted=formatted, **kwargs)
        warn_if_reasoning_only(response)
        return response

    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        response = super().chat(messages, **kwargs)
        warn_if_reasoning_only(response)
        return response

    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        def gen() -> CompletionResponseGen:
            last: CompletionResponse | None = None
            for chunk in super(GMICloud, self).stream_complete(
                prompt, formatted=formatted, **kwargs
            ):
                last = chunk
                yield chunk
            if last is not None:
                warn_if_reasoning_only(last)

        return gen()

    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        def gen() -> ChatResponseGen:
            last: ChatResponse | None = None
            for chunk in super(GMICloud, self).stream_chat(messages, **kwargs):
                last = chunk
                yield chunk
            if last is not None:
                warn_if_reasoning_only(last)

        return gen()

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        response = await super().acomplete(prompt, formatted=formatted, **kwargs)
        warn_if_reasoning_only(response)
        return response

    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        response = await super().achat(messages, **kwargs)
        warn_if_reasoning_only(response)
        return response

    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        async def gen() -> CompletionResponseAsyncGen:
            last: CompletionResponse | None = None
            stream = await super(GMICloud, self).astream_complete(
                prompt, formatted=formatted, **kwargs
            )
            async for chunk in stream:
                last = chunk
                yield chunk
            if last is not None:
                warn_if_reasoning_only(last)

        return gen()

    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        async def gen() -> ChatResponseAsyncGen:
            last: ChatResponse | None = None
            stream = await super(GMICloud, self).astream_chat(messages, **kwargs)
            async for chunk in stream:
                last = chunk
                yield chunk
            if last is not None:
                warn_if_reasoning_only(last)

        return gen()
