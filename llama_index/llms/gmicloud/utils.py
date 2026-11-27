"""Known GMI Cloud model context windows.

Snapshot taken from GET https://api.gmi-serving.com/v1/models on 2026-11-27
(71 models). Unknown model ids fall back to DEFAULT_CONTEXT_WINDOW.
Pass context_window=... to GMICloud to override.
"""

from __future__ import annotations

DEFAULT_CONTEXT_WINDOW = 1_048_576
DEFAULT_MODEL = "zai-org/GLM-5.3-Flash"
DEFAULT_API_BASE = "https://api.gmi-serving.com/v1"
DEFAULT_MAX_TOKENS = 2048

CONTEXT_WINDOWS: dict[str, int] = {
    "MiniMaxAI/MiniMax-M2.5": 196608,
    "MiniMaxAI/MiniMax-M2.7": 196608,
    "MiniMaxAI/MiniMax-M3": 1048576,
    "MiniMaxAI/MiniMax-M3.1-Flash": 1048576,
    "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8": 262144,
    "Qwen/Qwen3.5-122B-A10B": 262144,
    "Qwen/Qwen3.5-27B": 262144,
    "Qwen/Qwen3.5-35B-A3B": 262144,
    "Qwen/Qwen3.5-397B-A17B": 262144,
    "Qwen/Qwen3.6-35B-A3B": 262144,
    "Qwen/Qwen3.6-Plus": 262144,
    "Qwen/Qwen3.6-Plus-2026-04-02": 262144,
    "Qwen/Qwen3.7-Max": 262144,
    "Qwen/Qwen3.8-27B": 1000000,
    "Qwen/Qwen3.8-Flash": 1048575,
    "Qwen/Qwen3.8-Max": 262144,
    "Qwen/Qwen3.8-Max-0902": 262144,
    "XiaomiMiMo/MiMo-V2.6-Flash": 1050000,
    "XiaomiMiMo/MiMo-V2.6-Pro": 1050000,
    "deepseek-ai/DeepSeek-V3-0324": 128000,
    "deepseek-ai/DeepSeek-V3.2": 163840,
    "deepseek-ai/DeepSeek-V4-Flash": 1048575,
    "deepseek-ai/DeepSeek-V4-Flash-0731": 1048575,
    "deepseek-ai/DeepSeek-V4-Pro": 1048576,
    "deepseek-ai/DeepSeek-V4-Pro-0813": 1048575,
    "deepseek-ai/DeepSeek-V4.1-Flash": 1048575,
    "deepseek-ai/deepseek-v4-flash-vision-exp": 1048575,
    "deepseek-ai/deepseek-v4.1-flash-1017": 1048575,
    "gmicloud/Ripple-65B-Preview": 1048576,
    "google/gemini-3-flash-preview": 1048576,
    "google/gemini-3.1-flash-lite-preview": 1048576,
    "google/gemini-3.1-pro-preview": 1048576,
    "google/gemini-3.5-flash": 1048576,
    "google/gemini-3.5-flash-lite": 1048576,
    "google/gemini-3.6-flash": 1048576,
    "google/gemini-3.7-flash": 1048576,
    "google/gemini-3.8-flash": 1048576,
    "google/gemini-4-argon": 1048576,
    "google/gemini-4-carbon": 1048576,
    "google/gemini-4-hydrogen": 1048576,
    "google/gemma-4-26b-a4b-it": 256000,
    "moonshotai/Kimi-K2-Thinking": 262144,
    "moonshotai/Kimi-K2.5": 262144,
    "moonshotai/kimi-k2.7-code": 262144,
    "moonshotai/kimi-k2.7-code-highspeed": 262144,
    "moonshotai/kimi-k3": 1048576,
    "moonshotai/kimi-k3.1-pro": 1048576,
    "nvidia/nemotron-3-ultra-550b-a55b": 262144,
    "openai/gpt-5.5": 1050000,
    "openai/gpt-5.6-luna": 1050000,
    "openai/gpt-5.6-sol": 1050000,
    "openai/gpt-5.6-terra": 1050000,
    "openai/gpt-6-astra": 1050000,
    "openai/gpt-6-luna": 1050000,
    "openai/gpt-6-sol": 1050000,
    "openai/gpt-6.1-sol": 1050000,
    "stepfun-ai/Step-3.7-Flash": 256000,
    "stepfun-ai/Step-5-Preview": 1048576,
    "tencent/Hy3": 262144,
    "tencent/hy3-preview": 262144,
    "tencent/hy4": 1000000,
    "tencent/hy4-flash": 1000000,
    "tencent/hy4-preview": 262144,
    "xai/grok4.6": 2000000,
    "xai/grok4.7": 500000,
    "zai-org/GLM-4.7-FP8": 202752,
    "zai-org/GLM-5-FP8": 202752,
    "zai-org/GLM-5.1-FP8": 202752,
    "zai-org/GLM-5.2-FP8": 1048576,
    "zai-org/GLM-5.3": 1048576,
    "zai-org/GLM-5.3-Flash": 1048576,
}


def get_context_window(model: str) -> int:
    """Return the known context window for a GMI Cloud model id."""
    return CONTEXT_WINDOWS.get(model, DEFAULT_CONTEXT_WINDOW)
