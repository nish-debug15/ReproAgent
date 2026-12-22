"""Swappable model providers: mock, Amazon Bedrock, and OpenAI-compatible router."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol

from reproagent.config import ModelConfig


@dataclass
class ModelResponse:
    text: str
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_tokens_reported: bool = True
    latency_s: float = 0.0
    stop_reason: str | None = None
    backend: str | None = None


class ModelProvider(Protocol):
    config: ModelConfig

    def complete(self, prompt: str, *, system: str | None = None) -> ModelResponse:
        ...


class MockProvider:
    """Deterministic zero-spend provider for pipeline development and tests."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def complete(self, prompt: str, *, system: str | None = None) -> ModelResponse:
        t0 = time.perf_counter()
        input_tokens = max(1, len(prompt.split()) * 2)
        if "claims" in prompt.lower():
            text = (
                "Mock claims extraction complete: identified 1 placeholder claim "
                "(dry-run mode, no model API called)."
            )
            reasoning_tokens = 128 if self.config.reasoning else 0
        elif "plan" in prompt.lower():
            text = (
                "# Reproduction Plan (dry-run)\n\n"
                "1. Clone target repository at pinned commit.\n"
                "2. Build environment inside isolated Docker sandbox.\n"
                "3. Run evaluation script for claim `C1` without revealing reported values.\n"
            )
            reasoning_tokens = 256 if self.config.reasoning else 0
        else:
            text = f"[mock:{self.config.model_id}] OK"
            reasoning_tokens = 32 if self.config.reasoning else 0

        output_tokens = max(1, len(text.split()) * 2) + reasoning_tokens
        return ModelResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            reasoning_tokens_reported=True,
            latency_s=round(time.perf_counter() - t0, 4),
            stop_reason="end_turn",
            backend="mock",
        )


class BedrockProvider:
    """Amazon Bedrock Converse API provider with explicit maxTokens and adaptive retries."""

    def __init__(self, config: ModelConfig, default_region: str = "us-east-1") -> None:
        self.config = config
        self.region = config.region or default_region
        self._client = None

    def _get_client(self):
        if self._client is None:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "bedrock-runtime",
                region_name=self.region,
                config=Config(retries={"max_attempts": 5, "mode": "adaptive"}),
            )
        return self._client

    def complete(self, prompt: str, *, system: str | None = None) -> ModelResponse:
        client = self._get_client()
        kwargs: dict = {
            "modelId": self.config.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": self.config.max_tokens},
        }
        if system:
            kwargs["system"] = [{"text": system}]

        t0 = time.perf_counter()
        resp = client.converse(**kwargs)
        latency_s = round(time.perf_counter() - t0, 4)

        content = resp.get("output", {}).get("message", {}).get("content", [])
        text_parts = [block["text"] for block in content if "text" in block]
        usage = resp.get("usage", {}) or {}

        input_tokens = int(usage.get("inputTokens", 0))
        cached_input_tokens = int(usage.get("cacheReadInputTokens", 0) or 0)
        # Known cost gap: Bedrock Converse API also returns `cacheWriteInputTokens`
        # (excluded from `inputTokens`); not tracked or billed yet.
        output_tokens = int(usage.get("outputTokens", 0))

        # Check explicit reasoning token fields if Bedrock reports them.
        reasoning_reported = False
        reasoning_tokens = 0
        for key in ("reasoningTokens", "thinkingTokens"):
            if key in usage:
                reasoning_tokens = int(usage[key])
                reasoning_reported = True
                break

        return ModelResponse(
            text="\n".join(text_parts),
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            reasoning_tokens_reported=reasoning_reported,
            latency_s=latency_s,
            stop_reason=resp.get("stopReason"),
            backend=f"bedrock:{self.region}",
        )


class OpenAICompatProvider:
    """OpenAI-compatible provider (e.g. Hugging Face Inference Providers router)."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            api_key_env = self.config.api_key_env or "OPENAI_API_KEY"
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Missing API key in environment variable '{api_key_env}' "
                    f"for model '{self.config.model_id}'."
                )
            self._client = OpenAI(base_url=self.config.base_url, api_key=api_key)
        return self._client

    def complete(self, prompt: str, *, system: str | None = None) -> ModelResponse:
        client = self._get_client()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=self.config.model_id,
            messages=messages,
            max_tokens=self.config.max_tokens,
        )
        latency_s = round(time.perf_counter() - t0, 4)

        choice = resp.choices[0]
        usage = resp.usage
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        details = getattr(usage, "completion_tokens_details", None)
        reasoning_raw = getattr(details, "reasoning_tokens", None) if details else None
        reasoning_reported = reasoning_raw is not None
        reasoning_tokens = int(reasoning_raw or 0)

        return ModelResponse(
            text=choice.message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            reasoning_tokens_reported=reasoning_reported,
            latency_s=latency_s,
            stop_reason=choice.finish_reason,
            backend=self.config.base_url or "openai_compat",
        )


def build_provider(config: ModelConfig, default_region: str = "us-east-1") -> ModelProvider:
    if config.provider == "mock":
        return MockProvider(config)
    if config.provider == "bedrock":
        return BedrockProvider(config, default_region=default_region)
    if config.provider == "openai_compat":
        return OpenAICompatProvider(config)
    raise ValueError(f"Unsupported provider: {config.provider}")
