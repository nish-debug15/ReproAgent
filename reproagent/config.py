"""YAML configuration loading, hashing, and FR-19 startup self-checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from reproagent.schema import Role

MIN_REASONING_MAX_TOKENS = 4096


class ModelPricing(BaseModel):
    input_per_1m_usd: float = 0.0
    output_per_1m_usd: float = 0.0
    cached_input_per_1m_usd: float | None = None

    def estimate_cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        """Compute call cost using Bedrock Converse API TokenUsage semantics.

        Per AWS Bedrock docs, `inputTokens` EXCLUDES `cacheReadInputTokens`
        (it counts only non-cached input tokens), and reasoning tokens are
        billed as output tokens. If `cached_input_per_1m_usd` is unset,
        `cached_input_tokens` are billed at `input_per_1m_usd`.
        """
        cached_rate = (
            self.cached_input_per_1m_usd
            if self.cached_input_per_1m_usd is not None
            else self.input_per_1m_usd
        )
        return (
            (input_tokens / 1_000_000) * self.input_per_1m_usd
            + (cached_input_tokens / 1_000_000) * cached_rate
            + (output_tokens / 1_000_000) * self.output_per_1m_usd
        )


class ModelConfig(BaseModel):
    provider: Literal["mock", "bedrock", "openai_compat"]
    model_id: str
    reasoning: bool = False
    max_tokens: int = 4096
    region: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    pricing: ModelPricing = Field(default_factory=ModelPricing)


class CapsConfig(BaseModel):
    max_usd: float = 5.00
    max_wall_clock_s: int = 7200
    max_tool_calls: int = 300
    max_tokens: int = 1_000_000
    max_reasoning_tokens: int = 500_000


class SandboxConfig(BaseModel):
    image: str = "reproagent-sandbox:local"
    network_allowlist: list[str] = Field(default_factory=list)
    cpu: int = 4
    memory_gb: int = 16
    command_timeout_s: int = 1800


class RunConfig(BaseModel):
    run_name: str = "default"
    region: str = "us-east-1"
    models: dict[Role, ModelConfig]
    caps: CapsConfig = Field(default_factory=CapsConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)

    def config_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def validate_startup(self) -> None:
        """FR-19: enforce generous max_tokens for reasoning models and required roles."""
        for role in ("planner", "debugger", "utility"):
            if role not in self.models:
                raise ValueError(f"Missing required model role in config: '{role}'")
        for role, mcfg in self.models.items():
            if mcfg.max_tokens <= 0:
                raise ValueError(f"Role '{role}' max_tokens must be positive.")
            if mcfg.provider != "mock" and (
                mcfg.pricing.input_per_1m_usd <= 0
                or mcfg.pricing.output_per_1m_usd <= 0
            ):
                raise ValueError(
                    f"Non-mock role '{role}' ({mcfg.provider}:{mcfg.model_id}) must define "
                    "positive input_per_1m_usd and output_per_1m_usd pricing."
                )
            if mcfg.reasoning and mcfg.max_tokens < MIN_REASONING_MAX_TOKENS:
                raise ValueError(
                    f"FR-19 check failed: role '{role}' ({mcfg.model_id}) has reasoning=True "
                    f"but max_tokens={mcfg.max_tokens} (< {MIN_REASONING_MAX_TOKENS}). "
                    "Reasoning models may return truncated or empty outputs with small limits."
                )


def load_config(path: str | Path) -> RunConfig:
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {cfg_path}")
    cfg = RunConfig.model_validate(raw)
    cfg.validate_startup()
    return cfg
