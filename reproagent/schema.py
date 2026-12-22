"""Pydantic schemas for claims, telemetry records, and run.json (v1.0)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal[
    "reproduced",
    "partially_reproduced",
    "not_reproduced",
    "blocked",
    "out_of_scope",
]

Role = Literal["planner", "debugger", "utility"]

TerminatedBy = Literal[
    "completed",
    "cap_tokens",
    "cap_reasoning_tokens",
    "cap_usd",
    "cap_time",
    "cap_tools",
    "error",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PaperRef(BaseModel):
    id: str
    repo_url: str | None = None
    commit: str | None = None


class ClaimRecord(BaseModel):
    """Structured claim extracted during Ingestion (FR-2)."""

    claim_id: str
    table_ref: str | None = None
    metric: str
    dataset: str | None = None
    setting: str | None = None
    reported_value: float | None = None
    reported_variance: float | None = None
    out_of_scope_reason: str | None = None


class ClaimResult(BaseModel):
    """Final verdict for a claim emitted in run.json (FR-13 to FR-15)."""

    claim_id: str
    table_ref: str | None = None
    metric: str
    dataset: str | None = None
    setting: str | None = None
    reported: float | None = None
    reproduced: float | None = None
    gap: float | None = None
    tolerance_band: str | None = None
    verdict: Verdict
    discrepancy_hypothesis: str | None = None
    evidence: list[str] = Field(default_factory=list)


class CapsSnapshot(BaseModel):
    max_tokens: int
    max_reasoning_tokens: int
    max_usd: float
    max_wall_s: int
    max_tool_calls: int


class UsageSummary(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    model_cost_usd: float = 0.0
    sandbox_cost_usd: float = 0.0
    wall_clock_s: float = 0.0
    tool_calls: int = 0
    retries: int = 0


class TelemetryRecord(BaseModel):
    """Per-model-call record written to telemetry.jsonl (FR-20)."""

    timestamp: str = Field(default_factory=utc_now_iso)
    run_id: str
    role: Role
    provider: str
    model_id: str
    backend: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    reasoning_tokens_reported: bool = True
    latency_s: float = 0.0
    cost_usd: float = 0.0
    stop_reason: str | None = None
    error: str | None = None


class RunRecord(BaseModel):
    """Final machine-readable run.json schema (v1.0)."""

    run_id: str
    schema_version: str = "1.0"
    created_at: str = Field(default_factory=utc_now_iso)
    region: str = "us-east-1"
    paper: PaperRef
    config_hash: str
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    tool_versions: dict[str, str] = Field(default_factory=dict)
    sandbox_image_digest: str | None = None
    models: dict[Role, str]
    caps: CapsSnapshot
    usage: UsageSummary = Field(default_factory=UsageSummary)
    claims: list[ClaimResult] = Field(default_factory=list)
    terminated_by: TerminatedBy = "completed"
    error: str | None = None
