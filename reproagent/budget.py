"""External budget cap enforcement outside the model (FR-18)."""

from __future__ import annotations

import time

from reproagent.config import CapsConfig, ModelPricing
from reproagent.schema import TerminatedBy, UsageSummary


class CapExceededError(RuntimeError):
    """Raised when a run exceeds any configured hard budget cap."""

    def __init__(self, reason: TerminatedBy, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class BudgetEnforcer:
    """Tracks live usage against hard caps and terminates runs gracefully."""

    def __init__(self, caps: CapsConfig, start_time: float | None = None) -> None:
        self.caps = caps
        self.start_time = time.monotonic() if start_time is None else start_time
        self.usage = UsageSummary()

    def elapsed_s(self) -> float:
        return round(time.monotonic() - self.start_time, 4)

    def record_model_call(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
    ) -> None:
        self.usage.input_tokens += input_tokens
        self.usage.output_tokens += output_tokens
        self.usage.reasoning_tokens += reasoning_tokens
        self.usage.model_cost_usd = round(self.usage.model_cost_usd + cost_usd, 8)
        self.usage.wall_clock_s = self.elapsed_s()
        self.check()

    def record_tool_call(self, *, count: int = 1, retry: bool = False) -> None:
        self.usage.tool_calls += count
        if retry:
            self.usage.retries += 1
        self.usage.wall_clock_s = self.elapsed_s()
        self.check()

    def record_sandbox_cost(self, cost_usd: float) -> None:
        self.usage.sandbox_cost_usd = round(self.usage.sandbox_cost_usd + cost_usd, 8)
        self.usage.wall_clock_s = self.elapsed_s()
        self.check()

    def snapshot_usage(self) -> UsageSummary:
        self.usage.wall_clock_s = self.elapsed_s()
        return self.usage.model_copy(deep=True)

    def check_reservation(
        self,
        *,
        estimated_input_tokens: int,
        max_output_tokens: int,
        pricing: ModelPricing,
    ) -> None:
        """Pre-call worst-case reservation against token and USD caps."""
        self.check()
        projected_tokens = (
            self.usage.input_tokens
            + self.usage.output_tokens
            + estimated_input_tokens
            + max_output_tokens
        )
        if projected_tokens > self.caps.max_tokens:
            raise CapExceededError(
                "cap_tokens",
                f"Pre-call reservation exceeds token cap: "
                f"{projected_tokens} > {self.caps.max_tokens}",
            )
        worst_case_cost = pricing.estimate_cost_usd(
            estimated_input_tokens, max_output_tokens
        )
        projected_usd = (
            self.usage.model_cost_usd + self.usage.sandbox_cost_usd + worst_case_cost
        )
        if projected_usd > self.caps.max_usd:
            raise CapExceededError(
                "cap_usd",
                f"Pre-call reservation exceeds dollar cap: "
                f"${projected_usd:.4f} > ${self.caps.max_usd:.4f}",
            )

    def check(self) -> None:
        total_tokens = self.usage.input_tokens + self.usage.output_tokens
        total_usd = self.usage.model_cost_usd + self.usage.sandbox_cost_usd
        elapsed = self.elapsed_s()

        if total_tokens > self.caps.max_tokens:
            raise CapExceededError(
                "cap_tokens",
                f"Token cap exceeded: {total_tokens} > {self.caps.max_tokens}",
            )
        if self.usage.reasoning_tokens > self.caps.max_reasoning_tokens:
            raise CapExceededError(
                "cap_reasoning_tokens",
                f"Reasoning token cap exceeded: {self.usage.reasoning_tokens} > {self.caps.max_reasoning_tokens}",
            )
        if total_usd > self.caps.max_usd:
            raise CapExceededError(
                "cap_usd",
                f"Dollar cap exceeded: ${total_usd:.4f} > ${self.caps.max_usd:.4f}",
            )
        if elapsed > self.caps.max_wall_clock_s:
            raise CapExceededError(
                "cap_time",
                f"Wall-clock cap exceeded: {elapsed:.1f}s > {self.caps.max_wall_clock_s}s",
            )
        if self.usage.tool_calls > self.caps.max_tool_calls:
            raise CapExceededError(
                "cap_tools",
                f"Tool-call cap exceeded: {self.usage.tool_calls} > {self.caps.max_tool_calls}",
            )
