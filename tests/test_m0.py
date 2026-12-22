"""M0 unit tests: config validation, external budget caps, telemetry, and dry-run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from reproagent.budget import BudgetEnforcer, CapExceededError
from reproagent.config import CapsConfig, ModelPricing, load_config
from reproagent.orchestrator import Orchestrator
from reproagent.schema import PaperRef, RunRecord


def test_load_dry_run_config() -> None:
    cfg = load_config("configs/dry_run.yaml")
    assert cfg.models["planner"].provider == "mock"
    assert cfg.models["planner"].max_tokens >= 4096
    assert len(cfg.config_hash()) == 12


def test_fr19_rejects_low_max_tokens_for_reasoning_model() -> None:
    cfg = load_config("configs/dry_run.yaml")
    cfg.models["planner"].max_tokens = 1024
    with pytest.raises(ValueError, match="FR-19"):
        cfg.validate_startup()


def test_budget_enforces_token_cap() -> None:
    enforcer = BudgetEnforcer(CapsConfig(max_tokens=100))
    with pytest.raises(CapExceededError) as exc:
        enforcer.record_model_call(
            input_tokens=60, output_tokens=50, reasoning_tokens=0, cost_usd=0.0
        )
    assert exc.value.reason == "cap_tokens"


def test_budget_enforces_reasoning_token_cap() -> None:
    enforcer = BudgetEnforcer(CapsConfig(max_reasoning_tokens=50, max_tokens=1000))
    with pytest.raises(CapExceededError) as exc:
        enforcer.record_model_call(
            input_tokens=10, output_tokens=100, reasoning_tokens=80, cost_usd=0.0
        )
    assert exc.value.reason == "cap_reasoning_tokens"


def test_budget_enforces_usd_cap() -> None:
    enforcer = BudgetEnforcer(CapsConfig(max_usd=0.10))
    with pytest.raises(CapExceededError) as exc:
        enforcer.record_model_call(
            input_tokens=10, output_tokens=10, reasoning_tokens=0, cost_usd=0.15
        )
    assert exc.value.reason == "cap_usd"


def test_budget_enforces_tool_cap() -> None:
    enforcer = BudgetEnforcer(CapsConfig(max_tool_calls=1))
    enforcer.record_tool_call()
    with pytest.raises(CapExceededError) as exc:
        enforcer.record_tool_call()
    assert exc.value.reason == "cap_tools"


def test_budget_enforces_time_cap() -> None:
    enforcer = BudgetEnforcer(CapsConfig(max_wall_clock_s=0), start_time=time.monotonic() - 2)
    with pytest.raises(CapExceededError) as exc:
        enforcer.check()
    assert exc.value.reason == "cap_time"


def test_dry_run_emits_full_artifacts(tmp_path: Path) -> None:
    cfg = load_config("configs/dry_run.yaml")
    orch = Orchestrator(cfg, runs_dir=tmp_path, run_id="test-run")
    record = orch.run_pipeline(
        paper=PaperRef(id="arxiv:0000.00000", repo_url="https://github.com/example/repo"),
        dry_run=True,
    )
    assert record.terminated_by == "completed"
    assert record.usage.reasoning_tokens > 0
    assert record.usage.tool_calls == 2

    run_dir = tmp_path / "test-run"
    for name in ("claims.json", "plan.md", "telemetry.jsonl", "run.json", "report.md"):
        assert (run_dir / name).exists(), f"Missing artifact: {name}"

    loaded = RunRecord.model_validate(json.loads((run_dir / "run.json").read_text(encoding="utf-8")))
    assert loaded.run_id == "test-run"
    assert loaded.schema_version == "1.0"
    assert loaded.region == "us-east-1"

    lines = (run_dir / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


def test_capped_run_still_writes_report_and_run_json(tmp_path: Path) -> None:
    cfg = load_config("configs/dry_run.yaml")
    cfg.caps.max_reasoning_tokens = 10
    orch = Orchestrator(cfg, runs_dir=tmp_path, run_id="capped-run")
    record = orch.run_pipeline(paper=PaperRef(id="arxiv:0000.00000"), dry_run=True)

    assert record.terminated_by == "cap_reasoning_tokens"
    assert (tmp_path / "capped-run" / "run.json").exists()
    assert (tmp_path / "capped-run" / "report.md").exists()
    assert (tmp_path / "capped-run" / "telemetry.jsonl").exists()


def test_ergo_bedrock_config_pricing_loads() -> None:
    cfg = load_config("configs/ergo_bedrock.yaml")
    p = cfg.models["planner"].pricing
    assert p.input_per_1m_usd == 1.10
    assert p.output_per_1m_usd == 3.30
    assert p.cached_input_per_1m_usd == 0.033


def test_non_mock_zero_price_rejected() -> None:
    with pytest.raises(ValueError, match="positive input_per_1m_usd and output_per_1m_usd"):
        load_config("configs/ergo_hf.yaml")


def test_cached_input_pricing() -> None:
    """AWS Bedrock Converse API: inputTokens excludes cacheReadInputTokens."""
    p = ModelPricing(
        input_per_1m_usd=1.10,
        output_per_1m_usd=3.30,
        cached_input_per_1m_usd=0.033,
    )
    # 500k uncached input + 500k cacheReadInputTokens + 1M output
    cost = p.estimate_cost_usd(
        input_tokens=500_000,
        output_tokens=1_000_000,
        cached_input_tokens=500_000,
    )
    expected = 0.55 + 0.0165 + 3.30
    assert cost == pytest.approx(expected)

    # Without cached_input_per_1m_usd, cached tokens are billed at input rate.
    p_no_cache = ModelPricing(input_per_1m_usd=1.10, output_per_1m_usd=3.30)
    assert p_no_cache.estimate_cost_usd(500_000, 0, cached_input_tokens=500_000) == pytest.approx(1.10)


def test_precall_reservation_blocks_tokens_and_usd(tmp_path: Path) -> None:
    class SpyProvider:
        def __init__(self) -> None:
            self.called = False

        def complete(self, prompt: str, *, system: str | None = None):
            self.called = True
            raise AssertionError("provider.complete must not be called when reservation exceeds cap")

    cfg = load_config("configs/dry_run.yaml")
    cfg.caps.max_tokens = 1000  # planner max_tokens=16384 -> exceeds before call
    spy = SpyProvider()
    orch = Orchestrator(cfg, runs_dir=tmp_path, run_id="reserve-tok", providers={"planner": spy})
    with pytest.raises(CapExceededError) as exc:
        orch.call_role("planner", "hello")
    assert exc.value.reason == "cap_tokens"
    assert not spy.called

    cfg2 = load_config("configs/ergo_bedrock.yaml")
    cfg2.caps.max_usd = 0.01  # worst-case 16384 * $3.30 / 1M = $0.054 > $0.01
    spy2 = SpyProvider()
    orch2 = Orchestrator(cfg2, runs_dir=tmp_path, run_id="reserve-usd", providers={"planner": spy2})
    with pytest.raises(CapExceededError) as exc2:
        orch2.call_role("planner", "hello")
    assert exc2.value.reason == "cap_usd"
    assert not spy2.called
