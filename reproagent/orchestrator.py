"""M0 Orchestrator: role routing, external budget enforcement, and telemetry."""

from __future__ import annotations

import uuid
from pathlib import Path

from reproagent.budget import BudgetEnforcer, CapExceededError
from reproagent.config import RunConfig
from reproagent.models import ModelProvider, ModelResponse, build_provider
from reproagent.schema import (
    CapsSnapshot,
    ClaimRecord,
    ClaimResult,
    PaperRef,
    Role,
    RunRecord,
    TelemetryRecord,
    TerminatedBy,
)
from reproagent.telemetry import RunArtifacts


PROMPT_VERSIONS = {"m0_smoke": "0.1.0"}
TOOL_VERSIONS = {"orchestrator": "0.1.0"}


class Orchestrator:
    """Runs bounded, instrumented model calls and writes complete run artifacts."""

    def __init__(
        self,
        config: RunConfig,
        *,
        runs_dir: str | Path = "runs",
        run_id: str | None = None,
        providers: dict[Role, ModelProvider] | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or f"{config.run_name}-{uuid.uuid4().hex[:8]}"
        self.artifacts = RunArtifacts(runs_dir, self.run_id)
        self.budget = BudgetEnforcer(config.caps)
        self.providers = providers or {
            role: build_provider(mcfg, default_region=config.region)
            for role, mcfg in config.models.items()
        }

    def call_role(
        self,
        role: Role,
        prompt: str,
        *,
        system: str | None = None,
    ) -> ModelResponse:
        provider = self.providers[role]
        mcfg = self.config.models[role]
        estimated_input = max(1, (len(prompt) + len(system or "")) // 4)
        self.budget.check_reservation(
            estimated_input_tokens=estimated_input,
            max_output_tokens=mcfg.max_tokens,
            pricing=mcfg.pricing,
        )

        try:
            resp = provider.complete(prompt, system=system)
        except Exception as exc:
            self.artifacts.append_telemetry(
                TelemetryRecord(
                    run_id=self.run_id,
                    role=role,
                    provider=mcfg.provider,
                    model_id=mcfg.model_id,
                    reasoning_tokens_reported=False,
                    error=str(exc),
                )
            )
            raise

        cost_usd = mcfg.pricing.estimate_cost_usd(
            resp.input_tokens,
            resp.output_tokens,
            cached_input_tokens=resp.cached_input_tokens,
        )
        self.artifacts.append_telemetry(
            TelemetryRecord(
                run_id=self.run_id,
                role=role,
                provider=mcfg.provider,
                model_id=mcfg.model_id,
                backend=resp.backend,
                input_tokens=resp.input_tokens,
                output_tokens=resp.output_tokens,
                reasoning_tokens=resp.reasoning_tokens,
                reasoning_tokens_reported=resp.reasoning_tokens_reported,
                latency_s=resp.latency_s,
                cost_usd=cost_usd,
                stop_reason=resp.stop_reason,
            )
        )
        self.budget.record_model_call(
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            reasoning_tokens=resp.reasoning_tokens,
            cost_usd=cost_usd,
        )
        return resp

    def run_pipeline(
        self,
        *,
        paper: PaperRef,
        dry_run: bool = False,
    ) -> RunRecord:
        """Execute the M0 skeleton pipeline (Ingest -> Plan -> Report).

        Execution sandbox is added in M2; dry-run exercises telemetry, budgets,
        and artifact emission end-to-end with zero API spend.
        """
        self.artifacts.ensure_dirs()
        terminated_by: TerminatedBy = "completed"
        error_msg: str | None = None
        claim_results: list[ClaimResult] = []

        try:
            claims_resp = self.call_role(
                "planner",
                f"Extract claims schema summary for paper {paper.id}.",
            )
            placeholder_claim = ClaimRecord(
                claim_id="C1",
                table_ref="Table 1",
                metric="placeholder_metric",
                setting="dry-run" if dry_run else "m0-smoke",
                reported_value=None,
            )
            self.artifacts.write_claims([placeholder_claim.model_dump(mode="json")])
            self.budget.record_tool_call()

            plan_resp = self.call_role(
                "planner",
                f"Draft reproduction plan for {paper.id} (repo: {paper.repo_url or 'n/a'}).",
            )
            plan_text = plan_resp.text + f"\n\n<!-- ingestion note: {claims_resp.stop_reason} -->\n"
            self.artifacts.write_plan(plan_text)
            self.budget.record_tool_call()

            claim_results.append(
                ClaimResult(
                    claim_id="C1",
                    table_ref="Table 1",
                    metric="placeholder_metric",
                    setting="dry-run" if dry_run else "m0-smoke",
                    verdict="out_of_scope",
                    discrepancy_hypothesis=(
                        "M0 pipeline skeleton: sandbox execution lands in M2."
                    ),
                    evidence=["claims.json", "plan.md"],
                )
            )
        except CapExceededError as exc:
            terminated_by = exc.reason
            error_msg = exc.detail
        except Exception as exc:
            terminated_by = "error"
            error_msg = str(exc)

        record = RunRecord(
            run_id=self.run_id,
            region=self.config.region,
            paper=paper,
            config_hash=self.config.config_hash(),
            prompt_versions=PROMPT_VERSIONS,
            tool_versions=TOOL_VERSIONS,
            sandbox_image_digest=self.config.sandbox.image,
            models={role: mcfg.model_id for role, mcfg in self.config.models.items()},
            caps=CapsSnapshot(
                max_tokens=self.config.caps.max_tokens,
                max_reasoning_tokens=self.config.caps.max_reasoning_tokens,
                max_usd=self.config.caps.max_usd,
                max_wall_s=self.config.caps.max_wall_clock_s,
                max_tool_calls=self.config.caps.max_tool_calls,
            ),
            usage=self.budget.snapshot_usage(),
            claims=claim_results,
            terminated_by=terminated_by,
            error=error_msg,
        )
        # FR-22: always emit run.json and report.md, even on capped or failed runs.
        self.artifacts.write_run(record)
        self.artifacts.write_report(record)
        return record
