"""Run directory management, telemetry.jsonl logging, and report emission."""

from __future__ import annotations

import json
from pathlib import Path

from reproagent.schema import RunRecord, TelemetryRecord


class RunArtifacts:
    """Owns runs/<run_id>/ layout defined in PRD §7.4."""

    def __init__(self, root_dir: str | Path, run_id: str) -> None:
        self.run_dir = Path(root_dir) / run_id
        self.patches_dir = self.run_dir / "patches"
        self.logs_dir = self.run_dir / "logs"
        self.claims_path = self.run_dir / "claims.json"
        self.plan_path = self.run_dir / "plan.md"
        self.telemetry_path = self.run_dir / "telemetry.jsonl"
        self.run_json_path = self.run_dir / "run.json"
        self.report_md_path = self.run_dir / "report.md"

    def ensure_dirs(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.patches_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)

    def append_telemetry(self, record: TelemetryRecord) -> None:
        self.ensure_dirs()
        with self.telemetry_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")

    def write_claims(self, claims: list[dict]) -> None:
        self.ensure_dirs()
        self.claims_path.write_text(json.dumps(claims, indent=2) + "\n", encoding="utf-8")

    def write_plan(self, markdown: str) -> None:
        self.ensure_dirs()
        self.plan_path.write_text(markdown, encoding="utf-8")

    def write_run(self, record: RunRecord) -> None:
        self.ensure_dirs()
        self.run_json_path.write_text(
            record.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    def write_report(self, record: RunRecord) -> None:
        self.ensure_dirs()
        lines = [
            f"# ReproAgent Run Report — `{record.run_id}`",
            "",
            f"- **Paper:** `{record.paper.id}`",
            f"- **Repo:** `{record.paper.repo_url or 'n/a'}`",
            f"- **Region:** `{record.region}`",
            f"- **Config hash:** `{record.config_hash}`",
            f"- **Terminated by:** `{record.terminated_by}`",
            "",
            "## Usage & Cost",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Input tokens | {record.usage.input_tokens} |",
            f"| Output tokens | {record.usage.output_tokens} |",
            f"| Reasoning tokens | {record.usage.reasoning_tokens} |",
            f"| Model cost (USD) | ${record.usage.model_cost_usd:.6f} |",
            f"| Sandbox cost (USD) | ${record.usage.sandbox_cost_usd:.6f} |",
            f"| Wall clock (s) | {record.usage.wall_clock_s:.3f} |",
            f"| Tool calls | {record.usage.tool_calls} |",
            f"| Retries | {record.usage.retries} |",
            "",
            "## Models",
            "",
            "| Role | Model ID |",
            "|---|---|",
        ]
        for role, model_id in record.models.items():
            lines.append(f"| `{role}` | `{model_id}` |")

        lines.extend(["", "## Claims", ""])
        if not record.claims:
            lines.append("_No claims recorded._")
        else:
            lines.extend(
                [
                    "| Claim | Metric | Reported | Reproduced | Gap | Verdict |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for claim in record.claims:
                reported = "n/a" if claim.reported is None else str(claim.reported)
                reproduced = "n/a" if claim.reproduced is None else str(claim.reproduced)
                gap = "n/a" if claim.gap is None else f"{claim.gap:.4f}"
                lines.append(
                    f"| `{claim.claim_id}` | {claim.metric} | {reported} | "
                    f"{reproduced} | {gap} | `{claim.verdict}` |"
                )

        if record.error:
            lines.extend(["", "## Error", "", f"```\n{record.error}\n```"])

        self.report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
