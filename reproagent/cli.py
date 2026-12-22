"""CLI entrypoint for ReproAgent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reproagent.config import load_config
from reproagent.orchestrator import Orchestrator
from reproagent.schema import PaperRef


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reproagent",
        description="Autonomous ML paper-reproduction agent and cost-per-task harness.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a single reproduction run.")
    run_p.add_argument("--paper", required=True, help="arXiv ID, PDF path, or URL.")
    run_p.add_argument("--repo", default=None, help="Git repository URL or local path.")
    run_p.add_argument("--commit", default=None, help="Pinned git commit hash.")
    run_p.add_argument(
        "--config",
        default="configs/dry_run.yaml",
        help="Path to YAML run config (default: configs/dry_run.yaml).",
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Force configs/dry_run.yaml mock model (zero API spend).",
    )
    run_p.add_argument(
        "--runs-dir",
        default="runs",
        help="Output directory for run artifacts (default: runs).",
    )
    run_p.add_argument("--run-id", default=None, help="Optional explicit run ID.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg_path = Path("configs/dry_run.yaml") if args.dry_run else Path(args.config)
        cfg = load_config(cfg_path)
        orch = Orchestrator(cfg, runs_dir=args.runs_dir, run_id=args.run_id)
        record = orch.run_pipeline(
            paper=PaperRef(id=args.paper, repo_url=args.repo, commit=args.commit),
            dry_run=args.dry_run,
        )
        print(f"Run ID:        {record.run_id}")
        print(f"Terminated by: {record.terminated_by}")
        print(f"Artifacts:     {orch.artifacts.run_dir}")
        return 0 if record.terminated_by == "completed" else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
