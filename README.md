# ReproAgent

**An autonomous paper-reproduction agent for ML research, and a controlled test of Amazon Ergo's real cost per task.**

> **Status: pre-alpha, design stage.** The architecture, requirements, and evaluation protocol are defined in [`docs/PRD.md`](docs/PRD.md). Code is not yet implemented. Everything below describing commands and behavior is the **target interface**, not a shipped feature. This README will be updated as milestones land.

---

## What it does

Give ReproAgent an ML paper and its code repository. It will:

1. **Extract** the paper's claimed results into a structured claims table.
2. **Plan** a concrete reproduction (claim → command → expected output) and pause for your approval.
3. **Execute** the plan in an isolated sandbox: build the environment, run experiments, debug failures within hard limits.
4. **Compare** reproduced numbers against reported ones using pre-declared tolerances.
5. **Report** a verdict per claim and, for failures, an evidence-backed hypothesis for *why* the result diverged.

Every run, successful or not, produces a machine-readable `run.json` and a human-readable `report.md`.

## Why this exists

Two problems, one project.

**Reproduction is slow and its failures go undocumented.** The valuable output of a failed reproduction is the reason (an undocumented seed, a silent default change, a metric defined differently from the paper), and it usually evaporates.

**Open-model agent economics are unverified.** Amazon Ergo is advertised as faster and far cheaper than leading closed models, at lower task success. Independent measurements suggest it may spend roughly an order of magnitude more reasoning tokens per task than comparable models. Low price per token does not imply low cost per task. This project measures it on a real long-horizon workload:

> **Primary metric: cost per completed reproduction**, covering input, output, and reasoning tokens plus sandbox compute, divided by *successful* reproductions.

The agent is the vehicle. The evaluation is the contribution.

---

## How it works

```
 Ingest ──► Plan ──► Approve ──► Execute ──► Report
 paper+repo  claims→    human      build/run/   compare +
             commands   checkpoint debug loop   verdicts
                                      │
                          bounded fix-and-retry
```

### Roles and model routing

| Role | Job | Default model |
|---|---|---|
| Planner | Claims extraction, plan, discrepancy hypotheses | Ergo (via Amazon Bedrock) |
| Debugger | Diagnose failures, propose patches | Ergo, reasoning effort scaled by severity |
| Utility | Log summarization, formatting | Small, cheap model |

Routing is configuration. The evaluation harness swaps Planner/Debugger models while holding prompts, tools, sandbox, caps, and seeds constant.

### Verdicts

Each claim gets exactly one:

| Verdict | Meaning |
|---|---|
| `reproduced` | Within the declared tolerance of the reported value |
| `partially_reproduced` | Outside tolerance but within the wider declared band |
| `not_reproduced` | Outside all bands, with a recorded discrepancy hypothesis |
| `blocked` | Could not run (environment, data, retry cap hit), with diagnosis |
| `out_of_scope` | Excluded up front (compute, data, or modality), with reason |

### Integrity rule

The agent **never sees the reported value during execution**. Comparison happens only in the Report stage. This prevents "reproducing" a number by tuning toward it.

---

## Architecture

```
   CLI / config ──► Orchestrator (Strands Agents SDK)
                     ├─ role routing
                     ├─ budget enforcement (outside the model)
                     └─ telemetry
                        │                 │
                 Models (Bedrock)      Tools
                 Ergo / utility        paper · repo · patch · metrics · report
                                          │
                                   Sandbox (Docker)
                                   egress allow-list · resource limits
                                          │
                                   runs/<run_id>/
                                   artifacts + telemetry
```

| Component | Choice | Why |
|---|---|---|
| Model access | Amazon Bedrock | No GPU fleet to operate, IAM-scoped, pay-per-use |
| Agent framework | [Strands Agents SDK](https://strandsagents.com) (Python) | Bedrock-native, tool-centric, per-role model routing |
| Sandbox | Docker | Simple and inspectable |
| Persistence | Filesystem run directories | Diffable, greppable, no database in v1 |
| Interface | CLI | Smallest surface that supports the evaluation |

Ergo is **not** self-hosted. The quantized weights are ~626 GB and need P-family GPU instances, which is unjustified for this workload.

### Run directory

```
runs/<run_id>/
  claims.json         extracted claims table
  plan.md             approved plan
  patches/            every repo modification as a diff
  logs/               per-command stdout/stderr
  telemetry.jsonl     per-model-call records
  run.json            final machine-readable result
  report.md           final human-readable report
```

---

## Target interface

*Planned. Not implemented yet.*

```bash
# Dry run against a mock model: exercises the pipeline with zero spend
reproagent run --paper arxiv:<id> --repo <git-url> --dry-run

# Real run with plan approval checkpoint
reproagent run --paper arxiv:<id> --repo <git-url> --config configs/ergo.yaml

# Evaluation: same tasks, multiple models
reproagent eval --suite suites/v1.yaml --conditions ergo,baseline1 --runs 5
```

### Configuration (indicative)

```yaml
models:
  planner:   {provider: bedrock, model_id: "<ERGO_MODEL_ID>", reasoning: true, max_tokens: 16384}
  debugger:  {provider: bedrock, model_id: "<ERGO_MODEL_ID>", reasoning: true, max_tokens: 16384}
  utility:   {provider: bedrock, model_id: "<SMALL_MODEL_ID>"}

caps:                     # enforced by the orchestrator, not the model
  max_usd: 5.00
  max_wall_clock_s: 7200
  max_tool_calls: 300
  max_reasoning_tokens: 500000

sandbox:
  image: reproagent-sandbox:<digest>
  network_allowlist: [pypi.org, files.pythonhosted.org, github.com, huggingface.co]
  cpu: 4
  memory_gb: 16
  command_timeout_s: 1800
```

`<ERGO_MODEL_ID>` is a placeholder. Confirm the model ID and regional availability in your Bedrock console.

**Reasoning models need a generous output limit.** Ergo runs a mandatory reasoning phase; if `max_tokens` is too low, the budget is spent on reasoning and the response comes back truncated or empty. ReproAgent runs a startup self-check for this.

---

## Evaluation

The evaluation follows four rules:

1. **Pre-registered.** Hypotheses, metrics, tolerances, task set, and stopping rules are committed before the first comparison run.
2. **One variable.** Only the model changes between conditions.
3. **Repeated runs.** Agent runs are stochastic, so distributions are reported, not single runs.
4. **Negative results are published.**

### Metrics

| Metric | Definition |
|---|---|
| **Cost per completed reproduction** | Total spend ÷ runs reaching `reproduced` / `partially_reproduced` |
| Cost per attempt | Total spend ÷ total runs |
| Success rate | Verdict distribution across claims |
| Reproduction gap | `\|reproduced − reported\| / reported` |
| Reasoning-token share | Reasoning tokens ÷ output tokens |
| Wall-clock, tool calls, retries | Efficiency proxies |
| Verdict accuracy | Agreement with human-verified verdicts on the anchor task |

### Hypotheses under test

| ID | Hypothesis |
|---|---|
| H1 | Ergo's reasoning-token use per run is materially higher than baselines, partly offsetting its lower per-token price. |
| H2 | Cost per *completed* reproduction is lower than the stronger closed baseline, but by less than the per-token price ratio implies. |
| H3 | Reduced reasoning effort cuts cost with limited success loss on easy tasks, but degrades on hard ones. |
| H4 | Debug-loop depth is the dominant cost driver in every condition. |

Any of these may be falsified. That is a valid result. Numeric thresholds are fixed at pre-registration.

### Ground truth

The anchor task is a pruning-research paper ("Training-Free Restoration of Pruned Neural Networks", LBYL) that the author is reproducing **manually**, which provides a human-verified reference for what a correct reproduction and its known pitfalls look like.

### Known threats to validity

Small task set; prompt sensitivity across models; Bedrock latency variance by region and time; repo drift (commits are pinned); evaluator bias in human-graded metrics (rubric, blind grading where feasible). These are documented rather than hidden.

---

## Safety model

- **Isolation:** all code runs in a non-root container with a read-only base image, resource limits, per-command timeouts, and a network egress allow-list.
- **No credentials in the sandbox.** AWS keys and tokens are never mounted into execution environments.
- **Untrusted input:** repos, READMEs, and paper text are data. Instructions embedded in them are never obeyed, and execution is locked to the approved plan.
- **Hard budgets:** token, dollar, time, and tool-call caps are enforced by the orchestrator. Breaching one ends the run with a partial report.
- **Scoped IAM:** the Bedrock role is limited to the exact models and invoke actions needed.
- **Patch discipline:** every change to the target repo is a recorded diff, never a silent edit.

**Set AWS billing alarms before your first real run.** Reasoning-heavy agent loops can cost more than expected.

---

## Scope

### In scope (v1)
Paper and repo ingestion, human-approved planning, sandboxed execution, bounded debug loop, tolerance-based comparison, structured reports, per-role model routing, full telemetry, and the multi-model evaluation harness.

### Explicitly out of scope (v1)
- Multi-GPU or multi-day training reproductions
- Figure and screenshot understanding (Ergo is text-only at launch)
- Self-hosting Ergo
- Hosted product, auth, billing, or web UI
- Fine-tuning
- Claims of a general "Ergo vs frontier" ranking. This is one bounded study on one workload.

---

## Roadmap

| # | Milestone | Exit criterion |
|---|---|---|
| M0 | Foundations | Strands hello-world on Bedrock; Ergo model ID and availability confirmed; reasoning-token reporting checked |
| M1 | Ingestion | Claims table and repo map for the anchor paper, validated by hand |
| M2 | Sandbox + tools | Build and run commands in the sandbox with limits and telemetry |
| M3 | Plan + debug loop | End-to-end run on one easy paper |
| M4 | Compare + report | Verdicts, hypotheses, `report.md`, `run.json` for every run |
| M5 | Pre-registration | Task set, tolerances, hypotheses, thresholds committed |
| M6 | Evaluation runs | All conditions, repeated runs, telemetry archived |
| M7 | Write-up | Results, H1-H4 verdicts, Builder Center post, repo release |

Progress is tracked in the repo's issues and project board.

---

## Prerequisites (planned)

- Python 3.11+
- Docker
- An AWS account with Amazon Bedrock access in a region where your chosen models are available, and AWS credentials configured locally
- Budget approval for experiments. Set billing alarms first.

## Repository layout (planned)

```
reproagent/
  orchestrator/     Strands agents, role routing, budget enforcement
  tools/            paper, repo, patch, sandbox, metrics, report tools
  sandbox/          Dockerfile and egress policy
  eval/             harness, suites, analysis notebooks
configs/            model and run configs
suites/             pre-registered task suites
docs/
  PRD.md
runs/               run artifacts (gitignored by default)
```

---

## Contributing

The project is at design stage, so the most useful contributions right now are:

- Review of [`docs/PRD.md`](docs/PRD.md), especially the evaluation protocol and threats to validity
- Suggestions for low-compute papers with public code that suit the task suite
- Corrections where a claim here about Ergo, Bedrock, or Strands is wrong

Open an issue before starting work on code.

## Disclaimer

Ergo figures cited in this project (pricing, speed, benchmark results, reasoning-token usage) come from Amazon's launch materials and third-party estimates and may change. They are treated here as **claims to test**, not established facts. Verify against Amazon's official documentation before relying on them.

## License

To be decided before the first code release.

## Author

**Nishit Patel**
GitHub: [@nish-debug15](https://github.com/nish-debug15) · LinkedIn: [nishit-patell](https://linkedin.com/in/nishit-patell)
