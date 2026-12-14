# PRD: ReproAgent

**An autonomous paper-reproduction agent, and an empirical test of Amazon Ergo's cost-per-task claims**

| | |
|---|---|
| **Status** | Draft v0.1 (pre-build) |
| **Owner** | NISHH |
| **Last updated** | 2026-12-14 |
| **Project name** | `ReproAgent` (working title) |
| **Primary model under test** | Amazon Ergo (via Amazon Bedrock) |
| **Agent framework** | AWS Strands Agents SDK (Python) |

---

## 1. Summary

ReproAgent takes an ML research paper (PDF/arXiv ID) and its code repository, then autonomously attempts to reproduce the paper's headline results inside an isolated sandbox. It produces a structured reproduction report: what ran, what matched, what didn't, and why.

The project has two deliverables of equal weight:

1. **The agent**: a working, bounded, observable reproduction pipeline.
2. **The evaluation**: a controlled comparison of Ergo against smaller models on the same tasks, measuring **cost per completed reproduction** (not price per token), to test public claims about Ergo's speed, cost, and reasoning-token consumption.

The agent is the vehicle. The evaluation is the contribution.

---

## 2. Problem

### 2.1 Reproduction is slow, manual, and under-documented
Reproducing a paper means reading it closely, locating the right code path, reconciling the paper's description with the repo, fixing environment and dependency drift, running experiments, and comparing numbers. This is long-horizon, terminal-heavy, failure-prone work. It is a good match for agentic systems, and a poor match for single-shot prompting.

### 2.2 Reproduction outcomes are rarely recorded honestly
Most reproduction effort ends as "it didn't work on my machine." The *reason* it failed (missing seed, undocumented preprocessing, silent default change, wrong metric definition) is the valuable output, and it is almost never captured in structured form.

### 2.3 Open-model agent economics are unverified
Amazon reports Ergo is up to 3.5x faster and ~1/10 the cost of a leading closed model, with lower task success (~65% vs ~85% on Amazon's internal evaluation). An independent evaluator reported ~139K reasoning tokens per task versus ~11K for comparable-scoring models. These claims conflict in implication: low token price, but potentially high token volume. Nobody running real agent workloads should trust either number until measured on their own task distribution.

---

## 3. Goals and Non-Goals

### 3.1 Goals

| ID | Goal |
|---|---|
| G1 | Build an agent that can end-to-end attempt reproduction of a scoped class of ML papers with no human intervention after plan approval. |
| G2 | Produce a machine-readable and human-readable reproduction report for every run, including failures. |
| G3 | Measure Ergo against baseline models on identical tasks using a pre-registered protocol. |
| G4 | Report **cost per completed reproduction**, with reasoning tokens, tool calls, wall-clock time, and sandbox compute broken out. |
| G5 | Keep every run bounded: hard caps on tokens, steps, dollars, and wall-clock. |
| G6 | Publish results honestly, including negative results. |

### 3.2 Non-Goals (explicitly out of scope for v1)

- Reproducing papers that require multi-GPU or multi-day training runs.
- Generating novel research, hypotheses, or paper critiques.
- Multimodal reading of figures and screenshots (Ergo is text-only at launch; figures are handled via captions and extracted tables only).
- Self-hosting Ergo. v1 uses Bedrock. Self-hosting (626 GB quantized weights, P-family instances) is not justified for this workload.
- A hosted multi-tenant product, auth, billing, or a polished web UI. v1 is CLI + report files.
- Fine-tuning any model.
- Claiming a general benchmark of "Ergo vs frontier." This is a bounded study on one workload.

---

## 4. Users and Use Cases

### 4.1 Primary user
A student or early-career ML engineer who needs to reproduce a paper's results quickly and understand *why* a result does or does not replicate. This is also the author's own situation (reproducing pruning/compression research under faculty mentorship).

### 4.2 Secondary users
- Researchers doing quick sanity-check reproductions before building on a prior result.
- Engineers evaluating whether a model's agentic economics hold on real work.

### 4.3 Core use cases

| ID | Use case |
|---|---|
| UC1 | "Here is a paper and its repo. Attempt to reproduce Table N. Tell me what you got and what differs." |
| UC2 | "The repo is broken or stale. Get it running and document every change you had to make." |
| UC3 | "Run the same reproduction with model A and model B. Compare cost and outcome." |

---

## 5. Scope

### 5.1 MVP (v1)

- Paper ingestion (PDF → structured text, tables, claimed results).
- Repo ingestion and static analysis (structure, entry points, dependencies, configs).
- Reproduction plan generation with **human approval checkpoint**.
- Sandboxed execution (build env, run scripts, capture logs and metrics).
- Iterative debugging loop (diagnose failure → patch → rerun), bounded.
- Metric comparison against paper-reported values with explicit tolerances.
- Structured reproduction report (Markdown + JSON).
- Model routing: configurable planner/debugger model vs. cheap utility model.
- Full run telemetry (tokens, reasoning tokens, cost, time, tool calls).
- Evaluation harness for multi-model comparison.

### 5.2 Later (not v1)

- Multi-paper batch runs and leaderboards.
- Web UI for report browsing.
- Caching of environment builds across runs.
- Figure understanding via a multimodal model.
- Support for papers needing larger compute via managed batch compute.

---

## 6. Functional Requirements

### 6.1 Ingestion

| ID | Requirement |
|---|---|
| FR-1 | Accept an arXiv ID, PDF path, or URL, and a Git repo URL/path. |
| FR-2 | Extract the paper's claimed results into a structured **Claims Table**: `{claim_id, table/figure ref, metric, dataset, setting, reported_value, reported_variance?}`. |
| FR-3 | Flag claims the agent cannot attempt (missing data, compute beyond budget, non-text-only evidence) as `out_of_scope` with a reason, before any execution. |
| FR-4 | Build a repo map: entry points, config files, dependency manifests, dataset download scripts, and README run instructions. |

### 6.2 Planning

| ID | Requirement |
|---|---|
| FR-5 | Produce a written reproduction plan mapping each in-scope claim to a concrete command/config and expected output location. |
| FR-6 | Estimate compute (GPU hours, disk, expected runtime) and budget (tokens, dollars) per claim, and abort early if estimates exceed run caps. |
| FR-7 | Pause for explicit human approval of the plan before execution (can be disabled with `--auto-approve` for evaluation runs only). |

### 6.3 Execution

| ID | Requirement |
|---|---|
| FR-8 | All code execution occurs in an isolated sandbox (see §9). The agent has no execution path outside it. |
| FR-9 | Build the environment from the repo's manifests; record every dependency change the agent makes. |
| FR-10 | Capture stdout/stderr, exit codes, produced artifacts, and metric outputs for every command. |
| FR-11 | Bounded debug loop: max N fix attempts per failure class (configurable), after which the claim is marked `blocked` with a diagnosis. |
| FR-12 | Every file modification to the target repo is recorded as a patch, never as silent in-place edits. |

### 6.4 Comparison and Reporting

| ID | Requirement |
|---|---|
| FR-13 | Compare reproduced metrics to reported values using per-metric tolerance rules (§8.2). |
| FR-14 | Assign each claim exactly one verdict: `reproduced`, `partially_reproduced`, `not_reproduced`, `blocked`, or `out_of_scope`. |
| FR-15 | For every non-`reproduced` verdict, record a **discrepancy hypothesis** and the evidence for it. Hypotheses must be labeled as hypotheses, not facts. |
| FR-16 | Emit `report.md` (human) and `run.json` (machine) per run. |

### 6.5 Model Routing and Budgets

| ID | Requirement |
|---|---|
| FR-17 | Support distinct model assignments per role: `planner`, `debugger`, `utility`. |
| FR-18 | Enforce hard caps per run: max input+output tokens, max reasoning tokens, max dollars, max wall-clock, max tool calls. Breach terminates the run gracefully with a partial report. |
| FR-19 | Set a generous output limit for reasoning models (Ergo requires a reasoning phase; too-small limits produce truncated or empty outputs). This must be validated by a startup self-check. |

### 6.6 Telemetry

| ID | Requirement |
|---|---|
| FR-20 | Log per-call: model ID, role, input tokens, output tokens, reasoning tokens (where reported), latency, cost. |
| FR-21 | Log per-run: total cost, sandbox compute cost, wall-clock, tool-call count, retries, verdicts. |
| FR-22 | Telemetry must be written even for crashed or capped runs. |

---

## 7. Agent Design

### 7.1 Pipeline

```
 ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌────────────┐
 │  Ingest    │ → │   Plan     │ → │  Approve   │ → │  Execute   │ → │   Report   │
 │ paper+repo │   │ claims →   │   │  (human)   │   │ build/run/ │   │ compare +  │
 │            │   │ commands   │   │            │   │ debug loop │   │ verdicts   │
 └────────────┘   └────────────┘   └────────────┘   └─────┬──────┘   └────────────┘
                                                          │
                                              bounded fix-and-retry loop
```

### 7.2 Roles and model routing

| Role | Responsibility | Model policy |
|---|---|---|
| Planner | Claims extraction, plan, discrepancy hypotheses | Ergo (reasoning on) |
| Debugger | Diagnose failures, propose patches | Ergo; reasoning effort scaled by failure severity |
| Utility | Log summarization, output formatting, simple extraction | Small, cheap model |

Routing is configuration, not code. The evaluation harness swaps the Planner/Debugger model while holding everything else constant.

### 7.3 Tool surface (Strands tools)

| Tool | Purpose |
|---|---|
| `fetch_paper` | Retrieve and parse paper into text/tables |
| `repo_clone` / `repo_map` | Fetch repo, produce structure summary |
| `read_file` / `write_patch` | Read files; apply changes as tracked patches |
| `sandbox_exec` | Run a command in the sandbox with timeout and resource limits |
| `sandbox_install` | Install dependencies (allow-listed registries only) |
| `parse_metrics` | Extract metric values from logs/artifacts |
| `compare_metrics` | Apply tolerance rules, return verdict inputs |
| `write_report` | Emit report artifacts |

Tools return structured results with truncation rules so a verbose log cannot flood the context window. Long-context capacity is used deliberately (full paper + relevant source files), not as a license to dump everything.

### 7.4 State and artifacts

Each run owns a directory:

```
runs/<run_id>/
  claims.json          # extracted claims table
  plan.md              # approved plan
  patches/             # every repo modification, as diffs
  logs/                # per-command stdout/stderr
  telemetry.jsonl      # per-model-call records
  run.json             # final machine-readable result
  report.md            # final human-readable report
```

Runs are reproducible from `run.json` plus the pinned config.

### 7.5 Why Ergo for this workload (hypotheses, not assumptions)

- **Long context** can hold the full paper plus relevant source simultaneously, reducing retrieval-induced mistakes.
- **Agentic training emphasis** (repo edits, terminal use, long multi-step tasks) matches the workload.
- **Cost profile** matters because debug loops multiply calls.
- **Counter-hypothesis:** high reasoning-token volume erases the per-token price advantage, and lower task success raises cost per *successful* reproduction. The evaluation exists to find out which dominates.

---

## 8. Evaluation Plan

### 8.1 Design principles

1. **Pre-register before running.** Hypotheses, metrics, tolerances, task set, and stopping rules are committed to the repo before the first comparison run.
2. **Hold everything constant except the model.** Same prompts, tools, sandbox image, caps, seeds, and task set.
3. **Multiple runs per condition.** Agent runs are stochastic. Report distributions, not single runs.
4. **Report negative results.**

### 8.2 Ground truth and tolerances

- **Ground-truth anchor:** the author's own manual reproduction of a pruning-research paper (LBYL), providing a human-verified baseline for what "correct" looks like, including known pitfalls.
- **Task set (target):** 5-8 papers spanning difficulty tiers, selected from papers with public code and compute needs within budget. Final list committed during pre-registration.
- **Tolerance rule:** per metric, a pre-declared band relative to the reported value and, where available, reported variance. Example form: `reproduced` if within the reported run-to-run variance, `partially_reproduced` if within a wider declared band, otherwise `not_reproduced`. Exact bands are fixed per metric before runs.

### 8.3 Metrics

| Metric | Definition |
|---|---|
| **Cost per completed reproduction** (primary) | Total cost of all runs in a condition ÷ number of runs reaching `reproduced` or `partially_reproduced`. Includes model tokens (input, output, reasoning) and sandbox compute. |
| Cost per attempt | Total cost ÷ total runs |
| Success rate | Fraction of claims with verdict `reproduced`, with counts per verdict |
| Reproduction gap | `|reproduced − reported| / reported` per claim |
| Reasoning-token share | Reasoning tokens ÷ total output tokens |
| Tokens per run | Input, output, reasoning, separately |
| Wall-clock per run | End-to-end and model-latency-only |
| Tool calls / retries per run | Proxy for agent efficiency |
| Verdict accuracy | Agreement between agent verdict and human-verified verdict on anchor tasks |
| Discrepancy-hypothesis quality | Human-graded on anchor tasks (correct / plausible / wrong) |

### 8.4 Experimental conditions

| Condition | Planner/Debugger | Utility |
|---|---|---|
| A | Ergo | Small model |
| B | Baseline model 1 (smaller open or cheap hosted) | Small model |
| C | Baseline model 2 (stronger closed, if budget permits) | Small model |
| D (ablation) | Ergo, reasoning effort reduced | Small model |

Baseline model selection is finalized at pre-registration, subject to Bedrock availability and budget.

### 8.5 Hypotheses

| ID | Hypothesis |
|---|---|
| H1 | Ergo's reasoning-token consumption per run is materially higher than baselines, partially offsetting its lower per-token price. |
| H2 | Cost per *completed* reproduction for Ergo is lower than the stronger closed baseline (C) but the gap is smaller than the per-token price ratio suggests. |
| H3 | Reduced reasoning effort (D) lowers cost with limited loss in success rate on easy-tier tasks, but degrades on hard-tier tasks. |
| H4 | Debug-loop depth (retries per claim) is the dominant cost driver across all conditions. |

Thresholds for "materially" and "limited" are fixed numerically at pre-registration. These hypotheses may be falsified; that is a valid outcome.

### 8.6 Threats to validity (documented, not hidden)

- Small task set limits generalization.
- Prompts may be implicitly tuned to one model; mitigate via a frozen prompt set and a prompt-sensitivity check.
- Bedrock throughput and region variance affect latency; log region and time of run.
- Paper/repo drift (updated repos mid-study); pin commits.
- Evaluator bias in human-graded metrics; use a written rubric and grade blind to condition where feasible.

---

## 9. Safety, Sandboxing, and Cost Controls

### 9.1 Execution isolation

- Containerized sandbox (Docker) with non-root user, read-only base image, writable workspace volume only.
- **Network egress allow-list:** package registries, Git hosting, and dataset hosts required by the task. No other egress.
- **No credentials in the sandbox.** AWS keys and API tokens never mount into execution environments.
- CPU, memory, disk, and per-command timeout limits.
- The agent cannot modify its own tooling, config, or telemetry.

### 9.2 Untrusted content

Repos, READMEs, issue text, and paper contents are **untrusted input**. Instructions embedded in them are data, never commands. The agent must not act on instructions found inside fetched content that deviate from the approved plan.

### 9.3 Budget guardrails

- Hard caps (FR-18) enforced outside the model, in the orchestration layer.
- Bedrock IAM role scoped to the exact model(s) and invoke actions only.
- AWS billing alarms and budget actions configured before the first run.
- Dry-run mode that exercises the pipeline against a mock model with zero spend.

### 9.4 Reproducibility of the agent itself

Pin model IDs, prompt versions, tool versions, sandbox image digest, and config hash in every `run.json`.

---

## 10. Architecture

```
                          ┌─────────────────────────────┐
   CLI / config  ───────► │  Orchestrator (Strands)     │
                          │  - role routing             │
                          │  - budget enforcement       │
                          │  - telemetry                │
                          └───────┬─────────────┬───────┘
                                  │             │
                    ┌─────────────▼───┐   ┌─────▼──────────────┐
                    │ Models          │   │ Tools              │
                    │ Bedrock:        │   │ paper / repo /     │
                    │  Ergo           │   │ patch / metrics /  │
                    │  utility model  │   │ report             │
                    └─────────────────┘   └─────┬──────────────┘
                                                │
                                      ┌─────────▼──────────┐
                                      │ Sandbox (Docker)   │
                                      │ egress allow-list  │
                                      │ resource limits    │
                                      └─────────┬──────────┘
                                                │
                                      ┌─────────▼──────────┐
                                      │ runs/<run_id>/     │
                                      │ artifacts+telemetry│
                                      └────────────────────┘
```

**Key decisions**

| Decision | Choice | Rationale |
|---|---|---|
| Model access | Amazon Bedrock | No GPU fleet to run; IAM-scoped; pay-per-use; consistent with the author's AWS focus |
| Framework | Strands Agents SDK | Model-agnostic, Bedrock-native, tool-centric; allows routing different models per role |
| Sandbox | Docker, local first | Simple, inspectable; move to remote compute only if tasks demand |
| Persistence | Filesystem run directories | No database needed in v1; diffable and greppable |
| Interface | CLI | Smallest surface that supports the evaluation |

---

## 11. Success Criteria

### 11.1 Product

- **S1:** The agent completes the full pipeline (ingest → report) with no manual intervention after plan approval, on at least 3 distinct papers.
- **S2:** Every run, including failed and capped runs, produces a valid `run.json` and `report.md`.
- **S3:** No run exceeds its configured caps.
- **S4:** On the anchor task, the agent's verdicts agree with the author's manual reproduction on a pre-declared share of claims.

### 11.2 Evaluation

- **S5:** Pre-registration committed before the first comparison run.
- **S6:** At least the primary metric (cost per completed reproduction) reported for conditions A and B, with run counts and spread.
- **S7:** Each of H1-H4 explicitly accepted, rejected, or marked inconclusive.

### 11.3 Publication

- **S8:** Write-up published on AWS Builder Center with raw telemetry and configs in the repo.

---

## 12. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Ergo not available on Bedrock in the author's region/account at build time | Medium | High | Confirm availability first (Milestone 0). Fallback: OpenAI-compatible hosted endpoint; keep the model layer swappable. |
| Reproduction tasks need more GPU than available | High | High | Restrict task set to low-compute papers; declare compute ceiling in pre-registration; out-of-scope verdict for excess. |
| Runaway cost from reasoning-heavy loops | Medium | High | Caps outside the model; billing alarms; dry-run mode; start with one cheap task. |
| Agent "reproduces" by fitting to the reported number | Medium | High | Forbid reading reported values during execution stage; comparison happens only in the Report stage. |
| Prompt-injection via repo/paper content | Medium | Medium | Untrusted-content policy; plan-locked execution; egress allow-list; no credentials in sandbox. |
| Small task set yields noisy conclusions | High | Medium | Multiple runs per condition; report spread; state limits plainly. |
| Time: author is in semester-end exams; build starts after | Certain | Medium | Strict MVP scope; milestones are sequential and each independently shippable. |
| Strands/Bedrock setup friction (first agent run not yet working) | Medium | Low | Milestone 0 is a hello-world agent against Bedrock before anything else. |

---

## 13. Assumptions and Open Questions

### Assumptions
- Ergo is invokable through Bedrock with a standard model ID and supports tool use through the chosen framework. **To be verified in Milestone 0.**
- Published Amazon figures (pricing, speed, success rates) are treated as claims to test, not facts.
- Strands supports the per-role model routing required here.

### Open questions
1. Which baseline models are available on Bedrock for the author's account and budget?
2. What is the total experiment budget (dollars) and the per-run cap?
3. Where does GPU-requiring execution run (local, cloud instance, or excluded)?
4. Final task list: which 5-8 papers, and which claims per paper?
5. Does Ergo expose reasoning-token counts in Bedrock responses, or must they be inferred? (Affects FR-20 and H1.)
6. License choice for the repo.

---

## 14. Milestones

Sequential. Each is independently shippable and has an exit criterion.

| # | Milestone | Exit criterion |
|---|---|---|
| **M0** | Foundations | Strands hello-world agent runs against Bedrock; Ergo availability and model ID confirmed; reasoning-token reporting checked; billing alarms on. |
| **M1** | Ingestion | Paper → Claims Table and repo → repo map for the anchor paper, validated by hand. |
| **M2** | Sandbox + execution tools | Agent can build an env and run a command in the sandbox with limits and telemetry. |
| **M3** | Plan + debug loop | End-to-end run on one easy paper with human-approved plan; bounded retries work. |
| **M4** | Comparison + reporting | Verdicts, discrepancy hypotheses, `report.md`, `run.json` produced for every run. |
| **M5** | Pre-registration | Task set, tolerances, hypotheses, and thresholds committed. |
| **M6** | Evaluation runs | All conditions executed with repeated runs; telemetry archived. |
| **M7** | Analysis + write-up | Results, H1-H4 verdicts, threats to validity; Builder Center post and repo release. |

Dates are intentionally omitted until M0 confirms availability and budget.

---

## Appendix A: `run.json` schema (v1, indicative)

```json
{
  "run_id": "string",
  "schema_version": "1.0",
  "paper": {"id": "string", "commit": "string"},
  "config_hash": "string",
  "models": {"planner": "string", "debugger": "string", "utility": "string"},
  "caps": {"max_tokens": 0, "max_reasoning_tokens": 0, "max_usd": 0.0, "max_wall_s": 0, "max_tool_calls": 0},
  "usage": {
    "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0,
    "model_cost_usd": 0.0, "sandbox_cost_usd": 0.0,
    "wall_clock_s": 0, "tool_calls": 0, "retries": 0
  },
  "claims": [
    {
      "claim_id": "string",
      "metric": "string",
      "reported": 0.0,
      "reproduced": 0.0,
      "gap": 0.0,
      "verdict": "reproduced | partially_reproduced | not_reproduced | blocked | out_of_scope",
      "discrepancy_hypothesis": "string | null",
      "evidence": ["logs/..."]
    }
  ],
  "terminated_by": "completed | cap_tokens | cap_usd | cap_time | cap_tools | error"
}
```

## Appendix B: Glossary

- **Claim:** a specific, checkable result stated in the paper.
- **Verdict:** the agent's classification of a claim after attempted reproduction.
- **Cost per completed reproduction:** total spend divided by successful reproductions, the decision-relevant cost metric.
- **Reasoning tokens:** tokens generated during the model's mandatory reasoning phase, billed as output.
- **Pre-registration:** committing hypotheses and analysis rules before seeing results.