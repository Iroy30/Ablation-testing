---
name: ablation-workflow
description: Self-bootstrapping orchestrator for cuOpt solver ablation testing (LP/MILP/QP/SOCP) and AI-code triage. Takes a GitHub PR, branch, raw .patch, dirty git diff, or handoff bundle, auto-installs ablation-kit if missing, decomposes 100% of changed lines, runs single-build toggle GPU ablations on exclusive GPUs, and produces SUMMARY.md, plots, code owners, and winning_components.diff.
---

# cuOpt Solver Ablation Workflow (Self-Bootstrapping Orchestrator)

Works from **any** `cuopt` checkout on any compute machine without manual installation or polluting the `cuopt` repository.

## Step 0: Resolve & Bootstrap `ablation-kit` (Run First)

Resolve `TOOL_HOME` and `ABLA_PY` automatically before running any step:

```bash
TOOL_REPO_URL="https://github.com/Iroy30/Ablation-testing.git"
SHARED_NFS_HOME="${CUOPT_ABLA_NFS_HOME:-}"

if [ -d "./toolkit/src/ablation_kit" ]; then
  TOOL_HOME="$(pwd)"
elif [ -n "${CUOPT_ABLA_HOME:-}" ] && [ -d "$CUOPT_ABLA_HOME/toolkit/src/ablation_kit" ]; then
  TOOL_HOME="$CUOPT_ABLA_HOME"
elif [ -n "$SHARED_NFS_HOME" ] && [ -d "$SHARED_NFS_HOME/toolkit/src/ablation_kit" ]; then
  TOOL_HOME="$SHARED_NFS_HOME"
else
  TOOL_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/cuopt-ablation-kit"
  if [ ! -d "$TOOL_HOME/toolkit/src/ablation_kit" ]; then
    git clone --depth 1 "$TOOL_REPO_URL" "$TOOL_HOME"
  else
    git -C "$TOOL_HOME" pull --ff-only || true
  fi
fi

# Ensure a Python with yaml, numpy, matplotlib is ready (isolated .venv fallback)
if python3 -c "import yaml, numpy, matplotlib" 2>/dev/null; then
  ABLA_PY="python3"
else
  VENV="$TOOL_HOME/.venv"
  [ -x "$VENV/bin/python" ] || (python3 -m venv "$VENV" && "$VENV/bin/pip" install -q -e "$TOOL_HOME")
  ABLA_PY="$VENV/bin/python"
fi

ABLA_CMD="PYTHONPATH=$TOOL_HOME/toolkit/src $ABLA_PY -m ablation_kit.cli"
```

All phase sub-skills live at `$TOOL_HOME/.cursor/skills/<sub-skill>/SKILL.md`. All run artifacts go under `./ablation_runs/<run-id>/` (outside `cuopt/`).

## Workflow Checklist & Sub-Skill Dispatch

Read and follow **one sub-skill at a time** in order. Do not skip exit gates.

| Step | Sub-Skill (`$TOOL_HOME/.cursor/skills/...`) | CLI Entrypoint | Exit Gate |
|---|---|---|---|
| **1. Intake & Setup** | `ablation-intake/SKILL.md` | `$ABLA_CMD doctor` → `$ABLA_CMD init` | Pre-filled defaults card accepted; `run_spec.yaml` frozen; `git apply --check` passes |
| **2. Decompose & Triage** | `ablation-decompose/SKILL.md` | `$ABLA_CMD decompose` | `100.0%` disjoint coverage (`0` uncovered, `0` overlapping); Checkpoint 1 approved *(stops here if `mode == static`, optionally running Step 5 for static summary)* |
| **3. Toggle & Build** | `ablation-build-toggle/SKILL.md` | `$ABLA_CMD build` → `$ABLA_CMD smoke` | Isolated worktree compiled via `./build.sh` (or skipped for pure Python); Gate B deterministic smoke passes |
| **4. Execute on GPUs** | `ablation-execute/SKILL.md` | `$ABLA_CMD execute --run-spec <run_spec.yaml>` | Exclusive GPUs only (auto-retires busy GPUs), adaptive 2-stage ablation + `all_general` (if any rejected) + default-mode controls |
| **5. Report & Handoff** | `ablation-classify-and-review/SKILL.md` | `$ABLA_CMD report --run-spec <run_spec.yaml>` | `SUMMARY.md`, `plots/component_ranking.png`, `plots/instance_heatmap.png`, `handoff/winning_components.diff`, owners assigned |
| **6. Split PRs & cuOpt-ify** | `ablation-pr-split/SKILL.md` | `$ABLA_CMD split-prs --run-spec <run_spec.yaml>` | Ordered layer-separated PR folders + stacked local branches (`pr_worktree`), bug & AI-slop audit fixed, AI code cuOpt-ified |

## Core Invariants

1. **Zero pollution of `cuopt`.** Always build in an isolated git worktree (`ablation-kit build --prepare`) and store outputs in `ablation_runs/<run-id>/`.
2. **100% disjoint patch coverage.** Every `+` and `-` line in `code/patch.diff` maps to exactly one component.
3. **One toggle build, zero rebuilds between arms.** Switch components strictly via `CUOPT_ABL_*` env vars.
4. **Hardware hygiene.** Exclusive GPUs only (never run on GPUs with foreign PIDs; retire any GPU that becomes shared mid-run) with disjoint `taskset` CPU slices.
5. **Never drop code silently.** Report evidence, verdicts (`MERGE`/`SYNERGY`/`DROP`/`HARMFUL`/`REJECTED`), and code owners; let owners approve merges.
