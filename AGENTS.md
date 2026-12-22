# cuOpt Solver Ablation Toolkit (`ablation-kit`)

This repository provides a self-bootstrapping ablation testing and AI-code triage workflow for NVIDIA `cuopt` (LP/MILP/QP/SOCP).

## Agent Skills (Cross-Agent Entry Point)

Canonical skills live under `.cursor/skills/` and are symlinked to `.claude/skills/` (Claude Code) and `.agents/skills/` (Codex / OpenCode / Agent Skills standard):

- **Main orchestrator:** `ablation-workflow/SKILL.md` (run Step 0 bootstrap first, then follow Steps 1–6 in order)
- **Phase sub-skills:**
  1. `ablation-intake/SKILL.md` — `doctor`, `init`
  2. `ablation-decompose/SKILL.md` — `decompose` (100% disjoint line coverage)
  3. `ablation-build-toggle/SKILL.md` — `build`, `smoke` (single-build `CUOPT_ABL_*` toggles in isolated worktree)
  4. `ablation-execute/SKILL.md` — `execute` (exclusive GPUs, adaptive 2-stage ablation)
  5. `ablation-classify-and-review/SKILL.md` — `report` (`SUMMARY.md`, plots, owners, `winning_components.diff`)
  6. `ablation-pr-split/SKILL.md` — `split-prs` (layer-separated PRs, bug/AI-slop audit, stacked branches)

## Quick CLI Usage

```bash
PYTHONPATH=./toolkit/src python3 -m ablation_kit.cli doctor
PYTHONPATH=./toolkit/src python3 -m ablation_kit.cli --help
```

Run unit tests:

```bash
PYTHONPATH=./toolkit/src python3 -m unittest discover -s tests -q
```

## Core Invariants

1. Never mutate or pollute the `cuopt` checkout — always build in an isolated git worktree and write run artifacts outside `cuopt/`.
2. Maintain 100% disjoint coverage of all changed lines (`0` uncovered, `0` overlapping).
3. Build once with `CUOPT_ABL_*` runtime toggles; never rebuild between ablation arms.
4. Run GPU solves only on exclusive idle GPUs (`nvidia-smi` verified) with disjoint `taskset` CPU slices.
