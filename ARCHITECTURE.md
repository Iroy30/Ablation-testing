# cuOpt Ablation Testing System — Architecture Document

> **Living Design Doc** — Tracks agreed design decisions across Task 1 (MVP Handoff, Inputs & Outputs), Task 2 (Reviewable Decomposition & AI-Code Cleanup), and Task 3 (Modular Source Code Refactor).

## Design Progress Tracker

| Section | Task | Status |
|---|---|---|
| 1. System Goals & Overview | Task 1 | **Locked** |
| 2. Input Contract & Steps 1–4 | Task 1 | **Implemented & Verified** |
| 3. Handoff & Self-Bootstrapping Cursor Skill | Task 1 | **Implemented & Verified** |
| 4. Build Strategy (With & Without Existing Build) | Task 1 | **Implemented & Verified** |
| 5. Output Contract & Human Checkpoints | Task 1 | **Implemented & Verified** |
| 6. Reviewable PR Splitting, Bug-Finding & cuOpt-ification | Task 2 | **Implemented & Verified** |
| 7. Modular Toolkit Codebase Architecture | Task 3 | **Implemented & Verified** |

---

## 1. System Goals & Overview

Build a low-friction, team-wide ablation and code-assessment system for evaluating AI-generated (and human-authored) changes to **cuOpt** (`rapidsai/cuopt`).

- **Target users:** cuOpt engineers running **Cursor** on compute machines (local multi-GPU nodes or clusters) alongside the `cuopt` repository.
- **Core design principle:** Keep **deterministic, quantitative, and hardware-sensitive work** in a modular Python engine (`ablation_kit`), and **semantic, unstructured, and interactive work** in Cursor skills — with zero manual install friction and zero pollution of the `cuopt` repository.

---

## 2. Input Contract

Everything a user can bring to the agent is grouped into **2 required inputs** (or just **1** for static triage/review without live GPU runs), **optional extras**, and **auto-detected context**.

### 2.1 Required Inputs

#### 1. The Code Change *(Required for everything)*
The user brings **any ONE** of the following:
- **A GitHub PR** — e.g. `https://github.com/rapidsai/cuopt/pull/1234` (or `#1234`).
- **A git branch or commit range** — e.g. `origin/main..feat/my-ai-heuristics` or a single commit SHA.
- **A raw `.patch` / `.diff` file** — e.g. `/path/to/changes.patch` *(plus base commit if it does not apply cleanly to `main`; git blob `index` headers are checked automatically first)*.
- **A handoff folder / `.tar.gz` bundle** — e.g. `handoff-pr8u6zm.tar.gz` (an AI agent's full drop containing patch, `solve.py`, logs, reference scores, etc.).
- **Uncommitted changes already in their open `cuopt` repo** — e.g. *"ablate my current git diff"*.

#### 2. The Test Instances *(Required ONLY if running live GPU ablation; not needed for static triage/review)*
The user brings **any ONE** of the following:
- **A folder of problem files** — e.g. `/data/openai_scheduling/` containing `.mps`, `.mps.gz`, or `.lp` files.
- **A file list (`.txt` / `.yaml`)** — explicit paths to specific instances.
- **A named built-in preset** — e.g. `miplib-controls` (pointing to shared team datasets on NFS).

### 2.2 Optional Extras *(Never Required — Smart Fallbacks Apply)*

| Optional Input | Example | Fallback if Omitted |
|---|---|---|
| **Reference scores (`.csv` / `.json`)** | Gurobi 600s objectives per instance | Score every component directly relative to `base` (`ALL_OFF`) |
| **Custom solver flags / `solve.py`** | `--mip-cut-passes 400 --mip-heuristics-only false` | Auto-read from bundle's `solve.py` if present; otherwise use `cuopt_cli` defaults |
| **Time limit & repeats** | `180s`, `2 repeats` (or *"quick 30-min screen"*) | Propose a sensible 2-stage budget from instance count & idle GPUs and confirm |
| **Metric / goal** | `MILP primal gap`, `solve time`, `LP speed` | Default to `primal gap` (time-limited MILP) or `shifted geom mean solve time` |
| **Control / regression instances** | `/data/miplib_controls/` | Use built-in team control preset (auto-skipping unavailable files with a warning) |
| **Existing `cuopt` build dir or custom build command** | `/raid/me/cuopt_build` or `--build-cmd "..."` | Auto-detect existing build dir, overlay Python-only patches directly, or run an isolated native-arch `cuopt_cli` build |

### 2.3 Auto-Detected Context *(User Does Not Need to Provide)*
- Free / exclusive GPUs via `nvidia-smi` (skipping any GPU with foreign PIDs).
- Disjoint CPU core slices (`taskset`) & thread budgets (`nproc` / NUMA layout).
- Upstream commit overlap against `origin/main`.
- Atomic line-level decomposition of the patch (`100%` disjoint coverage).
- File-level code-owner attribution from `git log`.

### 2.4 Minimal Required Data (`run_spec.yaml`)
The Agent populates `run_spec.yaml` during Intake and Python validates it against only the minimal required fields:
- **Static Triage & Decomposition Only (2 required fields):**
  1. `patch.diff` — unified diff of the changes.
  2. `base_commit` — git SHA or branch where `git apply --check` passes.
- **Live GPU Ablation (adds 2 fields → 4 required total):**
  3. `instances` — folder or list of `.mps` / `.mps.gz` / `.lp` files.
  4. `run_config` — `time_limit`, `metric`, `repeats`, `solver_flags` *(all have defaults if omitted)*.
- **Everything else is optional:** reference objectives (falls back to `gap_vs_base`), `solve.py`, `results.json`, `claims.yaml`, `run_environment.yaml`, `SHA256SUMS`, and `controls`.

### 2.5 Missing-Information & Recovery Policy
- **Tier A (Auto-recover silently, log in `run_spec.yaml`):** missing ref scores → score vs `base`; missing rationale → infer from diff; partial missing controls → run available subset + warn; some GPUs busy → use only idle exclusive GPUs.
- **Tier B (Propose & confirm in ONE bundled prompt before compute):** missing `cuopt` clone or build dir; missing instances (still run static triage first); missing time limit/metric/flags → propose concrete budget + ETA once.
- **Tier C (Hard stop & ask immediately):** raw `.patch` fails `git apply --check` on inferred commits/main; all GPUs busy or unavailable (never silently pollute timing); missing `gh` auth or unreadable paths.

### 2.6 Step 1 — Intake & Walk-Away Setup *(Locked & Implemented)*
Step 1 gathers and validates **all** information up front so the agent can execute unattended afterward without blocking mid-run:
1. **Auto-detect first:** `cuopt` repo, clean `base_commit` (`git apply --check`), touched layers (`cpp/cuda`, `python`, `server`), existing build dir / conda env, idle exclusive GPUs (`nvidia-smi`), and any `solve.py`/flags present.
2. **One pre-filled proposal card (accept or override):** For every remaining decision, the agent proposes a concrete default and lets the user reply `ok` or override specific fields:
   - **Run mode:** Live GPU ablation *(if GPUs + instances available; else static triage)*
   - **Test instances:** *(user path/list/preset if live)* + **Ref scores:** default `none` → score vs `base` (`ALL_OFF`)
   - **Solver flags & metric:** default `cuopt_cli` defaults (or extracted `solve.py`); `primal_gap` (MILP) / `solve_time` (LP)
   - **Budget:** concrete `time_limit`, repeats, 2-stage plan & wall-clock ETA sized to detected idle GPUs
   - **Controls:** built-in local preset (skip missing with warning)
   - **Build:** reuse detected build dir, Python-only overlay, or isolated native-arch `cuopt_cli` worktree build
   - **Autonomy:** default pause once after Step 2 Triage before building (or user can opt for fully unattended)
3. **Fail-fast gate:** Verifies `git apply --check`, readable instance files, build strategy, and ≥1 exclusive GPU (if live), then writes frozen `ablation_runs/<run-id>/run_spec.yaml`.

### 2.7 Step 2 — Decomposition & Triage *(Locked & Implemented)*
Cleanly separated from Step 3 (Toggle & Build) so static-only runs stop right here with zero compile or GPU cost:
1. **Python (`decomposer.py`, trimmed to ~350 lines):** deterministic starter grouping (`decompose_auto`) or declarative YAML rules (`decompose_with_rules`), **100% disjoint line coverage proof**, `git show origin/main` vs `base_commit` upstream overlap check (independent of checked-out branch), risk flags (`replace_risk`, `bypass_risk`, `user_override_risk`, `determinism_risk`, `driver_overridden`, `dead_in_driver_run`), and `triage_table.md` / `coverage_report.md` generation.
2. **Agent:** reads the diff hunks, refines `component_rules.yaml` semantically (merging cross-file features, flagging bugs/default mismatches, choosing `replace` vs `alongside`), and re-verifies 100% coverage.
3. **Checkpoint 1 & Defaults:** `mode` defaults to `live` (if instances provided) or `static` (patch-only); `autonomy` defaults to `pause_at_triage` (user replies `ok` or edits triage once before building; override to `unattended` in Step 1). If any components are tagged `filter_rejected`, Step 4 automatically adds an `all_general` arm (`all` minus rejected hacks); skipped if nothing was rejected.

### 2.8 Step 3 — Toggle Wiring, Single Build & Gate B Smoke Check *(Locked & Implemented)*
Only runs when `mode == live`:
1. **`ablation-kit build --prepare`:** Creates an isolated git worktree at `base_commit` (never dirtying the user's active `cuopt` checkout), installs `cpp/include/cuopt/ablation_toggles.hpp`, and applies `code/patch.diff`.
2. **Toggle wiring (Agent):** Guards included components with `ABL_ON(...)` / `ABL_MODE(...)` (C++/CUDA) or `os.environ.get("CUOPT_ABL_*")` (pure Python/server).
3. **`ablation-kit build --compile`:** Calls cuOpt's own `./build.sh libcuopt --skip-routing-build --skip-grpc-build --skip-tests-build` with `LIBCUOPT_BUILD_DIR` (or custom `--build-cmd`; skips C++ completely for pure-Python patches) and records `cuopt_cli` + safe `LD_LIBRARY_PATH` (`_deps/rmm-build` ahead of conda `lib`) in `run_spec.yaml`.
4. **`ablation-kit smoke` (Gate B):** Runs deterministic `--mip-determinism-mode 1` checks (`ALL_OFF` × 2 repeatability, `ALL_ON` divergence, mode variants zero-crash) and writes `gate_b_report.json`.

### 2.9 Step 4 — Live GPU Execution & Controls *(Locked & Implemented)*
Runs via `ablation-kit execute --run-spec <run_spec.yaml>`:
1. **Hardware hygiene (`LocalCuOptBackend`):** `nvidia-smi` PID exclusivity checks before/after every solve, **automatic busy-GPU retirement** if a foreign job arrives mid-run, disjoint `taskset` CPU slices + `OMP_NUM_THREADS`, safe `LD_LIBRARY_PATH`, and per-solve `result.json` auto-resume.
2. **Adaptive 2-stage protocol (`run_live_two_stage`):**
   - Skips Stage 1 automatically when `total_full_solves <= 120` (or `instances <= 5` / `arms <= 4` / `--no-stage1`).
   - Includes `all_general` (`all` minus `filter_rejected`) automatically only when rejected components exist.
   - Auto-promotes top-K distinct winners + top-2 combo to Stage 2 (with optional `--stage1-only` pause for manual combo picking).
   - Scores vs `reference_objective` when present, or directly vs `base` (`ALL_OFF`) when references are absent.
3. **Controls:** Runs `base`, `all`, and top combo in `default` settings mode on configured controls → `results/controls_summary.json`.

---

## 3. Handoff & Self-Bootstrapping Cursor Skill *(Locked & Implemented — Task 1)*

- Single entry-point `.cursor/skills/ablation-workflow/SKILL.md` works from **any** `cuopt` checkout with zero manual setup.
- **Step 0 bootstrap order:** co-located `./toolkit` → `$CUOPT_ABLA_HOME` → optional `$CUOPT_ABLA_NFS_HOME` → auto-clone `https://github.com/Iroy30/Ablation-testing.git` into `~/.local/share/cuopt-ablation-kit` + isolated `.venv` fallback if `yaml`/`numpy`/`matplotlib` are missing.

---

## 4. Build Strategy *(Locked & Implemented — Task 1)*

- **Static triage (`mode == static`):** Zero build, zero GPU cost.
- **Pure Python / server patch:** Skips C++ build automatically.
- **C++ / CUDA patch:** Isolated git worktree at `base_commit` → calls cuOpt's own `./build.sh libcuopt --skip-routing-build --skip-grpc-build --skip-tests-build` with `LIBCUOPT_BUILD_DIR` (or custom `--build-cmd`) + safe `LD_LIBRARY_PATH` (`_deps/rmm-build` before conda `lib`) + Gate B deterministic smoke check.

---

## 5. Output Contract & Human Checkpoints *(Locked & Implemented — Task 1)*

- Self-contained `ablation_runs/<run-id>/` via `ablation-kit report --run-spec <run_spec.yaml>`:
  - `run_spec.yaml`, `SUMMARY.md` (leaderboard, verdicts `MERGE`/`SYNERGY`/`DROP`/`HARMFUL`/`BUG`, controls, `git log` owners, GPU hygiene audit), `plots/component_ranking.png`, `plots/instance_heatmap.png`, `handoff/winning_components.diff`, `step2/`, `results/`.
- **Human checkpoints:** 1 pre-filled defaults card in Step 1 + Checkpoint 1 after Step 2 Triage (optional `--autonomy unattended` skips Checkpoint 1; optional `--stage1-only` pauses after Stage 1).

---

## 6. Reviewable PR Splitting, Bug-Finding & cuOpt-ification *(Locked & Implemented — Task 2)*

Runs via `ablation-kit split-prs --run-spec <run_spec.yaml>` + `.cursor/skills/ablation-pr-split/SKILL.md` (works after Step 5 on winning components **or** directly after Step 2 in `static` mode):
1. **Multi-layer & feature splitting (`pr_splitter.py`):** separates `cpp_solver` (one PR per separable feature in `depends_on` topological order), `python_bindings`, `server`, `tests`, and `build_docs` with zero overlap and zero dropped lines.
2. **Option A delivery:** writes ordered `prs/pr-XX-<slug>/{patch.diff, PR.md, audit.md}` **and** creates clean independent/stacked local git branches (`ablation/<run-id>/pr-XX-<slug>`) inside an isolated `pr_worktree` verified via `git apply --check` (never touches the user's checkout or pushes to GitHub).
3. **Bug audit & cuOpt-ify:** deterministic static detector flags `.cu`/`.hpp` default mismatches, silent user-setting overrides, heuristic bypasses, unseeded RNG/determinism hazards, and AI logging/comment slop; the Agent then runs a per-branch bug-fix and cuOpt-ification pass (minimal diff, reuse `rmm`/`raft`/existing cuOpt structs, strip slop).

---

## 7. Modular Toolkit Codebase Architecture *(Locked & Implemented — Task 3)*

Each module under `toolkit/src/ablation_kit/` owns one focused stage:
- `env_detect.py` + `intake.py`: hardware/repo auto-detection & minimal `run_spec.yaml` intake (`doctor`, `init`).
- `patch_parser.py` + `decomposer.py`: unified diff parsing, 100% disjoint decomposition, upstream checks, risk flags, and shared `write_manifest`/`load_manifest` (`decompose`).
- `toggle_builder.py`: isolated git worktree, `./build.sh` compilation, safe `LD_LIBRARY_PATH`, and Gate B smoke runner (`build`, `smoke`).
- `backends.py` + `ablation_runner.py` + `metrics.py` + `regression.py` + `classifier.py`: exclusive-GPU execution with mid-run busy-GPU retirement, `taskset` pinning, resume caching, and adaptive 2-stage ablation (`execute`).
- `review.py`: `SUMMARY.md`, verdicts, plots, code owners, and `winning_components.diff` (`report`).
- `pr_splitter.py`: multi-layer PR splitting, static bug/AI-slop audit, and isolated stacked local branches (`split-prs`).
- `cli.py`: thin CLI dispatcher exposing all 8 workflow commands (`doctor`, `init`, `decompose`, `build`, `smoke`, `execute`, `report`, `split-prs`).
