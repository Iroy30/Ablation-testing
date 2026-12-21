---
name: ablation-intake
description: Step 1 Walk-Away Setup — gather minimal inputs (PR, branch, raw .patch, uncommitted diff, or handoff bundle), auto-detect cuOpt repo/builds/idle GPUs, propose defaults for one-shot confirmation, and write frozen run_spec.yaml + minimal ablation-input/.
disable-model-invocation: true
---

# Step 1: Intake & Walk-Away Setup

Gather and validate **all** required information up front so the agent can execute Steps 2–5 independently without stalling mid-run.

## Minimal Required Data

- **Static Triage & Decomposition Only (2 items):**
  1. `code/patch.diff` (from PR, git range, raw `.patch`, uncommitted diff, or handoff bundle)
  2. `code/base_commit.txt` (git SHA/ref where `git apply --check` succeeds)
- **Live GPU Ablation (adds 2 items → 4 total):**
  3. `instances/instance_links.yaml` (from a folder of `.mps`/`.mps.gz`/`.lp`, `.txt`/`.yaml` list, or preset)
  4. `ablation_config/ablation_config.yaml` + `ablation_instances.yaml` (`time_limit`, `metric`, `repeats`, `solver_flags`)
- **Everything else is optional:** external reference objectives (falls back to `primal_gap_to_base`), `solve.py`, `results.json`, `claims.yaml`, `run_environment.yaml`, `SHA256SUMS`, and `controls`.

## Workflow

### 1. Auto-Detect First (Do Not Ask Yet)
Run `doctor` and `init` to probe the environment, verify the base commit without mutating the user's working tree, classify touched layers (`cpp_cuda`, `python`, `server`), and write an initial `run_spec.yaml`:

```bash
PYTHONPATH=toolkit/src python3 -m ablation_kit.cli doctor [--cuopt-repo <path>]

PYTHONPATH=toolkit/src python3 -m ablation_kit.cli init \
  <--patch FILE | --pr PR | --git-range RANGE | --working-tree | --handoff PATH> \
  --output-dir <work_dir> \
  [--cuopt-repo <path>] [--base-commit <sha>] \
  [--mode auto|static|live] [--instances <dir_or_list>] \
  [--references <csv_or_json>] [--controls <dir_or_list>] \
  [--time-limit 180] [--repeats 2] [--autonomy pause_at_triage|unattended]
```

*(For full external handoff bundles containing `results.json` + `SHA256SUMS`, you may also run `ablation-kit intake --handoff ...` and `evaluate-handoff` to independently verify claimed logs.)*

### 2. Present ONE Pre-Filled Proposal Card (Accept or Override)
Using `init`'s `proposed_defaults` and `missing_tier_c`, show the user **one** compact summary card with concrete defaults for every choice so they can simply reply `ok` (or override specific lines):

- **Mode:** `live` *(if instances + idle GPUs exist)* or `static` *(triage/review only)*
- **Base commit:** `<verified sha>` *(Hard stop & ask if `base_verified == false`)*
- **Touched layers & build strategy:** `<layers>` → `<reuse_existing_build | python_editable_overlay | isolated_worktree_minimal_cuopt_cli | none_static_only>`
- **Test instances & references:** `<count> instances` (`gap_vs_ref` if refs provided, else `gap_vs_base`)
- **Solver flags & metric:** `cuopt_cli` defaults *(or extracted `solve.py`)*; `<metric>`
- **Budget & GPUs:** `<time_limit>s`, `<repeats>` repeats on idle exclusive GPUs `<ids>` (with wall-clock ETA)
- **Controls:** `<available local preset count or none>`
- **Autonomy:** `pause_at_triage` *(default: pause once after Step 2 Triage before building)* or `unattended`

Re-run `init` with any user overrides so `run_spec.yaml` reflects the final agreed spec.

### 3. Fail-Fast Exit Gate (Must Pass Before Step 2)
Verify before proceeding:
- `init` returned `ready: true` (`missing_tier_c == []`) and `validation.valid == true`.
- `base_verified == true` (`git apply --check` passed cleanly against `base_commit`).
- If `mode == live`: every instance file exists & is readable, build strategy is confirmed, and `>= 1` idle exclusive GPU is available (never silently run on a shared/occupied GPU).
