---
name: ablation-pr-split
description: Step 6 — Split winning (or static-triaged) changes into human-readable, layer-separated PRs with stacked local git branches, run a bug & AI-slop audit, and cuOpt-ify AI-generated code (minimal diff, reuse existing cuOpt structures, strip bloat).
disable-model-invocation: true
---

# Step 6: Split into Clean PRs, Bug Audit & cuOpt-ify

Works either **after Step 5** (splits only validated `MERGE` winners + required dependencies) or **after Step 2 in `static` mode** (splits all non-junk components without GPU runs).

## 1. Generate Ordered PR Slices & Local Stacked Branches

```bash
$ABLA_CMD split-prs --run-spec <work_dir>/run_spec.yaml
# Optional overrides: --scope winners|all_clean|auto   --no-branches
```

Outputs under `<work_dir>/prs/`:
- `pr_plan.json`: ordered PR stack, file counts, `applies_cleanly` status, branch names, and static findings.
- `pr-01-<slug>/`, `pr-02-<slug>/`, ... each containing:
  - `patch.diff` (clean isolated diff)
  - `PR.md` (title, stacking order, files, code owners, checklist)
  - `audit.md` (static bug & AI-slop findings)
- Local git branches `ablation/<run-id>/pr-XX-<slug>` inside `<work_dir>/pr_worktree` (never touches the user's checkout and never pushes to GitHub).

## 2. Agent Bug Audit & "cuOpt-ify" Pass (Per PR Branch)

Check out each branch in `<work_dir>/pr_worktree` in stack order and clean it to cuOpt engineering standards:

1. **Fix concrete bugs (from `audit.md` + deep code review):**
   - Sync header (`.hpp`) and implementation (`.cu`/`.cpp`) defaults if one changed without the other.
   - Replace silent user-setting overrides with opt-in settings or documented defaults.
   - Replace early-return heuristic bypasses with `alongside` integration unless replacement was proven superior.
   - Guard any wall-clock/RNG/atomic nondeterminism under `mip_determinism_mode`; check bounds, CUDA error macros, and stream sync.
2. **cuOpt-ify AI-generated code:**
   - **Minimal diff:** revert unrelated reformatting, comment edits, and renames.
   - **Reuse cuOpt infrastructure:** replace custom vectors/allocators/timers/graph helpers with existing `rmm::device_uvector`, `raft::handle_t`, `mip_solver_context_t`, `settings_t`, and cuOpt utilities.
   - **Strip AI slop:** delete verbose tutorial comments, dead debug prints, unused helpers, and redundant checks that duplicate existing invariants.
3. **Refresh & verify:**
   - Commit the cleaned code on each PR branch (rebasing stacked child branches cleanly if a parent changed).
   - Export the updated `patch.diff` (`git diff <parent>..HEAD > <work_dir>/prs/<pr_id>/patch.diff`).
   - Optionally compile-check C++ PR branches (`./build.sh libcuopt ...`) and run unit tests before presenting the final PR stack to the user.
