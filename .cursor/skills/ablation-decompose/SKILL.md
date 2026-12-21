---
name: ablation-decompose
description: Step 2 — Decompose code/patch.diff into 100%-covered disjoint atomic components, check origin/main upstream overlap, flag risks/bugs, and produce the Triage Table (Checkpoint 1). Works with zero build or GPUs.
disable-model-invocation: true
---

# Step 2: Atomic Decomposition & Triage

Partition `code/patch.diff` into **100% disjoint atomic components**, check upstream overlap, flag bugs and non-general hacks, and confirm triage before spending any build or GPU time.

## Workflow

### 1. Run Starter Decomposition & Upstream Check
```bash
PYTHONPATH=toolkit/src python3 -m ablation_kit.cli decompose \
  --patch <work_dir>/ablation-input/code/patch.diff \
  --output-dir <work_dir>/step2_auto \
  --solver-config <work_dir>/ablation-input/code/solver_config.yaml \
  --cuopt-repo <cuopt_repo> \
  --base-commit-file <work_dir>/ablation-input/code/base_commit.txt
```

### 2. Semantic Refinement (`component_rules.yaml`)
Read the actual diff hunks and `step2_auto/triage_table.md`. Author `<work_dir>/component_rules.yaml` to:
- Merge cohesive cross-file features (e.g., header + `.cu` + `CMakeLists.txt`) or split unrelated ideas.
- Tag each component's `triage_status`:
  - `include` — genuine algorithmic/behavioral change to ablate.
  - `already_upstream` — already landed on `origin/main`.
  - `filter_rejected` — non-general hack, user-setting override (`user_override_risk`), or redundant work.
  - `filter_default_change` — default parameter tweak (audit for CLI/header mismatches!).
  - `filter_logging` — pure logging/diagnostics.
- For any `replace_risk` / `bypass_risk` block, decide `replace` vs `alongside` (parallel) vs `both`:
  - **Strict dominance / bug fix** → `replace`.
  - **Portfolio heuristic where old code covers general MIPs** → `alongside` (low contention) or test **both** `replace` and `add` (slot contention).

Re-run `decompose --rules <work_dir>/component_rules.yaml --output-dir <work_dir>/step2` and verify **Gate A**:
`coverage_pct == 100.0`, `uncovered_count == 0`, `overlapping_count == 0`.

### 3. Checkpoint 1 (Human Triage Sign-Off)
- If `autonomy == pause_at_triage` (default): present `step2/triage_table.md` + any bugs/default mismatches found. User replies `ok` or edits keep/drop/mode choices.
- If `autonomy == unattended`: apply recommended triage automatically and log every decision.
- **Note for Step 4:** If any components are tagged `filter_rejected`, automatically include an `all_general` arm (`all` minus rejected hacks) alongside raw `all`.
- **If `mode == static`:** Stop here and emit the final static triage & bug report. Otherwise proceed to Step 3 (`ablation-build-toggle`).
