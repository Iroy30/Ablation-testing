---
name: ablation-classify-and-review
description: Step 5 — Generate SUMMARY.md, verdicts (MERGE/SYNERGY/DROP/HARMFUL/BUG), component_ranking.png, instance_heatmap.png, git-log code owners, and handoff/winning_components.diff from run_spec.yaml and Step 4 results.
disable-model-invocation: true
---

# Step 5: Report, Plots, Code Owners & Winning Diff

Run after Step 4 completes (or after Step 2 in `static` mode to produce a static triage + code-owner summary).

## 1. Run Deterministic Report Generator

```bash
$ABLA_CMD report --run-spec <work_dir>/run_spec.yaml
```

## 2. Generated Deliverables (`<work_dir>/`)

- `SUMMARY.md`: ranked Stage 2 leaderboard (`Mean`, `Median`, `Max`, `Gain vs Base`, `95% CI`, `W/T/L`, `% Total Gain`, `Repeat Std`, `Verdict`), Stage 1 screen summary (if run), default-mode controls table, risk flags & `git log` code owners, and GPU hygiene audit (including any GPUs retired mid-run).
- `plots/component_ranking.png`: horizontal bar chart of mean gap % vs `base` dashed line, color-coded by verdict.
- `plots/instance_heatmap.png`: per-instance gain-vs-base heatmap across Stage 2 arms.
- `handoff/winning_components.diff`: clean isolated diff containing **only** validated `MERGE` components (applicable on `base_commit`).

## 3. Agent Verification & Delivery

1. Inspect `<work_dir>/SUMMARY.md` and embed both PNG charts (`![Component Ranking](...)` and `![Instance Heatmap](...)`) when presenting results to the user.
2. Call out:
   - Top winning components (`MERGE`) and `% of total gain` recovered by top-K / combo.
   - Any `BUG` / `HARMFUL` / `filter_rejected` components (including default-mismatch or user-override bugs).
   - Control regression status (`PASS` / any regressions) and any retired GPUs.
   - Assigned code owners and pointer to `handoff/winning_components.diff`.
