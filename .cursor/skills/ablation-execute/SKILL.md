---
name: ablation-execute
description: Step 4 — Execute adaptive 2-stage live GPU ablation (Stage 1 screen -> Stage 2 top-K + combo confirmation + controls) strictly on exclusive idle GPUs with automatic busy-GPU retirement and resumable JSON caching.
disable-model-invocation: true
---

# Step 4: Live GPU Ablation & Control Regression Runs

Run controlled ablation and control checks on the Gate-B-verified single toggle build with zero rebuilds between arms.

## Command
```bash
$ABLA_CMD execute \
  --run-spec <work_dir>/run_spec.yaml \
  [--strategy greedy|add_one|drop_one] [--max-rounds 3] \
  [--stage1-instances 5] [--top-k 3] \
  [--no-stage1] [--stage1-only]
```

## Protocol & Built-in Guarantees
1. **Hardware hygiene (`LocalCuOptBackend`):**
   - Verifies GPU exclusivity (`nvidia-smi` zero foreign PIDs, `<= 16 MiB`) before and after every solve.
   - If a foreign process lands on a GPU mid-run, **automatically retires that GPU** and finishes cleanly on remaining exclusive GPUs (never silently pollutes timing).
   - Pins each GPU worker to a disjoint `taskset` CPU slice + `OMP_NUM_THREADS`, with safe `LD_LIBRARY_PATH` and per-solve `result.json` auto-resume.
2. **Adaptive 2-stage execution:**
   - Automatically skips Stage 1 when `total_full_solves <= 120` (or `instances <= 5` / `arms <= 4` / `--no-stage1`).
   - Automatically includes an **`all_general`** arm (`all` minus `filter_rejected`) ONLY when rejected components exist.
   - Scores via `reference_objective` when provided, or directly vs **`base` (`ALL_OFF`)** when external references are omitted.
   - **Fawcett–Hoos greedy strategy (default):** runs Round 1 (`base + c`) to pick `#1`, then greedy forward rounds (`S + c` for remaining `c`, up to `--max-rounds 3`) to catch 2-way / 3-way synergies (like `graph_lns + guided_rins + default_thread_lanes`), auto-stopping once `S` recovers `≥ 95%` of `all_general`/`all` (or `≤ 1 pp` remaining / `≤ 0.5 pp` step gain).
   - Promotes top-K distinct solo winners + every winning cumulative step on the greedy path to Stage 2 across all instances × repeats (or pauses after Stage 1 if `--stage1-only` is set).
3. **Controls check:** runs `base`, `all`, and top combo in default settings mode on configured control instances and writes `results/controls_summary.json`.

Proceed to Step 5 (`ablation-classify-and-review`) once `results/stage2_summary.json` is written.
