---
name: ablation-build-toggle
description: Step 3 — Prepare an isolated git worktree at base_commit, wire runtime CUOPT_ABL_* toggles, compile once via cuOpt's ./build.sh (or skip C++ for Python-only patches), and pass Gate B deterministic smoke checks.
disable-model-invocation: true
---

# Step 3: Toggle Wiring, Single Build & Gate B Smoke Check

Only runs when `run_spec.yaml` has `mode == live`.

## Workflow

### 1. Prepare Isolated Git Worktree
Creates a clean worktree at `base_commit` (never touching the user's active checkout), installs `ablation_toggles.hpp`, and applies `code/patch.diff`:

```bash
PYTHONPATH=toolkit/src python3 -m ablation_kit.cli build \
  --run-spec <work_dir>/run_spec.yaml --prepare
```

### 2. Wire Runtime Toggles (`ABL_ON` / `ABL_MODE`)
- **Pure Python / server patches (`requires_cpp_build == false`):** guard toggled blocks with `os.environ.get("CUOPT_ABL_*")` and skip C++ compilation.
- **C++ / CUDA patches:** inside `worktree_dir`, wrap every `include` component with `ABL_ON(<id>)` / `ABL_MODE(<id>)` (`#include <cuopt/ablation_toggles.hpp>`).

### 3. Compile Once via cuOpt's `./build.sh`
Invokes `LIBCUOPT_BUILD_DIR=... ./build.sh libcuopt --skip-routing-build --skip-grpc-build --skip-tests-build` (or custom `--build-cmd`), and saves `cuopt_cli` + safe `LD_LIBRARY_PATH` (`_deps/rmm-build` before conda `lib`) into `run_spec.yaml`:

```bash
PYTHONPATH=toolkit/src python3 -m ablation_kit.cli build \
  --run-spec <work_dir>/run_spec.yaml --compile [--build-dir <dir>] [--build-cmd "..."]
```

### 4. Mandatory Gate B Smoke Check
Verifies deterministic `ALL_OFF` repeatability, `ALL_ON` exit/divergence, and zero crashes; writes `gate_b_report.json`:

```bash
PYTHONPATH=toolkit/src python3 -m ablation_kit.cli smoke \
  --run-spec <work_dir>/run_spec.yaml --instance <fast_smoke.mps>
```

Proceed to Step 4 (`ablation-execute`) only when `gate_b_report.json` has `passed: true`.
