"""Execution backends for running ablation and regression arms (local cuOpt, SLURM, replay)."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ablation_kit.env_detect import detect_gpus
from ablation_kit.log_parser import parse_incumbents_csv, parse_solver_log
from ablation_kit.models import Component, RunRecord
from ablation_kit.toggle_builder import build_arm_env, build_runtime_ld_library_path


class ExecutionBackend(ABC):
    """Solver-agnostic execution backend interface."""

    @abstractmethod
    def run_arm(
        self,
        arm_name: str,
        components: list[Component],
        enabled_ids: set[str],
        instances: list[dict[str, Any]],
        time_limit: float,
        repeats: int,
        settings_mode: str = "claimed",
        mode_overrides: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
        split_map: dict[str, str] | None = None,
        instance_class: str = "default",
    ) -> list[RunRecord]:
        raise NotImplementedError


class LocalCuOptBackend(ExecutionBackend):
    """Executes cuopt_cli or solve.py locally across exclusive GPUs with CPU pinning & auto-resume."""

    def __init__(
        self,
        driver_script: Path | None,
        instances_dir: Path | None,
        output_root: Path,
        num_cpu_threads: int = 16,
        python_executable: str | None = None,
        gpus: list[int] | None = None,
        cuopt_cli_path: Path | None = None,
        ld_library_path: str | None = None,
        solver_flags: list[str] | None = None,
        enforce_exclusive_gpu: bool = True,
        resume: bool = True,
    ) -> None:
        self.driver_script = driver_script
        self.instances_dir = instances_dir
        self.output_root = output_root
        self.num_cpu_threads = num_cpu_threads
        self.python_executable = python_executable or sys.executable
        self.gpus = list(gpus) if gpus else [0]
        self.cuopt_cli_path = cuopt_cli_path
        self.ld_library_path = ld_library_path or (
            build_runtime_ld_library_path(cuopt_cli_path.parent) if cuopt_cli_path else None
        )
        self.solver_flags = list(solver_flags or [])
        self.enforce_exclusive_gpu = enforce_exclusive_gpu
        self.resume = resume
        self._gpu_lock = threading.Lock()
        self.retired_gpus: set[int] = set()

    def _is_gpu_clean(self, gpu_id: int) -> bool:
        if not self.enforce_exclusive_gpu:
            return True
        info = detect_gpus()
        if not info.get("nvidia_smi_available") or info.get("error"):
            return True
        return gpu_id in info.get("idle_exclusive_gpu_ids", [])

    def _acquire_clean_gpu(self, gpu_pool: "queue.Queue[int]") -> int:
        """Pop an idle exclusive GPU from pool, auto-retiring any GPU occupied by foreign processes."""
        while True:
            with self._gpu_lock:
                remaining = [g for g in self.gpus if g not in self.retired_gpus]
                if not remaining:
                    raise RuntimeError(f"All configured GPUs {self.gpus} were retired due to foreign processes.")
            gpu_id = gpu_pool.get()
            if gpu_id in self.retired_gpus:
                continue
            if self._is_gpu_clean(gpu_id):
                return gpu_id
            with self._gpu_lock:
                self.retired_gpus.add(gpu_id)

    def _cpu_slice_for_gpu(self, gpu_id: int) -> str | None:
        if not shutil.which("taskset"):
            return None
        slot = self.gpus.index(gpu_id) if gpu_id in self.gpus else 0
        ncpu = os.cpu_count() or self.num_cpu_threads
        lo = (slot * self.num_cpu_threads) % max(1, ncpu)
        hi = min(ncpu - 1, lo + self.num_cpu_threads - 1)
        return f"{lo}-{hi}" if hi >= lo else None

    def _resolve_instance_path(self, inst: dict[str, Any]) -> Path:
        if inst.get("path") and Path(inst["path"]).is_file():
            return Path(inst["path"])
        name = inst["name"]
        if self.instances_dir is not None:
            for ext in (".mps", ".mps.gz", ".lp", ".lp.gz"):
                cand = self.instances_dir / f"{name}{ext}"
                if cand.is_file():
                    return cand
        raise FileNotFoundError(f"Instance file not found for {name} (dir={self.instances_dir})")

    def _run_single(
        self,
        arm_name: str,
        inst: dict[str, Any],
        rep: int,
        time_limit: float,
        settings_mode: str,
        arm_env: dict[str, str],
        split_map: dict[str, str] | None,
        instance_class: str,
        gpu_pool: "queue.Queue[int]",
    ) -> RunRecord:
        name = inst["name"]
        mps_path = self._resolve_instance_path(inst)
        case_dir = self.output_root / arm_name / settings_mode / f"run-{rep}" / name
        case_dir.mkdir(parents=True, exist_ok=True)
        log_path = case_dir / "solver.log"
        metrics_file = case_dir / "metrics.json"
        cache_file = case_dir / "result.json"

        rc = 0
        cached = None
        if self.resume and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                cached = None

        if cached is None and not (self.resume and metrics_file.exists() and log_path.exists()):
            gpu_id = self._acquire_clean_gpu(gpu_pool)
            cpu_slice = self._cpu_slice_for_gpu(gpu_id)
            t0 = time.monotonic()
            clean_after = True
            try:
                env = {
                    **os.environ,
                    **arm_env,
                    "CUOPT_ABL_SEED": str(rep),
                    "CUDA_VISIBLE_DEVICES": str(gpu_id),
                    "OMP_NUM_THREADS": str(self.num_cpu_threads),
                }
                if self.ld_library_path:
                    env["LD_LIBRARY_PATH"] = self.ld_library_path

                if self.cuopt_cli_path is not None:
                    cmd = [
                        str(self.cuopt_cli_path),
                        str(mps_path),
                        "--time-limit",
                        str(time_limit),
                        "--num-cpu-threads",
                        str(self.num_cpu_threads),
                    ]
                    if settings_mode == "claimed" and self.solver_flags:
                        cmd.extend(self.solver_flags)
                else:
                    cmd = [
                        self.python_executable,
                        "-u",
                        str(self.driver_script),
                        "--instance-path",
                        str(mps_path),
                        "--output-dir",
                        str(case_dir),
                        "--time-limit",
                        str(time_limit),
                        "--num-cpu-threads",
                        str(self.num_cpu_threads),
                    ]
                if cpu_slice:
                    cmd = ["taskset", "-c", cpu_slice, *cmd]

                with log_path.open("w", encoding="utf-8") as logf:
                    proc = subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, timeout=time_limit + 180, check=False)
                rc = proc.returncode
                clean_after = self._is_gpu_clean(gpu_id)
            finally:
                if clean_after and gpu_id not in self.retired_gpus:
                    gpu_pool.put(gpu_id)
                else:
                    with self._gpu_lock:
                        self.retired_gpus.add(gpu_id)

            wall_s = round(time.monotonic() - t0, 2)
        else:
            gpu_id = cached.get("gpu_id", -1) if cached else -1
            cpu_slice = cached.get("cpu_slice") if cached else None
            wall_s = cached.get("wall_seconds", 0.0) if cached else 0.0
            clean_after = cached.get("gpu_clean_after", True) if cached else True
            rc = cached.get("returncode", 0) if cached else 0

        mdata = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else {}
        incumbents = parse_incumbents_csv(case_dir / "incumbents.csv")
        diag = parse_solver_log(log_path) if log_path.exists() else {}

        objective = mdata.get("objective_value", diag.get("logged_best_objective"))
        dual_bound = mdata.get("dual_bound", diag.get("logged_best_bound"))
        solve_time = mdata.get("solving_time", diag.get("logged_solve_seconds"))
        status = mdata.get("status")
        if status is None:
            log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            if "Status: Optimal" in log_text:
                status = "Optimal"
            elif "Status: FeasibleFound" in log_text or objective is not None:
                status = "FeasibleFound"
            elif rc != 0:
                status = "Failed"
            else:
                status = "Unknown"

        if cached is None:
            cache_file.write_text(
                json.dumps({
                    "arm": arm_name, "instance": name, "repeat": rep, "settings_mode": settings_mode,
                    "gpu_id": gpu_id, "cpu_slice": cpu_slice, "returncode": rc, "wall_seconds": wall_s,
                    "gpu_clean_after": clean_after, "status": status, "objective": objective,
                    "dual_bound": dual_bound, "solve_time": solve_time,
                    "incumbent_source": diag.get("final_incumbent_source"),
                }, indent=2),
                encoding="utf-8",
            )

        return RunRecord(
            arm=arm_name,
            instance=name,
            repeat=rep,
            problem_type=inst.get("problem_type", "MILP"),
            instance_split=(split_map or {}).get(name, "dev"),
            instance_class=instance_class,
            settings_mode=settings_mode,
            status=status,
            sense=mdata.get("sense", "minimize"),
            objective=objective,
            dual_bound=dual_bound,
            reference_objective=inst.get("reference_objective"),
            solve_time=solve_time,
            total_time=mdata.get("total_time", solve_time),
            time_limit=time_limit,
            time_to_first_feasible=incumbents[0][0] if incumbents else diag.get("time_to_first_feasible_log"),
            time_to_best=mdata.get("time_to_best"),
            incumbents=incumbents,
            incumbent_source=diag.get("final_incumbent_source"),
            diagnostics={**diag, "gpu_id": gpu_id, "gpu_clean_after": clean_after},
            seed=rep,
        )

    def run_arm(
        self,
        arm_name: str,
        components: list[Component],
        enabled_ids: set[str],
        instances: list[dict[str, Any]],
        time_limit: float,
        repeats: int,
        settings_mode: str = "claimed",
        mode_overrides: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
        split_map: dict[str, str] | None = None,
        instance_class: str = "default",
    ) -> list[RunRecord]:
        arm_env = build_arm_env(components, enabled_ids, mode_overrides)
        arm_env["CUOPT_ABL_SETTINGS_MODE"] = settings_mode
        if extra_env:
            arm_env.update(extra_env)

        gpu_pool: queue.Queue[int] = queue.Queue()
        for g in self.gpus:
            gpu_pool.put(g)

        tasks = [(rep, inst) for rep in range(1, repeats + 1) for inst in instances]
        if len(self.gpus) <= 1:
            return [
                self._run_single(
                    arm_name, inst, rep, time_limit, settings_mode, arm_env, split_map, instance_class, gpu_pool
                )
                for rep, inst in tasks
            ]

        with ThreadPoolExecutor(max_workers=len(self.gpus)) as ex:
            futures = [
                ex.submit(
                    self._run_single,
                    arm_name,
                    inst,
                    rep,
                    time_limit,
                    settings_mode,
                    arm_env,
                    split_map,
                    instance_class,
                    gpu_pool,
                )
                for rep, inst in tasks
            ]
            return [f.result() for f in futures]


class SlurmBackend(ExecutionBackend):
    """Generates SLURM sbatch job arrays (e.g., 4x L40s nodes, 5 min, 3 repeats) and ingests results."""

    def __init__(
        self,
        driver_script: Path,
        instances_dir: Path,
        output_root: Path,
        partition: str = "gpu",
        gres: str = "gpu:l40s:1",
        cpus_per_task: int = 24,
        nodes: int = 4,
    ) -> None:
        self.driver_script = driver_script
        self.instances_dir = instances_dir
        self.output_root = output_root
        self.partition = partition
        self.gres = gres
        self.cpus_per_task = cpus_per_task
        self.nodes = nodes

    def emit_slurm_script(
        self,
        arm_name: str,
        components: list[Component],
        enabled_ids: set[str],
        instances: list[dict[str, Any]],
        time_limit: float,
        repeats: int,
        settings_mode: str = "claimed",
        mode_overrides: dict[str, str] | None = None,
    ) -> Path:
        arm_dir = self.output_root / "slurm_scripts"
        arm_dir.mkdir(parents=True, exist_ok=True)
        arm_env = build_arm_env(components, enabled_ids, mode_overrides)
        arm_env["CUOPT_ABL_SETTINGS_MODE"] = settings_mode

        tasks = [(rep, inst["name"]) for rep in range(1, repeats + 1) for inst in instances]
        manifest_file = arm_dir / f"{arm_name}_{settings_mode}_tasks.tsv"
        manifest_file.write_text(
            "\n".join(f"{rep}\t{name}" for rep, name in tasks) + "\n", encoding="utf-8"
        )
        exports = "\n".join(f"export {k}={v}" for k, v in sorted(arm_env.items()))
        script_path = arm_dir / f"submit_{arm_name}_{settings_mode}.sbatch"
        wall_minutes = int(time_limit // 60) + 5
        script_path.write_text(
            f"""#!/usr/bin/env bash
#SBATCH --job-name=abl_{arm_name}
#SBATCH --partition={self.partition}
#SBATCH --gres={self.gres}
#SBATCH --cpus-per-task={self.cpus_per_task}
#SBATCH --time=00:{wall_minutes:02d}:00
#SBATCH --array=1-{len(tasks)}%{self.nodes}
#SBATCH --output={self.output_root}/slurm_logs/{arm_name}_%A_%a.out

set -euo pipefail
{exports}

LINE=$(sed -n "${{SLURM_ARRAY_TASK_ID}}p" "{manifest_file}")
REP=$(echo "$LINE" | cut -f1)
INST=$(echo "$LINE" | cut -f2)
OUT_DIR="{self.output_root}/{arm_name}/{settings_mode}/run-${{REP}}/${{INST}}"
mkdir -p "$OUT_DIR"

python3 -u "{self.driver_script}" \\
  --instance-path "{self.instances_dir}/${{INST}}.mps" \\
  --output-dir "$OUT_DIR" \\
  --time-limit {time_limit} \\
  --num-cpu-threads {self.cpus_per_task} \\
  > "$OUT_DIR/solver.log" 2>&1
""",
            encoding="utf-8",
        )
        script_path.chmod(0o755)
        return script_path

    def run_arm(
        self,
        arm_name: str,
        components: list[Component],
        enabled_ids: set[str],
        instances: list[dict[str, Any]],
        time_limit: float,
        repeats: int,
        settings_mode: str = "claimed",
        mode_overrides: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
        split_map: dict[str, str] | None = None,
        instance_class: str = "default",
    ) -> list[RunRecord]:
        script = self.emit_slurm_script(
            arm_name, components, enabled_ids, instances, time_limit, repeats, settings_mode, mode_overrides
        )
        # If results already exist on disk, parse them; otherwise emit scripts cleanly
        records: list[RunRecord] = []
        for rep in range(1, repeats + 1):
            for inst in instances:
                name = inst["name"]
                case_dir = self.output_root / arm_name / settings_mode / f"run-{rep}" / name
                metrics_file = case_dir / "metrics.json"
                if not metrics_file.exists():
                    continue
                mdata = json.loads(metrics_file.read_text(encoding="utf-8"))
                diag = parse_solver_log(case_dir / "solver.log")
                incumbents = parse_incumbents_csv(case_dir / "incumbents.csv")
                records.append(
                    RunRecord(
                        arm=arm_name,
                        instance=name,
                        repeat=rep,
                        problem_type=inst.get("problem_type", "MILP"),
                        instance_split=(split_map or {}).get(name, "dev"),
                        instance_class=instance_class,
                        settings_mode=settings_mode,
                        status=mdata.get("status", "FeasibleFound"),
                        objective=mdata.get("objective_value"),
                        dual_bound=mdata.get("dual_bound", diag.get("logged_best_bound")),
                        reference_objective=inst.get("reference_objective"),
                        solve_time=mdata.get("solving_time"),
                        total_time=mdata.get("total_time"),
                        time_limit=time_limit,
                        time_to_best=mdata.get("time_to_best"),
                        incumbents=incumbents,
                        incumbent_source=diag.get("final_incumbent_source"),
                        diagnostics=diag,
                        seed=rep,
                    )
                )
        if not records:
            raise RuntimeError(
                f"SLURM script generated at {script}, but no completed output logs found yet under "
                f"{self.output_root / arm_name / settings_mode}. Submit with `sbatch {script}` and re-run analysis."
            )
        return records


class ReplayBackend(ExecutionBackend):
    """Deterministic offline replay backend backed by recorded multi-arm benchmark JSON data.

    Allows running and validating the entire ablation, regression, classification, and review
    pipeline on CPU-only machines without needing live GPUs or proprietary MPS files.
    """

    def __init__(self, replay_data_path: Path) -> None:
        self.replay_data_path = replay_data_path
        self.data = json.loads(replay_data_path.read_text(encoding="utf-8"))
        self.arms: dict[str, Any] = self.data.get("arms", {})
        self.references: dict[str, float] = self.data.get("references", {})
        self.control_arms: dict[str, Any] = self.data.get("control_arms", {})
        self.sensitivity: dict[str, Any] = self.data.get("sensitivity", {})
        self.run_count = 0

    def _resolve_arm_key(
        self,
        arm_name: str,
        enabled_ids: set[str],
        mode_overrides: dict[str, str] | None = None,
    ) -> str:
        # Direct match by explicit arm name first
        if arm_name in self.arms:
            return arm_name
        # Map enabled component sets to known replay arms for path / LOO combinations
        if not enabled_ids:
            return "base"
        modes = mode_overrides or {}
        if enabled_ids == {"graph_lns"}:
            return "graph-lns"
        if enabled_ids == {"guided_rins"}:
            return "guided-rins-replace" if modes.get("guided_rins") == "replace" else "guided-rins-add"
        if "graph_lns" in enabled_ids and "guided_rins" in enabled_ids:
            # All or top-2 combination
            return "all" if len(enabled_ids) >= 5 else "graph-lns+guided-rins-add"
        if "graph_lns" in enabled_ids:
            return "graph-lns"
        if "guided_rins" in enabled_ids:
            return "guided-rins-add"
        # Single component lookup by normalized name
        if len(enabled_ids) == 1:
            cid = next(iter(enabled_ids))
            dashed = cid.replace("_", "-")
            if dashed in self.arms:
                return dashed
            if cid in self.arms:
                return cid
        # Fallback: pick strongest included single arm or base
        for candidate in ("all", "graph-lns", "guided-rins-add"):
            if candidate in self.arms and candidate.replace("-", "_") in enabled_ids:
                return candidate
        return "base"

    def run_arm(
        self,
        arm_name: str,
        components: list[Component],
        enabled_ids: set[str],
        instances: list[dict[str, Any]],
        time_limit: float,
        repeats: int,
        settings_mode: str = "claimed",
        mode_overrides: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
        split_map: dict[str, str] | None = None,
        instance_class: str = "default",
    ) -> list[RunRecord]:
        self.run_count += 1
        is_control = instance_class not in ("default", "target", "openai_scheduling")
        source_map = self.control_arms if is_control else self.arms

        if is_control:
            key = arm_name if arm_name in source_map else ("all" if len(enabled_ids) > 1 else (next(iter(enabled_ids)).replace("_", "-") if enabled_ids else "base"))
            if key not in source_map:
                key = "all" if enabled_ids else "base"
        else:
            key = self._resolve_arm_key(arm_name, enabled_ids, mode_overrides)

        arm_payload = source_map[key]
        # Optional default-settings degradation check if recorded
        mode_offset = 0.0
        if settings_mode == "default" and "default_settings_delta" in arm_payload:
            mode_offset = float(arm_payload["default_settings_delta"])

        records: list[RunRecord] = []
        for inst in instances:
            name = inst["name"]
            inst_data = arm_payload.get("instances", {}).get(name)
            if inst_data is None:
                continue
            ref_obj = inst.get("reference_objective", self.references.get(name, 100.0))
            gaps = inst_data["gaps_pct"][:repeats]
            sources = inst_data.get("incumbent_sources", ["submip"] * len(gaps))
            solve_times = inst_data.get("solve_times", [time_limit] * len(gaps))
            statuses = inst_data.get("statuses", ["FeasibleFound"] * len(gaps))

            for rep_idx, gap_pct in enumerate(gaps, start=1):
                eff_gap = (gap_pct / 100.0) + mode_offset
                obj = ref_obj * (1.0 + eff_gap)
                st = solve_times[rep_idx - 1] if rep_idx - 1 < len(solve_times) else time_limit
                status = statuses[rep_idx - 1] if rep_idx - 1 < len(statuses) else "FeasibleFound"
                src = sources[rep_idx - 1] if rep_idx - 1 < len(sources) else "submip"
                records.append(
                    RunRecord(
                        arm=arm_name,
                        instance=name,
                        repeat=rep_idx,
                        problem_type=inst.get("problem_type", "MILP"),
                        instance_split=(split_map or {}).get(name, "dev"),
                        instance_class=instance_class,
                        settings_mode=settings_mode,
                        status=status,
                        sense="minimize",
                        objective=obj,
                        dual_bound=ref_obj * 0.992,
                        reference_objective=ref_obj,
                        solve_time=st,
                        total_time=st + 1.5,
                        time_limit=time_limit,
                        time_to_first_feasible=min(4.0, st * 0.05),
                        time_to_best=st * 0.85,
                        max_rows_violation=1e-10,
                        max_bounds_violation=0.0,
                        max_integrality_violation=1e-10,
                        objective_error=1e-9,
                        incumbent_source=src,
                        seed=rep_idx,
                    )
                )
        return records
