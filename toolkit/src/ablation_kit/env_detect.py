"""Environment, GPU hygiene, cuOpt repo, and build auto-detection (Step 1 / doctor)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _run_cmd(cmd: list[str], timeout: int = 10) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return p.returncode, p.stdout, p.stderr
    except Exception as exc:
        return 1, "", str(exc)


def detect_gpus() -> dict[str, Any]:
    """Classify local NVIDIA GPUs via nvidia-smi into idle exclusive vs busy."""
    if not shutil.which("nvidia-smi"):
        return {"nvidia_smi_available": False, "gpus": [], "idle_exclusive_gpu_ids": [], "busy_gpu_ids": []}

    rc, out, err = _run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0:
        return {
            "nvidia_smi_available": True,
            "error": err.strip() or f"nvidia-smi exited {rc}",
            "gpus": [],
            "idle_exclusive_gpu_ids": [],
            "busy_gpu_ids": [],
        }

    apps_by_bus: dict[str, list[dict[str, Any]]] = {}
    rc_a, out_a, _ = _run_cmd([
        "nvidia-smi",
        "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ])
    if rc_a == 0:
        for line in out_a.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 4 and p[0]:
                apps_by_bus.setdefault(p[0], []).append({
                    "pid": int(p[1]) if p[1].isdigit() else p[1],
                    "process": p[2],
                    "used_mib": int(p[3]) if p[3].isdigit() else 0,
                })

    gpus, idle_ids, busy_ids = [], [], []
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 6:
            continue
        idx, name, bus = int(p[0]), p[1], p[2]
        mem_used = int(float(p[3])) if p[3].replace(".", "", 1).isdigit() else 0
        mem_total = int(float(p[4])) if p[4].replace(".", "", 1).isdigit() else 0
        util = int(float(p[5])) if p[5].replace(".", "", 1).isdigit() else 0
        apps = apps_by_bus.get(bus, [])
        is_idle = not apps and mem_used <= 16
        gpus.append({
            "index": idx, "name": name, "bus_id": bus,
            "memory_used_mib": mem_used, "memory_total_mib": mem_total,
            "utilization_pct": util, "compute_apps": apps, "idle_exclusive": is_idle,
        })
        (idle_ids if is_idle else busy_ids).append(idx)

    return {
        "nvidia_smi_available": True,
        "gpus": gpus,
        "idle_exclusive_gpu_ids": idle_ids,
        "busy_gpu_ids": busy_ids,
    }


def detect_cuopt_repo(explicit: Path | None = None, cwd: Path | None = None) -> Path | None:
    """Locate a local cuOpt git repo from explicit path, $CUOPT_REPO, cwd, or cache."""
    base = cwd or Path.cwd()
    candidates = [p for p in (explicit, Path(os.environ["CUOPT_REPO"]) if os.environ.get("CUOPT_REPO") else None) if p]
    candidates += [base, base / "cuopt", Path.home() / "cuopt", Path.home() / ".cache/cuopt-ablation/cuopt-src"]
    for cand in candidates:
        try:
            r = cand.resolve()
        except Exception:
            continue
        if (r / ".git").exists() and (r / "cpp/include/cuopt").exists():
            return r
    return None


def detect_cuopt_builds(cuopt_repo: Path | None = None) -> list[dict[str, str]]:
    """Scan common build directories and PATH for pre-built cuopt_cli binaries."""
    roots: list[Path] = []
    if cuopt_repo:
        roots += [cuopt_repo / "cpp/build", cuopt_repo / "build"]
    raid_user = Path("/raid") / os.environ.get("USER", "")
    if os.environ.get("USER") and raid_user.is_dir():
        roots += sorted(c for c in raid_user.iterdir() if c.is_dir() and "build" in c.name.lower())
    cache_builds = Path.home() / ".cache/cuopt-ablation/builds"
    if cache_builds.is_dir():
        roots += sorted(p for p in cache_builds.iterdir() if p.is_dir())

    found, seen = [], set()
    for root in roots:
        for rel in ("cuopt_cli", "bin/cuopt_cli", "cpp/build/cuopt_cli"):
            cand = root / rel
            if cand.is_file() and os.access(cand, os.X_OK):
                res = cand.resolve()
                if res not in seen:
                    seen.add(res)
                    found.append({"build_dir": str(root.resolve()), "cuopt_cli": str(res)})

    cli_bin = shutil.which("cuopt_cli")
    if cli_bin and Path(cli_bin).resolve() not in seen:
        res = Path(cli_bin).resolve()
        found.append({"build_dir": str(res.parent), "cuopt_cli": str(res)})
    return found


def detect_environment(cuopt_repo: Path | None = None, cwd: Path | None = None) -> dict[str, Any]:
    """Run full Step 1 environment discovery (`ablation-kit doctor`)."""
    repo = detect_cuopt_repo(explicit=cuopt_repo, cwd=cwd)
    gpu_info = detect_gpus()
    cpu_count = os.cpu_count() or 1
    n_idle = len(gpu_info["idle_exclusive_gpu_ids"])
    threads = max(4, min(24, cpu_count // max(1, n_idle))) if n_idle else max(4, min(16, cpu_count))
    return {
        "cuopt_repo": str(repo) if repo else None,
        "detected_builds": detect_cuopt_builds(repo),
        "cpu_count": cpu_count,
        "recommended_threads_per_gpu": threads,
        "gpus": gpu_info,
        "tools": {t: shutil.which(t) is not None for t in ("git", "gh", "cmake", "ninja", "taskset")},
    }
