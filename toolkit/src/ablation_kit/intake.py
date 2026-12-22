"""Step 1: Multi-source intake, minimal validation, and run_spec.yaml materialization."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from ablation_kit.env_detect import detect_environment

REQUIRED_STATIC_FILES = ["code/patch.diff", "code/base_commit.txt"]
REQUIRED_LIVE_FILES = REQUIRED_STATIC_FILES + [
    "instances/instance_links.yaml",
    "ablation_config/ablation_config.yaml",
    "ablation_config/ablation_instances.yaml",
]
REQUIRED_INPUT_FILES = REQUIRED_LIVE_FILES + [
    "code/solver_config.yaml",
    "results/results.json",
    "results/claims.yaml",
    "results/run_environment.yaml",
]
INSTANCE_EXTS = (".mps", ".mps.gz", ".lp", ".lp.gz")
CPP_EXTS = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".hpp", ".hh", ".h"}


def _git(repo: Path, *args: str, text: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=text, check=False)


def _write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256sums(handoff_dir: Path) -> dict[str, Any]:
    sums_file = handoff_dir / "SHA256SUMS"
    if not sums_file.exists():
        return {"present": False, "checked": 0, "failed": []}
    checked, failed = 0, []
    for raw in sums_file.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split(None, 1)
        if len(parts) != 2:
            continue
        expected, rel = parts[0], parts[1].lstrip("*").strip()
        target = handoff_dir / rel
        if not target.exists():
            failed.append({"file": rel, "reason": "missing"})
            continue
        actual = sha256_file(target)
        checked += 1
        if actual != expected:
            failed.append({"file": rel, "reason": f"mismatch ({actual[:12]} != {expected[:12]})"})
    return {"present": True, "checked": checked, "failed": failed}


def extract_solver_config_from_solve_py(solve_py: Path) -> dict[str, Any]:
    """Parse solve.py AST for SolverSettings.set_parameter() calls."""
    tree = ast.parse(solve_py.read_text(encoding="utf-8"))
    settings: dict[str, Any] = {}
    dynamic: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_parameter"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            key, val = node.args[0].value, node.args[1]
            if isinstance(val, ast.Constant):
                settings[key] = val.value
            else:
                dynamic.add(key)
    return {"solver": "cuopt", "driver": solve_py.name, "settings": settings, "dynamic_settings": sorted(dynamic)}


def _extract_handoff_dir(source: Path, extract_root: Path | None = None) -> Path:
    if source.is_dir():
        return source
    if source.is_file() and source.name.endswith((".tar.gz", ".tgz")):
        dst = extract_root or Path(tempfile.mkdtemp(prefix="ablate_handoff_"))
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(source, "r:gz") as tf:
            tf.extractall(path=dst, filter="data")
        subdirs = [p for p in dst.iterdir() if p.is_dir()]
        return subdirs[0] if len(subdirs) == 1 else dst
    raise FileNotFoundError(f"Handoff source not found: {source}")


def validate_input_directory(input_dir: Path, mode: str = "auto") -> dict[str, Any]:
    """Verify required files exist for static (2), live (5), or handoff (9) mode."""
    resolved = mode
    if resolved == "auto":
        spec_mode = None
        for sp in (input_dir / "run_spec.yaml", input_dir.parent / "run_spec.yaml"):
            if sp.exists():
                spec_mode = (yaml.safe_load(sp.read_text(encoding="utf-8")) or {}).get("mode")
                break
        if spec_mode in ("static", "live", "handoff"):
            resolved = spec_mode
        elif (input_dir / "results/results.json").exists():
            resolved = "handoff"
        elif (input_dir / "instances/instance_links.yaml").exists():
            resolved = "live"
        else:
            resolved = "static"

    schema = {"static": REQUIRED_STATIC_FILES, "live": REQUIRED_LIVE_FILES, "handoff": REQUIRED_INPUT_FILES}.get(resolved)
    if schema is None:
        raise ValueError(f"Unknown validation mode: {resolved}")

    missing = [rel for rel in schema if not (input_dir / rel).exists()]
    optional = [
        rel for rel in (
            "code/solver_config.yaml", "code/solve.py", "code/change_history.md",
            "results/results.json", "results/claims.yaml", "results/run_environment.yaml",
            "instances/instance_details.md",
            "regression_config/regression_config.yaml", "regression_config/regression_instances.yaml",
        )
        if (input_dir / rel).exists()
    ]
    return {"valid": not missing, "mode": resolved, "missing_required": missing, "optional_present": optional}


def _parse_patch_headers(patch_text: str) -> tuple[list[tuple[str | None, str | None]], list[str]]:
    files, old_blobs, cur_old = [], [], None
    for line in patch_text.splitlines():
        if line.startswith("index "):
            m = re.match(r"^index\s+([0-9a-fA-F]{7,40})\.\.([0-9a-fA-F]{7,40})", line)
            if m and set(m.group(1)) != {"0"}:
                old_blobs.append(m.group(1))
        elif line.startswith("--- "):
            raw = line[4:].split("\t", 1)[0].strip()
            cur_old = None if raw == "/dev/null" else raw.removeprefix("a/")
        elif line.startswith("+++ "):
            raw = line[4:].split("\t", 1)[0].strip()
            cur_new = None if raw == "/dev/null" else raw.removeprefix("b/")
            files.append((cur_old, cur_new))
            cur_old = None
    return files, old_blobs


def detect_patch_layers(patch_text: str) -> dict[str, Any]:
    """Classify touched files into cpp_cuda, python, server, or other."""
    pairs, _ = _parse_patch_headers(patch_text)
    paths = sorted({p for pair in pairs for p in pair if p})
    by_layer: dict[str, list[str]] = {"cpp_cuda": [], "python": [], "server": [], "other": []}
    for rel in paths:
        low, suf = rel.lower(), Path(rel).suffix.lower()
        is_cpp = suf in CPP_EXTS or low.endswith("cmakelists.txt") or low.startswith("cpp/")
        if "cuopt_server" in low or "/server/" in low or "/grpc/" in low:
            by_layer["server"].append(rel)
            if is_cpp:
                by_layer["cpp_cuda"].append(rel)
        elif is_cpp:
            by_layer["cpp_cuda"].append(rel)
        elif suf == ".py" or low.startswith("python/"):
            by_layer["python"].append(rel)
        else:
            by_layer["other"].append(rel)
    return {
        "total_files": len(paths),
        "layers": [k for k, v in by_layer.items() if v],
        "requires_cpp_build": bool(by_layer["cpp_cuda"]),
        "files_by_layer": by_layer,
    }


def _git_rev_parse(repo: Path, ref: str) -> str | None:
    p = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    return p.stdout.strip() if p.returncode == 0 else None


def check_patch_applies_to_ref(patch_text: str, cuopt_repo: Path, git_ref: str) -> tuple[bool, str]:
    """Verify `git apply --check` against a commit ref without mutating the working tree."""
    sha = _git_rev_parse(cuopt_repo, git_ref)
    if not sha:
        return False, f"Git ref not found: {git_ref}"
    pairs, _ = _parse_patch_headers(patch_text)
    if not pairs:
        return False, "Patch contains no unified diff headers (--- / +++)."
    with tempfile.TemporaryDirectory(prefix="ablate_check_") as tmp:
        tmp_dir = Path(tmp)
        for old_rel, _ in pairs:
            if not old_rel:
                continue
            p = _git(cuopt_repo, "show", f"{sha}:{old_rel}", text=False)
            if p.returncode != 0:
                return False, f"File {old_rel} missing at {git_ref} ({sha[:12]})"
            dst = tmp_dir / old_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.stdout)
        pf = tmp_dir / "_cand.patch"
        pf.write_text(patch_text, encoding="utf-8")
        chk = subprocess.run(["git", "apply", "--check", str(pf)], cwd=tmp_dir, capture_output=True, text=True)
        return (True, sha) if chk.returncode == 0 else (False, chk.stderr.strip() or "git apply --check failed")


def infer_base_commit(patch_text: str, cuopt_repo: Path | None, explicit_base: str | None = None) -> dict[str, Any]:
    """Find a base commit where `git apply --check` succeeds."""
    if not cuopt_repo or not (cuopt_repo / ".git").exists():
        return {"resolved": False, "commit": explicit_base, "ref": explicit_base, "tried": [], "error": "No valid cuOpt git repo found."}

    candidates = [explicit_base] if explicit_base else [r for r in ("HEAD", "origin/main", "main") if _git_rev_parse(cuopt_repo, r)]
    if not explicit_base:
        pairs, blobs = _parse_patch_headers(patch_text)
        first_old = next((old for old, _ in pairs if old), None)
        if blobs and first_old:
            log = _git(cuopt_repo, "log", "--all", "-n", "50", "--format=%H", "--", first_old)
            for sha in (s.strip() for s in log.stdout.splitlines() if s.strip()):
                ls = _git(cuopt_repo, "ls-tree", sha, "--", first_old)
                if ls.returncode == 0 and any(b in ls.stdout for b in blobs):
                    if sha not in candidates:
                        candidates.append(sha)
                    break

    tried = []
    for ref in candidates:
        ok, detail = check_patch_applies_to_ref(patch_text, cuopt_repo, ref)
        if ok:
            return {"resolved": True, "commit": detail, "ref": ref, "tried": tried, "error": None}
        tried.append({"ref": ref, "error": detail})
    msg = (
        f"Patch failed `git apply --check` on '{explicit_base}'"
        if explicit_base
        else "Patch did not apply cleanly; try `git fetch origin` if your cuopt clone is behind, or provide --base-commit / --cuopt-repo."
    )
    return {"resolved": False, "commit": None, "ref": None, "tried": tried, "error": msg}


def extract_code_source(
    *,
    patch_file: Path | None = None,
    pr: str | None = None,
    git_range: str | None = None,
    working_tree: bool = False,
    handoff: Path | None = None,
    cuopt_repo: Path | None = None,
    explicit_base: str | None = None,
) -> dict[str, Any]:
    """Normalize any of the 5 user code inputs into (patch_text, base_info, metadata)."""
    active = [k for k, v in (("patch_file", patch_file), ("pr", pr), ("git_range", git_range), ("working_tree", working_tree), ("handoff", handoff)) if v]
    if len(active) != 1:
        raise ValueError(f"Provide exactly one code source; got {active}.")
    kind = active[0]
    has_repo = bool(cuopt_repo and (cuopt_repo / ".git").exists())

    if kind == "patch_file":
        assert patch_file is not None
        text = patch_file.read_text(encoding="utf-8")
        return {
            "source_kind": kind, "source_ref": str(patch_file.resolve()), "patch_text": text,
            "base_info": infer_base_commit(text, cuopt_repo, explicit_base),
            "variant_id": patch_file.stem, "variant_title": patch_file.name, "solve_py": None, "handoff_dir": None,
        }

    if kind == "working_tree":
        if not has_repo:
            raise ValueError("--working-tree requires a valid cuOpt git repo.")
        assert cuopt_repo is not None
        diff = _git(cuopt_repo, "diff", "HEAD")
        if diff.returncode != 0 or not diff.stdout.strip():
            raise ValueError("No uncommitted tracked changes (`git diff HEAD` is empty).")
        sha = _git_rev_parse(cuopt_repo, "HEAD")
        return {
            "source_kind": kind, "source_ref": f"{cuopt_repo}@HEAD(dirty)", "patch_text": diff.stdout,
            "base_info": {"resolved": bool(sha), "commit": sha, "ref": "HEAD", "tried": [], "error": None},
            "variant_id": "working_tree", "variant_title": "Uncommitted working-tree diff", "solve_py": None, "handoff_dir": None,
        }

    if kind == "git_range":
        assert git_range is not None
        if not has_repo:
            raise ValueError("--git-range requires a valid cuOpt git repo.")
        assert cuopt_repo is not None
        if "..." in git_range:
            left, right = git_range.split("...", 1)
            mb = _git(cuopt_repo, "merge-base", left, right)
            base_ref = mb.stdout.strip() if mb.returncode == 0 else left
            spec = f"{base_ref}..{right}"
        elif ".." in git_range:
            base_ref, right = git_range.split("..", 1)
            spec = git_range
        else:
            base_ref, right, spec = f"{git_range}^", git_range, f"{git_range}^..{git_range}"
        diff = _git(cuopt_repo, "diff", spec)
        if diff.returncode != 0 or not diff.stdout.strip():
            raise ValueError(f"Empty or invalid git diff for '{git_range}': {diff.stderr.strip()}")
        sha = _git_rev_parse(cuopt_repo, explicit_base or base_ref)
        return {
            "source_kind": kind, "source_ref": git_range, "patch_text": diff.stdout,
            "base_info": {"resolved": bool(sha), "commit": sha, "ref": base_ref, "tried": [], "error": None},
            "variant_id": re.sub(r"[^a-zA-Z0-9_.-]+", "_", right.strip() or "git_range"),
            "variant_title": f"Git range {git_range}", "solve_py": None, "handoff_dir": None,
        }

    if kind == "pr":
        assert pr is not None
        if not shutil.which("gh"):
            raise RuntimeError("`gh` CLI required for --pr; install/auth gh or pass --patch.")
        cwd = str(cuopt_repo) if has_repo else None
        mp = subprocess.run(["gh", "pr", "view", pr, "--json", "number,title,url,baseRefOid,baseRefName"], cwd=cwd, capture_output=True, text=True)
        dp = subprocess.run(["gh", "pr", "diff", pr], cwd=cwd, capture_output=True, text=True)
        if mp.returncode != 0 or dp.returncode != 0 or not dp.stdout.strip():
            raise RuntimeError(f"gh pr fetch failed: {(mp.stderr or dp.stderr).strip()}")
        meta = json.loads(mp.stdout)
        base_sha = explicit_base or meta.get("baseRefOid")
        base_info = infer_base_commit(dp.stdout, cuopt_repo, base_sha) if has_repo else {"resolved": bool(base_sha), "commit": base_sha, "ref": meta.get("baseRefName"), "tried": [], "error": None}
        return {
            "source_kind": kind, "source_ref": meta.get("url") or pr, "patch_text": dp.stdout, "base_info": base_info,
            "variant_id": f"pr_{meta.get('number', 'unknown')}", "variant_title": meta.get("title", f"PR {pr}"),
            "solve_py": None, "handoff_dir": None,
        }

    assert handoff is not None
    hdir = _extract_handoff_dir(handoff)
    patches = sorted(hdir.glob("*.patch")) + sorted(hdir.glob("*.diff"))
    if not patches:
        raise FileNotFoundError(f"No .patch or .diff found in {hdir}")
    text = patches[0].read_text(encoding="utf-8")
    vpath = hdir / "benchmark/variant.json"
    vmeta = json.loads(vpath.read_text(encoding="utf-8")) if vpath.exists() else {}
    base_sha = explicit_base or vmeta.get("vanilla_commit")
    base_info = infer_base_commit(text, cuopt_repo, base_sha) if has_repo else {"resolved": bool(base_sha), "commit": base_sha, "ref": base_sha, "tried": [], "error": None}
    solve_py = hdir / "solve.py"
    return {
        "source_kind": "handoff", "source_ref": str(handoff.resolve()), "patch_text": text, "base_info": base_info,
        "variant_id": vmeta.get("variant", {}).get("id", hdir.name),
        "variant_title": vmeta.get("variant", {}).get("title", hdir.name),
        "solve_py": solve_py if solve_py.exists() else None, "handoff_dir": hdir,
    }


def load_reference_objectives(path: Path | None) -> dict[str, float]:
    if not path:
        return {}
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        table = raw.get("references", raw) if isinstance(raw, dict) else {}
        return {str(k): float(v["objective"] if isinstance(v, dict) else v) for k, v in table.items() if isinstance(v, (int, float)) or (isinstance(v, dict) and "objective" in v)}
    refs: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("instance") or row.get("name") or "").strip()
            val = (row.get("objective") or row.get("reference_objective") or row.get("ref") or "").strip()
            if name and val:
                refs[name] = float(val)
    return refs


def discover_instances(source: str | Path | None, references_path: Path | None = None, presets: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Discover .mps/.mps.gz/.lp/.lp.gz instances from a dir, .txt/.yaml manifest, or named preset."""
    if source is None:
        return {"source": None, "instances": [], "missing_paths": [], "has_references": False}
    refs = load_reference_objectives(references_path)
    src_str = str(source)

    if presets and src_str in presets:
        raw_paths = [Path(p) for p in presets[src_str]]
    else:
        sp = Path(source)
        if sp.is_dir():
            raw_paths = sorted(p for p in sp.iterdir() if p.is_file() and p.name.endswith(INSTANCE_EXTS))
        elif sp.is_file() and sp.suffix.lower() in (".yaml", ".yml"):
            data = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}
            items = data.get("instances", data) if isinstance(data, dict) else data
            raw_paths = []
            for item in items:
                if isinstance(item, str):
                    raw_paths.append(Path(item))
                elif isinstance(item, dict) and (item.get("path") or item.get("url")):
                    raw_paths.append(Path(item.get("path") or item.get("url")))
                    if item.get("name") and item.get("reference_objective") is not None:
                        refs.setdefault(str(item["name"]), float(item["reference_objective"]))
        elif sp.is_file():
            raw_paths = [Path(l.strip()) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]
        else:
            return {"source": src_str, "instances": [], "missing_paths": [src_str], "has_references": False}

    entries, missing = [], []
    for p in raw_paths:
        if not p.is_file():
            missing.append(str(p))
            continue
        name = next((p.name[:-len(ext)] for ext in INSTANCE_EXTS if p.name.endswith(ext)), p.stem)
        entry: dict[str, Any] = {"name": name, "path": str(p.resolve()), "format": "lp" if p.name.endswith((".lp", ".lp.gz")) else "mps"}
        if name in refs:
            entry["reference_objective"] = refs[name]
        entries.append(entry)
    return {"source": src_str, "instances": entries, "missing_paths": missing, "has_references": any("reference_objective" in e for e in entries)}


def init_run_spec(
    *,
    output_dir: Path,
    patch_file: Path | None = None,
    pr: str | None = None,
    git_range: str | None = None,
    working_tree: bool = False,
    handoff: Path | None = None,
    cuopt_repo: Path | None = None,
    explicit_base: str | None = None,
    mode: str = "auto",
    instances_source: str | Path | None = None,
    references_path: Path | None = None,
    controls_source: str | Path | None = None,
    time_limit_seconds: int = 300,
    repeats: int = 2,
    metric: str | None = None,
    solver_flags: list[str] | None = None,
    autonomy: str = "pause_at_triage",
) -> dict[str, Any]:
    """Step 1 Walk-Away Setup: materialize run_spec.yaml + minimal ablation-input/."""
    env = detect_environment(cuopt_repo=cuopt_repo)
    repo = Path(env["cuopt_repo"]) if env["cuopt_repo"] else None
    code = extract_code_source(
        patch_file=patch_file, pr=pr, git_range=git_range, working_tree=working_tree,
        handoff=handoff, cuopt_repo=repo, explicit_base=explicit_base,
    )
    layers = detect_patch_layers(code["patch_text"])
    inst = discover_instances(instances_source, references_path=references_path)
    ctrl = discover_instances(controls_source) if controls_source else {"source": None, "instances": [], "missing_paths": []}

    resolved_mode = ("live" if inst["instances"] else "static") if mode == "auto" else mode
    resolved_metric = metric or ("primal_gap_to_reference" if inst["has_references"] else "primal_gap_to_base")
    idle_gpus = env["gpus"]["idle_exclusive_gpu_ids"]

    blockers = []
    if not code["base_info"]["resolved"]:
        blockers.append(f"base_commit: {code['base_info']['error']}")
    if resolved_mode == "live":
        if not inst["instances"]:
            blockers.append("instances: live mode requires at least 1 readable .mps/.lp instance")
        if inst["missing_paths"]:
            blockers.append(f"instances: unreadable paths {inst['missing_paths']}")
        if not idle_gpus:
            blockers.append("gpus: no idle exclusive GPUs detected")

    out = output_dir.resolve()
    in_dir = out / "ablation-input"
    (in_dir / "code").mkdir(parents=True, exist_ok=True)
    patch_dst = in_dir / "code/patch.diff"
    patch_dst.write_text(code["patch_text"], encoding="utf-8")

    base_sha = code["base_info"].get("commit") or "UNKNOWN"
    (in_dir / "code/base_commit.txt").write_text(
        f"repo: https://github.com/NVIDIA/cuopt.git\ncommit: {base_sha}\nvariant_id: {code['variant_id']}\nvariant_title: {code['variant_title']}\n",
        encoding="utf-8",
    )
    scfg: dict[str, Any] = {"solver": "cuopt", "settings": {}, "cli_flags": solver_flags or []}
    if code.get("solve_py"):
        shutil.copy2(code["solve_py"], in_dir / "code/solve.py")
        scfg = {**extract_solver_config_from_solve_py(code["solve_py"]), "cli_flags": solver_flags or []}
    _write_yaml(in_dir / "code/solver_config.yaml", scfg)

    if resolved_mode == "live":
        _write_yaml(in_dir / "instances/instance_links.yaml", {"instances": inst["instances"]})
        _write_yaml(in_dir / "ablation_config/ablation_instances.yaml", {"dev": [e["name"] for e in inst["instances"]], "held_out": [], "locked_test": []})
        _write_yaml(in_dir / "ablation_config/ablation_config.yaml", {
            "goal": "upstream", "strategy": "two_stage",
            "primary_metric": {"name": resolved_metric, "aggregator": "mean", "direction": "minimize"},
            "time_limit_seconds": time_limit_seconds, "repeats": repeats, "noise_threshold": "auto",
        })

    strategy = (
        "none_static_only" if resolved_mode == "static"
        else "python_editable_overlay" if not layers["requires_cpp_build"]
        else "reuse_existing_build" if env["detected_builds"]
        else "isolated_worktree_minimal_cuopt_cli"
    )
    spec = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": resolved_mode, "autonomy": autonomy,
        "code": {
            "source_kind": code["source_kind"], "source_ref": code["source_ref"],
            "variant_id": code["variant_id"], "variant_title": code["variant_title"],
            "base_commit": base_sha, "base_verified": code["base_info"]["resolved"],
            "patch_path": str(patch_dst), "patch_sha256": sha256_file(patch_dst),
            "layers": layers["layers"], "requires_cpp_build": layers["requires_cpp_build"], "total_files": layers["total_files"],
        },
        "instances": {"source": inst["source"], "count": len(inst["instances"]), "has_references": inst["has_references"], "missing_paths": inst["missing_paths"]},
        "controls": {"source": ctrl["source"], "count": len(ctrl["instances"]), "missing_paths": ctrl["missing_paths"]},
        "run_config": {
            "metric": resolved_metric, "time_limit_seconds": time_limit_seconds, "repeats": repeats,
            "solver_flags": solver_flags or [], "threads_per_gpu": env["recommended_threads_per_gpu"], "gpus": idle_gpus,
        },
        "build": {"strategy": strategy, "cuopt_repo": env["cuopt_repo"], "detected_builds": env["detected_builds"]},
    }
    spec_path = out / "run_spec.yaml"
    _write_yaml(spec_path, spec)
    val = validate_input_directory(in_dir, mode=resolved_mode)
    return {
        "ready": not blockers and val["valid"], "mode": resolved_mode,
        "run_spec_path": str(spec_path), "input_dir": str(in_dir),
        "validation": val, "missing_tier_c": blockers,
        "proposed_defaults": {
            "mode": resolved_mode, "base_commit": base_sha, "layers": layers["layers"], "build_strategy": strategy,
            "metric": resolved_metric, "time_limit_seconds": time_limit_seconds, "repeats": repeats,
            "idle_exclusive_gpus": idle_gpus, "threads_per_gpu": env["recommended_threads_per_gpu"],
            "autonomy": autonomy, "instances_count": len(inst["instances"]), "controls_count": len(ctrl["instances"]),
        },
    }


def ingest_handoff(
    handoff_source: Path,
    output_input_dir: Path,
    ablation_config_override: Path | None = None,
    ablation_instances_override: Path | None = None,
    regression_config_override: Path | None = None,
    regression_instances_override: Path | None = None,
) -> dict[str, Any]:
    """Ingest a structured handoff bundle (.tar.gz or dir) into ablation-input/ (generic, no hardcoded claims)."""
    hdir = _extract_handoff_dir(handoff_source, output_input_dir.parent / "_extracted_handoff")
    integrity = verify_sha256sums(hdir)
    if integrity["failed"]:
        raise RuntimeError(f"Handoff SHA256SUMS verification failed: {integrity['failed']}")

    patches = sorted(hdir.glob("*.patch")) + sorted(hdir.glob("*.diff"))
    if not patches:
        raise FileNotFoundError(f"No .patch or .diff found in {hdir}")
    patch_file = patches[0]
    vmeta = json.loads((hdir / "benchmark/variant.json").read_text(encoding="utf-8")) if (hdir / "benchmark/variant.json").exists() else {}
    rdata = json.loads((hdir / "results/results.json").read_text(encoding="utf-8")) if (hdir / "results/results.json").exists() else {}
    solve_py = hdir / "solve.py"
    scfg = extract_solver_config_from_solve_py(solve_py) if solve_py.exists() else {"solver": "cuopt", "settings": {}}

    for sub in ("code", "results", "instances", "ablation_config", "regression_config"):
        (output_input_dir / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(patch_file, output_input_dir / "code/patch.diff")
    if solve_py.exists():
        shutil.copy2(solve_py, output_input_dir / "code/solve.py")

    commit = vmeta.get("vanilla_commit", rdata.get("vanilla_commit", "UNKNOWN"))
    (output_input_dir / "code/base_commit.txt").write_text(
        f"repo: https://github.com/NVIDIA/cuopt.git\ncommit: {commit}\n"
        f"variant_id: {vmeta.get('variant', {}).get('id', hdir.name)}\nvariant_title: {vmeta.get('variant', {}).get('title', '')}\n",
        encoding="utf-8",
    )
    _write_yaml(output_input_dir / "code/solver_config.yaml", scfg)

    if (hdir / "results/results.json").exists():
        shutil.copy2(hdir / "results/results.json", output_input_dir / "results/results.json")
    if (hdir / "results/solves").exists():
        dst = output_input_dir / "results/solves"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(hdir / "results/solves", dst)

    _write_yaml(output_input_dir / "results/claims.yaml", {"scope": vmeta.get("variant", {}).get("title", hdir.name), "claims": []})
    _write_yaml(output_input_dir / "results/run_environment.yaml", {
        "gpu": vmeta.get("gpu", rdata.get("gpu", "unknown")),
        "cpu_threads": vmeta.get("threads", rdata.get("threads", 24)),
        "time_limit_seconds": vmeta.get("time_limit_seconds", rdata.get("time_limit_seconds", 300)),
        "repeats": vmeta.get("repeats", rdata.get("repeats", 2)),
        "native_patch_sha256": vmeta.get("native_patch_sha256", sha256_file(patch_file)),
    })

    hashes = {}
    if (hdir / "benchmark/frozen-inputs.sha256").exists():
        for line in (hdir / "benchmark/frozen-inputs.sha256").read_text(encoding="utf-8").splitlines():
            p = line.split()
            if len(p) == 2:
                hashes[Path(p[1]).stem] = p[0]
    refs = rdata.get("references", {})
    entries = [
        {"name": n, "sha256": hashes.get(n, "unavailable"), "format": "mps", "reference_objective": refs[n]["objective"]}
        for n in sorted(refs)
    ]
    _write_yaml(output_input_dir / "instances/instance_links.yaml", {"instances": entries})

    def _copy_or_write(override: Path | None, dst: Path, default: dict[str, Any]) -> None:
        if override and override.exists():
            shutil.copy2(override, dst)
        else:
            _write_yaml(dst, default)

    _copy_or_write(ablation_config_override, output_input_dir / "ablation_config/ablation_config.yaml", {
        "goal": "upstream", "strategy": "two_stage",
        "primary_metric": {"name": "primal_gap_to_reference" if entries else "primal_gap_to_base", "aggregator": "mean", "direction": "minimize"},
        "time_limit_seconds": 300, "repeats": 3, "noise_threshold": "auto",
    })
    _copy_or_write(ablation_instances_override, output_input_dir / "ablation_config/ablation_instances.yaml", {
        "dev": [e["name"] for e in entries], "held_out": [], "locked_test": [],
    })
    _copy_or_write(regression_config_override, output_input_dir / "regression_config/regression_config.yaml", {
        "compare_against": "base_commit", "metrics": ["primal_gap_to_reference", "solve_time", "failure_rate"],
        "goals": {"max_loss_per_instance_class": 0.02, "max_failure_rate_increase": 0.0, "gates": ["feasibility", "status_agreement", "bound_validity"]},
        "time_limit_seconds": 300, "repeats": 3,
    })
    _copy_or_write(regression_instances_override, output_input_dir / "regression_config/regression_instances.yaml", {"instance_sets": []})

    return {
        "handoff_dir": str(hdir), "output_input_dir": str(output_input_dir),
        "integrity": integrity, "validation": validate_input_directory(output_input_dir, mode="handoff"),
        "patch_sha256": sha256_file(output_input_dir / "code/patch.diff"),
        "solver_settings_count": len(scfg.get("settings", {})),
    }
