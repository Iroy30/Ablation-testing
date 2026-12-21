"""Step 6 (Task 2): Split patches into reviewable multi-layer PRs, bug audit, and local stacked branches."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from ablation_kit.models import Component
from ablation_kit.patch_parser import export_isolated_patch, parse_unified_diff

LAYER_ORDER = ("cpp_solver", "python_bindings", "server", "tests", "build_docs")


def classify_file_layer(file_path: str) -> str:
    """Classify a cuOpt repo path into a clean review layer."""
    p = file_path.replace("\\", "/").lstrip("./")
    name = Path(p).name.lower()
    if (
        "/tests/" in f"/{p}"
        or p.startswith("tests/")
        or name.startswith("test_")
        or name.endswith(("_test.cpp", "_test.cu", "_test.py"))
    ):
        return "tests"
    if "cuopt_server" in p or "cuopt_self_hosted" in p or p.startswith("server/"):
        return "server"
    if p.startswith("python/") or p.endswith((".py", ".pyx", ".pxd")):
        return "python_bindings"
    if p.startswith("cpp/") or p.endswith((".cu", ".cuh", ".cpp", ".cc", ".hpp", ".h")):
        return "cpp_solver"
    return "build_docs"


def audit_patch_diff(diff_text: str, components: list[Component]) -> list[dict[str, Any]]:
    """Run deterministic static bug & AI-slop checks across diff hunks and component metadata."""
    findings: list[dict[str, Any]] = []
    _, all_lines = parse_unified_diff(diff_text)

    # 1. Surface component-level risk flags from Step 2
    for c in components:
        flags = (c.sources or {}).get("triage_flags", [])
        if "user_override_risk" in flags:
            findings.append({
                "severity": "high", "kind": "user_override_bug", "component": c.id,
                "files": c.files, "message": "Silently overwrites a user-configurable solver setting instead of honoring caller input.",
            })
        if "bypass_risk" in flags or "replace_risk" in flags:
            findings.append({
                "severity": "high", "kind": "heuristic_bypass_risk", "component": c.id,
                "files": c.files, "message": "May short-circuit or replace an existing cuOpt heuristic; prefer running alongside or behind a setting.",
            })
        if "determinism_risk" in flags:
            findings.append({
                "severity": "medium", "kind": "determinism_hazard", "component": c.id,
                "files": c.files, "message": "Wall-clock or non-deterministic branching detected; guard under mip_determinism_mode.",
            })

    # 2. Detect default-value mismatch between .cu/.cpp and .hpp/.h (e.g., solver_settings.cu vs solver_settings.hpp)
    # Match assignments (`cut_passes = 4;`, `int cut_passes{4};`) AND cuOpt settings table entries (`&mip_settings.max_cut_passes, ..., 4}`)
    assign_re = re.compile(r"\b([a-zA-Z_]\w{3,})\s*(?:=|\{)\s*([-+]?\d+(?:\.\d+)?|true|false)\b")
    table_re = re.compile(r"&(?:mip|pdlp)_settings\.([a-zA-Z_]\w{3,})\b")
    impl_assigns: dict[str, set[str]] = defaultdict(set)
    hdr_assigns: dict[str, set[str]] = defaultdict(set)
    by_file_added: dict[str, list[str]] = defaultdict(list)

    for cl in all_lines:
        if cl.kind != "+":
            continue
        by_file_added[cl.file_path].append(cl.content)
        if "settings" in cl.file_path.lower():
            syms = [m.group(1) for m in assign_re.finditer(cl.content)] + [m.group(1) for m in table_re.finditer(cl.content)]
            for sym in syms:
                if cl.file_path.endswith((".cu", ".cpp", ".cc")):
                    impl_assigns[sym].add(cl.file_path)
                elif cl.file_path.endswith((".hpp", ".h", ".cuh")):
                    hdr_assigns[sym].add(cl.file_path)

    for sym, files in sorted(impl_assigns.items()):
        if sym not in hdr_assigns:
            findings.append({
                "severity": "high", "kind": "default_mismatch_bug", "component": None,
                "files": sorted(files),
                "message": f"Settings assignment `{sym}` modified in implementation file(s) without a matching header change — verify `.hpp` default stays in sync.",
            })

    # 3. AI-slop & debug-noise signals per file
    for fpath, added in sorted(by_file_added.items()):
        log_spam = sum(1 for ln in added if re.search(r"\b(printf|fprintf|std::cout|std::cerr|CUOPT_LOG_INFO|print\()\b", ln))
        if log_spam >= 4:
            findings.append({
                "severity": "low", "kind": "ai_slop_logging", "component": None, "files": [fpath],
                "message": f"{log_spam} added print/log statements — strip diagnostic spam or demote to TRACE/DEBUG.",
            })
        comment_lines = sum(1 for ln in added if ln.strip().startswith(("//", "#")) and len(ln.strip()) > 3)
        if len(added) >= 20 and comment_lines / max(1, len(added)) > 0.35:
            findings.append({
                "severity": "low", "kind": "ai_slop_comments", "component": None, "files": [fpath],
                "message": f"High comment ratio ({comment_lines}/{len(added)} added lines) — trim verbose AI narration comments.",
            })
        if any(re.search(r"\b(std::rand|rand\(|std::random_device)\b", ln) for ln in added):
            findings.append({
                "severity": "medium", "kind": "determinism_hazard", "component": None, "files": [fpath],
                "message": "Unseeded RNG (`rand`/`random_device`) added — use cuOpt's seeded RNG.",
            })

    return findings


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:36] or "changes"


def plan_pr_splits(
    components: list[Component],
    diff_text: str,
    *,
    scope: str = "auto",
    winning_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Group selected components into ordered, human-readable PR slices separated by layer & feature."""
    _, all_lines = parse_unified_diff(diff_text)
    line_by_uid = {cl.uid: cl for cl in all_lines}
    comp_by_id = {c.id: c for c in components}

    # Resolve which components enter the PR split
    drop_statuses = {"already_upstream", "filter_logging", "filter_rejected"}
    use_winners = scope == "winners" or (scope == "auto" and bool(winning_ids))
    if use_winners and winning_ids:
        selected_ids = set(winning_ids)
        # Pull in transitive depends_on ancestors so every PR compiles
        queue = list(selected_ids)
        while queue:
            cid = queue.pop()
            c = comp_by_id.get(cid)
            if not c:
                continue
            for dep in c.depends_on:
                if dep in comp_by_id and dep not in selected_ids:
                    selected_ids.add(dep)
                    queue.append(dep)
        selected = [c for c in components if c.id in selected_ids]
    else:
        selected = [c for c in components if c.triage_status not in drop_statuses]

    # Partition each component's line_uids by file layer so C++ / Python / server / tests never mix in one PR
    # Group non-cpp_solver layers together cleanly; keep cpp_solver split per separable component (topo-ordered)
    layer_buckets: dict[str, list[tuple[Component, list[str]]]] = defaultdict(list)
    for c in selected:
        by_layer: dict[str, list[str]] = defaultdict(list)
        for uid in c.line_uids:
            cl = line_by_uid.get(uid)
            if cl:
                by_layer[classify_file_layer(cl.file_path)].append(uid)
        for layer, uids in by_layer.items():
            layer_buckets[layer].append((c, uids))

    prs: list[dict[str, Any]] = []

    # 1. C++ solver PRs: topological order by depends_on, one PR per separable feature/component
    cpp_items = layer_buckets.get("cpp_solver", [])
    cpp_by_id = {c.id: (c, uids) for c, uids in cpp_items}
    visited: set[str] = set()
    ordered_cpp: list[str] = []

    def _visit(cid: str) -> None:
        if cid in visited or cid not in cpp_by_id:
            return
        visited.add(cid)
        for dep in cpp_by_id[cid][0].depends_on:
            _visit(dep)
        ordered_cpp.append(cid)

    for c, _ in cpp_items:
        _visit(c.id)

    pr_id_by_comp: dict[str, str] = {}
    for cid in ordered_cpp:
        c, uids = cpp_by_id[cid]
        parent_prs = [pr_id_by_comp[d] for d in c.depends_on if d in pr_id_by_comp]
        files = sorted({line_by_uid[u].file_path for u in uids})
        pr_key = f"pr-{len(prs)+1:02d}-{_slug(c.id)}"
        pr_id_by_comp[cid] = pr_key
        prs.append({
            "pr_id": pr_key,
            "layer": "cpp_solver",
            "title": f"[cuOpt C++] {c.title or c.id}",
            "components": [c.id],
            "depends_on_prs": parent_prs,
            "files": files,
            "line_uids": uids,
            "lines_added": sum(1 for u in uids if line_by_uid[u].kind == "+"),
            "lines_removed": sum(1 for u in uids if line_by_uid[u].kind == "-"),
            "owners": sorted({c.owner} if c.owner else set()),
        })

    # 2. Remaining layers (python_bindings, server, tests, build_docs): one clean PR per touched layer
    layer_titles = {
        "python_bindings": "[cuOpt Python] Bindings & solver settings",
        "server": "[cuOpt Server] API & server integration",
        "tests": "[Tests] Unit & regression tests",
        "build_docs": "[Build/Docs] Build configuration & documentation",
    }
    cpp_pr_ids = [p["pr_id"] for p in prs if p["layer"] == "cpp_solver"]
    for layer in LAYER_ORDER[1:]:
        items = layer_buckets.get(layer, [])
        if not items:
            continue
        uids = [u for _, ul in items for u in ul]
        comp_ids = sorted({c.id for c, _ in items})
        owners = sorted({c.owner for c, _ in items if c.owner})
        files = sorted({line_by_uid[u].file_path for u in uids})
        # Stack downstream layers on the matching component's C++ PR (or last C++ PR as fallback)
        matched_cpp = [pr_id_by_comp[cid] for cid in comp_ids if cid in pr_id_by_comp]
        deps = matched_cpp if matched_cpp else ([cpp_pr_ids[-1]] if cpp_pr_ids and layer in ("python_bindings", "server", "tests") else [])
        pr_key = f"pr-{len(prs)+1:02d}-{_slug(layer)}"
        prs.append({
            "pr_id": pr_key,
            "layer": layer,
            "title": layer_titles[layer],
            "components": comp_ids,
            "depends_on_prs": deps,
            "files": files,
            "line_uids": uids,
            "lines_added": sum(1 for u in uids if line_by_uid[u].kind == "+"),
            "lines_removed": sum(1 for u in uids if line_by_uid[u].kind == "-"),
            "owners": owners,
        })

    return prs


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def materialize_pr_splits(
    run_spec_path: Path,
    *,
    manifest_path: Path | None = None,
    scope: str = "auto",
    create_branches: bool = True,
) -> dict[str, Any]:
    """Step 6: Export ordered PR folders (patch.diff, PR.md, audit.md) + optional stacked local git branches."""
    spec = yaml.safe_load(run_spec_path.read_text(encoding="utf-8"))
    work = run_spec_path.parent
    code_sec = spec.get("code") or spec.get("source") or {}
    patch_p = Path(code_sec.get("patch_path", work / "ablation-input/code/patch.diff"))
    diff_text = patch_p.read_text(encoding="utf-8")

    from ablation_kit.decomposer import load_manifest

    comps = load_manifest(work, manifest_path=manifest_path, required=True)

    # Detect validated winners from Step 5 (if live ablation ran)
    winning_ids: set[str] = set()
    s2_p = work / "results/stage2_summary.json"
    meta_p = work / "results/execution_meta.json"
    if s2_p.exists() and meta_p.exists():
        from ablation_kit.review import _verdict_for_arm

        s2 = json.loads(s2_p.read_text(encoding="utf-8"))
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        base_std = float(s2.get("base", {}).get("mean_repeat_std_pct", 0.0))
        comp_by_id = {c.id: c for c in comps}
        for arm, row in s2.items():
            cids = meta.get("arm_components", {}).get(arm, [arm] if arm in comp_by_id else [])
            v = _verdict_for_arm(arm, row, base_std, comp_by_id.get(cids[0]) if len(cids) == 1 else None)
            if v == "MERGE":
                winning_ids.update(cids)

    prs = plan_pr_splits(comps, diff_text, scope=scope, winning_ids=winning_ids)
    all_findings = audit_patch_diff(diff_text, comps)

    prs_dir = work / "prs"
    prs_dir.mkdir(parents=True, exist_ok=True)

    # Optional isolated worktree for Option A stacked local git branches
    repo_raw = (spec.get("build") or {}).get("cuopt_repo") or spec.get("cuopt_repo")
    base_commit = code_sec.get("base_commit")
    repo = Path(repo_raw) if repo_raw else None
    wt_dir = work / "pr_worktree"
    can_branch = bool(create_branches and repo and (repo / ".git").exists() and base_commit)

    if can_branch and repo:
        if wt_dir.exists():
            _run_git(["worktree", "remove", "--force", str(wt_dir)], repo)
            if wt_dir.exists():
                shutil.rmtree(wt_dir)
        add_res = _run_git(["worktree", "add", "--detach", str(wt_dir), base_commit], repo)
        if add_res.returncode != 0:
            can_branch = False

    branch_by_pr: dict[str, str] = {}
    run_slug = _slug(work.name)
    results: list[dict[str, Any]] = []

    for pr in prs:
        pdir = prs_dir / pr["pr_id"]
        pdir.mkdir(parents=True, exist_ok=True)
        iso = export_isolated_patch(diff_text, pr["line_uids"])
        patch_file = pdir / "patch.diff"
        patch_file.write_text(iso, encoding="utf-8")

        pr_files = set(pr["files"])
        pr_comps = set(pr["components"])
        pr_findings = [
            f for f in all_findings
            if (f.get("component") in pr_comps) or bool(set(f.get("files", [])) & pr_files)
        ]

        # Option A: create local branch (base_commit or stacked on parent PR branch) and verify git apply
        branch_name = None
        applies_cleanly = None
        apply_err = None
        if can_branch:
            parent_ref = branch_by_pr[pr["depends_on_prs"][-1]] if (pr["depends_on_prs"] and pr["depends_on_prs"][-1] in branch_by_pr) else base_commit
            branch_name = f"ablation/{run_slug}/{pr['pr_id']}"
            _run_git(["checkout", "-B", branch_name, str(parent_ref)], wt_dir)
            chk = _run_git(["apply", "--check", str(patch_file)], wt_dir)
            if chk.returncode == 0:
                _run_git(["apply", str(patch_file)], wt_dir)
                _run_git(["add", "-A"], wt_dir)
                _run_git(
                    ["-c", "user.name=ablation-kit", "-c", "user.email=ablation-kit@local", "commit", "-m", pr["title"]],
                    wt_dir,
                )
                applies_cleanly = True
                branch_by_pr[pr["pr_id"]] = branch_name
            else:
                applies_cleanly = False
                apply_err = (chk.stderr or chk.stdout).strip()[:300]

        stack_str = f"Stacked on `{pr['depends_on_prs'][-1]}`" if pr["depends_on_prs"] else f"Independent on `{base_commit or 'base'}`"
        pr_md = [
            f"# {pr['title']}", "",
            f"- **PR Slice:** `{pr['pr_id']}` | **Layer:** `{pr['layer']}`",
            f"- **Stacking:** {stack_str}",
            f"- **Diff size:** `+{pr['lines_added']} / -{pr['lines_removed']}` across `{len(pr['files'])}` file(s)",
            f"- **Components:** {', '.join(f'`{c}`' for c in pr['components'])}",
            f"- **Suggested Reviewers:** {', '.join(f'`{o}`' for o in pr['owners']) or 'TBD'}",
            *([f"- **Local Branch:** `{branch_name}` (`applies_cleanly={applies_cleanly}`)"] if branch_name else []),
            "", "## Files Changed", "", *[f"- `{f}`" for f in pr["files"]],
            "", "## cuOpt-ify & Review Checklist", "",
            "- [ ] Minimal diff — no unrelated formatting/comment churn.",
            "- [ ] Reuses existing cuOpt data structures, settings, and allocators (`rmm`/`raft`).",
            "- [ ] No silent overrides of user settings or `.hpp`/`.cu` default mismatches.",
            "- [ ] Compiles cleanly and passes unit/smoke tests in isolation.",
        ]
        (pdir / "PR.md").write_text("\n".join(pr_md) + "\n", encoding="utf-8")

        audit_md = [f"# Bug & AI-Slop Audit — `{pr['pr_id']}`", ""]
        if pr_findings:
            for f in pr_findings:
                audit_md.append(f"- **[{f['severity'].upper()}] `{f['kind']}`** ({', '.join(f'`{x}`' for x in f['files'])}): {f['message']}")
        else:
            audit_md.append("_No static bug or AI-slop flags detected in this slice._")
        (pdir / "audit.md").write_text("\n".join(audit_md) + "\n", encoding="utf-8")

        results.append({
            **{k: v for k, v in pr.items() if k != "line_uids"},
            "dir": str(pdir),
            "branch": branch_name,
            "applies_cleanly": applies_cleanly,
            "apply_error": apply_err,
            "findings_count": len(pr_findings),
        })

    plan_out = {
        "scope": "winners" if (scope == "winners" or (scope == "auto" and winning_ids)) else "all_clean",
        "worktree": str(wt_dir) if can_branch else None,
        "pr_count": len(results),
        "total_findings": len(all_findings),
        "prs": results,
        "findings": all_findings,
    }
    (prs_dir / "pr_plan.json").write_text(json.dumps(plan_out, indent=2), encoding="utf-8")
    return plan_out
