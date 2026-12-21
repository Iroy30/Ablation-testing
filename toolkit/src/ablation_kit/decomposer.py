"""Step 2: Atomic patch decomposition, 100% disjoint coverage proof, upstream check & triage."""

from __future__ import annotations

import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from ablation_kit.models import ChangedLine, Component
from ablation_kit.patch_parser import parse_diff_file

RE_DETERMINISM = re.compile(
    r"\b(?:steady_clock|high_resolution_clock|system_clock|std::thread|std::atomic|std::mutex|omp\s+parallel|elapsed_time|wall_time|time_limit|tic\(|toc\()\b"
)
RE_LOG = re.compile(r"\b(?:CUOPT_LOG_|printf|fprintf|spdlog::|std::cout|std::cerr|logging\.)")
RE_FUNC_DEF = re.compile(
    r"^\s*(?:template\s*<[^>]+>\s*)?(?:(?:inline|static|virtual|explicit|constexpr|__host__|__device__)\s+)*(?:[A-Za-z_][A-Za-z0-9_<>:\*&]+\s+)+(?:[A-Za-z_][A-Za-z0-9_<>:]*::)?([A-Za-z_][A-Za-z0-9_]{5,})\s*\("
)
RE_TYPE_DEF = re.compile(r"\b(?:struct|class|enum(?:\s+class)?)\s+([A-Za-z_][A-Za-z0-9_]{4,})\b")


def load_component_map(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def match_area(file_path: str, function_context: str, component_map: dict[str, Any]) -> dict[str, Any]:
    ctx = f"{file_path} {function_context}".lower()
    fp_low = file_path.lower()
    best, best_score = None, -1
    for area in component_map.get("areas", []):
        score = 0
        for pat in list(area.get("paths", [])) + list(area.get("file_patterns", [])):
            p = pat.lower()
            if fp_low == p or fp_low.startswith(p) or p in fp_low:
                score += 10
        for kw in list(area.get("functions", [])) + list(area.get("keywords", [])):
            if kw.lower() in ctx:
                score += 3
        if score > best_score:
            best, best_score = area, score
    return best if (best and best_score > 0) else {"id": "other", "name": "Other / Unmapped", "owner": None}


def is_logging_line(content: str) -> bool:
    return bool(RE_LOG.search(content))


def _load_driver_settings(solver_config_path: Path | None) -> dict[str, Any]:
    if not solver_config_path or not solver_config_path.exists():
        return {}
    return dict((yaml.safe_load(solver_config_path.read_text(encoding="utf-8")) or {}).get("settings", {}))


def _match_selector(line: ChangedLine, sel: dict[str, Any]) -> bool:
    if sel.get("file") and line.file_path != sel["file"]:
        return False
    if sel.get("file_prefix") and not line.file_path.startswith(sel["file_prefix"]):
        return False
    if sel.get("kind") and line.kind != sel["kind"]:
        return False
    if sel.get("patch_lines"):
        lo, hi = sel["patch_lines"]
        if not (lo <= line.patch_line <= hi):
            return False
    if sel.get("content_regex") and not re.search(sel["content_regex"], line.content):
        return False
    if sel.get("function_regex") and not re.search(sel["function_regex"], line.function_context):
        return False
    return True


def _extract_defined_symbols(lines: list[ChangedLine]) -> list[str]:
    syms: set[str] = set()
    for l in lines:
        if l.kind != "+":
            continue
        for rx in (RE_FUNC_DEF, RE_TYPE_DEF):
            m = rx.search(l.content)
            if m:
                syms.add(m.group(1))
    return sorted(syms)[:12]


def _layer_for_files(files: list[str]) -> str:
    if any(f.endswith((".cu", ".cuh", ".cpp", ".cc", ".hpp", ".h")) or f.startswith("cpp/") for f in files):
        return "native"
    if any("cuopt_server" in f or "/server/" in f for f in files):
        return "server"
    return "python" if any(f.endswith(".py") or f.startswith("python/") for f in files) else "native"


def assess_triage_metadata(comp: Component, lines: list[ChangedLine], driver_settings: dict[str, Any]) -> None:
    """Attach risk/triage flags and infer missing Scope/Impact/Risk metadata."""
    added = [l for l in lines if l.kind == "+"]
    removed = [l for l in lines if l.kind == "-"]
    add_txt = "\n".join(l.content for l in added)
    rem_txt = "\n".join(l.content for l in removed)
    all_txt = add_txt + "\n" + rem_txt
    flags = list(comp.sources.get("triage_flags", []))

    def _add_flag(f: str) -> None:
        if f not in flags:
            flags.append(f)

    if RE_DETERMINISM.search(add_txt):
        _add_flag("determinism_risk")

    nontrivial_rem = [l for l in removed if l.content.strip() not in ("", "{", "}", "};") and not l.content.strip().startswith("//")]
    if comp.type == "algorithmic":
        if len(nontrivial_rem) >= 3 and len(added) >= 10:
            _add_flag("replace_risk")
        early_ret = (
            len(added) >= 15
            and re.search(r"\bif\s*\(", add_txt) is not None
            and re.search(r"^\s*return\s*;\s*$", add_txt, re.MULTILINE) is not None
            and re.search(r"\breturn\s*;", rem_txt) is None
        )
        guard_bypass = (
            re.search(r"\b(?:while|if)\s*\(", rem_txt) is not None
            and re.search(r"\b(?:while|if)\s*\(\s*!\s*[A-Za-z_][A-Za-z0-9_]*\s*&&", add_txt) is not None
        )
        if early_ret or guard_bypass:
            _add_flag("bypass_risk")
            _add_flag("replace_risk")

    if comp.type != "no_effect" and (
        re.search(r"=\s*[^;\n]*\bsettings\s*\.\s*[A-Za-z_][A-Za-z0-9_]*", rem_txt)
        and not re.search(r"=\s*[^;\n]*\bsettings\s*\.\s*[A-Za-z_][A-Za-z0-9_]*", add_txt)
        and re.search(r"=\s*(?:[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_]+|true|false|-?\d)", add_txt)
    ):
        _add_flag("user_override_risk")

    overridden, disabled = [], []
    for param, val in driver_settings.items():
        names = {param, param.removeprefix("mip_")}
        matched = any(re.search(rf"\b{re.escape(v)}\b", all_txt) for v in names)
        if not matched and comp.type == "default_change":
            short = param.replace("mip_hyper_", "").replace("mip_", "")
            matched = len(short) >= 6 and short in all_txt.lower()
        if matched:
            if comp.type == "default_change":
                overridden.append(f"{param}={val}")
            elif str(val).lower() in ("0", "false", "off", "none"):
                disabled.append(f"{param}={val}")

    if any("div" in k.lower() and str(v).lower() in ("0", "false") for k, v in driver_settings.items()):
        dive_ratio = sum(1 for l in lines if "div" in l.content.lower()) / max(1, len(lines))
        if "dive" in (comp.title + comp.id).lower() or dive_ratio >= 0.3:
            disabled = disabled or ["dives=off"]

    if overridden:
        _add_flag("driver_overridden")
    if disabled:
        _add_flag("dead_in_driver_run")

    if comp.type == "no_effect":
        comp.impact_run = "none" if comp.impact_run == "unknown" else comp.impact_run
        comp.impact_default = "none (log noise)" if comp.impact_default == "unknown" else comp.impact_default
        comp.risk = "low"
        if comp.triage_status == "include":
            comp.triage_status = "filter_logging"
    elif comp.type == "default_change":
        comp.scope = "default change"
        if comp.impact_run == "unknown":
            comp.impact_run = f"none (overridden: {', '.join(overridden[:2])})" if overridden else "low-medium"
        if comp.impact_default == "unknown":
            comp.impact_default = "high" if any(k in all_txt.lower() for k in ("cut_pass", "branch", "thread", "limit")) else "medium"
        if comp.triage_status == "include":
            comp.triage_status = "filter_default_change"
    else:
        if comp.impact_run == "unknown":
            comp.impact_run = f"none ({', '.join(disabled[:2])})" if disabled else ("high" if len(added) >= 100 else "medium" if len(added) >= 25 else "unknown")
        if comp.impact_default == "unknown":
            comp.impact_default = "medium" if (len(added) >= 100 or "replace_risk" in flags) else "low-medium" if len(added) >= 20 else "low"
        if comp.risk == "medium":
            if ("replace_risk" in flags and len(added) >= 80) or ("determinism_risk" in flags and len(added) >= 40):
                comp.risk = "high"
            elif len(lines) <= 15 and "determinism_risk" not in flags:
                comp.risk = "low"

    if flags:
        comp.sources["triage_flags"] = flags


def _append_driver_components(components: list[Component], solver_config_path: Path, component_map: dict[str, Any]) -> None:
    cfg = yaml.safe_load(solver_config_path.read_text(encoding="utf-8")) or {}
    settings = cfg.get("settings", {})
    if settings:
        owner = match_area("solver_settings.cu", "settings", component_map).get("owner")
        components.append(Component(
            id="driver_solver_settings", block_number=None, title="Driver SolverSettings overrides",
            group="driver_config", layer="config", area="solver_settings", type="config",
            mechanism=f"Driver sets {len(settings)} parameters", files=[cfg.get("driver", "solve.py")],
            lines_added=0, lines_removed=0, toggle="CUOPT_ABL_DRIVER_SETTINGS",
            scope="driver", impact_run="high", impact_default="none", risk="low",
            sources={"settings": settings}, triage_status="config_only", owner=owner,
        ))


def decompose_with_rules(
    patch_path: Path,
    component_map: dict[str, Any],
    rules_path: Path,
    solver_config_path: Path | None = None,
) -> tuple[list[Component], dict[str, Any]]:
    """Decompose patch.diff using declarative YAML rules with 100% disjoint line coverage."""
    _, all_lines = parse_diff_file(patch_path)
    rule_defs = (yaml.safe_load(rules_path.read_text(encoding="utf-8")) or {}).get("components", [])
    driver_settings = _load_driver_settings(solver_config_path)

    assigned: dict[str, list[ChangedLine]] = {r["id"]: [] for r in rule_defs}
    for line in all_lines:
        hits = [r["id"] for r in rule_defs if any(_match_selector(line, s) for s in r.get("selectors", []))]
        if len(hits) == 1:
            assigned[hits[0]].append(line)

    components: list[Component] = []
    for r in rule_defs:
        cid, lines = r["id"], assigned[r["id"]]
        files = sorted({l.file_path for l in lines})
        area_id, owner = r.get("area"), r.get("owner")
        if not area_id and lines:
            a = match_area(lines[0].file_path, lines[0].function_context, component_map)
            area_id, owner = a["id"], owner or a.get("owner")
        else:
            a = next((x for x in component_map.get("areas", []) if x["id"] == area_id), {})
            owner = owner or a.get("owner")

        sources = dict(r.get("sources", {}))
        syms = _extract_defined_symbols(lines)
        if syms and "defined_symbols" not in sources:
            sources["defined_symbols"] = syms

        comp = Component(
            id=cid, block_number=r.get("block_number"), title=r.get("title", cid),
            group=r.get("group", area_id or "other"), layer=r.get("layer", "native"),
            area=area_id or "other", type=r.get("type", "algorithmic"), mechanism=r.get("mechanism", ""),
            files=files, lines_added=sum(1 for l in lines if l.kind == "+"),
            lines_removed=sum(1 for l in lines if l.kind == "-"),
            toggle=r.get("toggle") or f"CUOPT_ABL_{cid.upper()}",
            scope=r.get("scope", "default"), impact_run=r.get("impact_run", "unknown"),
            impact_default=r.get("impact_default", "unknown"), risk=r.get("risk", "medium"),
            depends_on=list(r.get("depends_on", [])), sources=sources,
            upstream_status=r.get("upstream_status", "not_in_upstream"),
            triage_status=r.get("triage_status", "include"), triage_notes=r.get("triage_notes", ""),
            variants=list(r.get("variants", [])), tuned_constants=list(r.get("tuned_constants", [])),
            line_uids=[l.uid for l in lines], owner=owner,
        )
        saved = (comp.scope, comp.impact_run, comp.impact_default, comp.risk, comp.triage_status, comp.triage_notes)
        assess_triage_metadata(comp, lines, driver_settings)
        comp.scope, comp.impact_run, comp.impact_default, comp.risk, comp.triage_status, comp.triage_notes = saved
        components.append(comp)

    if solver_config_path and solver_config_path.exists():
        _append_driver_components(components, solver_config_path, component_map)
    return components, verify_coverage(all_lines, components)


def _clean_slug(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_").lower()
    return slug[:48] or "component"


def _short_fn_name(func_ctx: str, fallback: str) -> str:
    """Extract a clean symbol name from a C++/Python hunk context header."""
    s = (func_ctx or "").strip()
    if not s:
        return _clean_slug(fallback)
    # Strip template parameter lists `<...>` and argument lists `(...)`
    no_args = s.split("(", 1)[0]
    no_tpl = re.sub(r"<[^>]*>", "", no_args)
    if "::" in no_tpl:
        tail = no_tpl.rsplit("::", 1)[-1].strip()
        if tail:
            return _clean_slug(tail)
    m = re.search(r"\b(?:struct|class|def|namespace)\s+([A-Za-z_]\w*)", no_tpl)
    if m:
        return _clean_slug(m.group(1))
    toks = re.findall(r"[A-Za-z_]\w*", no_tpl)
    return _clean_slug(toks[-1] if toks else fallback)


def decompose_auto(
    patch_path: Path,
    component_map: dict[str, Any],
    solver_config_path: Path | None = None,
    base_repo: Path | None = None,  # kept for backward-compatible signature
) -> tuple[list[Component], dict[str, Any]]:
    """Fast, deterministic starter decomposition grouped by (file, function, kind) for agent refinement."""
    hunks, all_lines = parse_diff_file(patch_path)
    driver_settings = _load_driver_settings(solver_config_path)
    hunk_by_key = {(h.file_path, h.hunk_index): h for h in hunks}

    buckets: dict[tuple[str, str, str], list[ChangedLine]] = defaultdict(list)
    new_files_by_key: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for l in all_lines:
        h = hunk_by_key.get((l.file_path, l.hunk_index))
        is_new = bool(h and h.old_start == 0 and h.old_count == 0)
        if is_logging_line(l.content):
            kind = "no_effect"
            fn_key = "logging"
        elif "solver_settings" in l.file_path.lower() and l.kind in ("+", "-") and not is_new:
            kind = "default_change"
            fn_key = "defaults"
        else:
            kind = "algorithmic"
            fn_key = _short_fn_name(l.function_context, Path(l.file_path).stem)
        key = (l.file_path, fn_key, kind)
        buckets[key].append(l)
        if is_new:
            new_files_by_key[key].add(l.file_path)

    components: list[Component] = []
    used_ids: set[str] = set()
    for idx, ((fpath, fn_key, kind), lines) in enumerate(sorted(buckets.items()), start=1):
        area = match_area(fpath, fn_key, component_map)
        base_id = _clean_slug(f"{Path(fpath).stem}_{fn_key}")
        cid = base_id
        n = 2
        while cid in used_ids:
            cid, n = f"{base_id}_{n}", n + 1
        used_ids.add(cid)

        sources: dict[str, Any] = {"code_layer": _layer_for_files([fpath])}
        syms = _extract_defined_symbols(lines)
        if syms:
            sources["defined_symbols"] = syms
        if new_files_by_key[(fpath, fn_key, kind)]:
            sources["new_files"] = sorted(new_files_by_key[(fpath, fn_key, kind)])

        comp = Component(
            id=cid, block_number=idx, title=f"{Path(fpath).name}: {fn_key}",
            group=area["id"], layer="native", area=area["id"], type=kind,
            mechanism=f"Auto-grouped edits in {fpath} ({fn_key})",
            files=[fpath], lines_added=sum(1 for l in lines if l.kind == "+"),
            lines_removed=sum(1 for l in lines if l.kind == "-"),
            toggle=f"CUOPT_ABL_{cid.upper()}", sources=sources,
            line_uids=[l.uid for l in lines], owner=area.get("owner"),
        )
        assess_triage_metadata(comp, lines, driver_settings)
        components.append(comp)

    if solver_config_path and solver_config_path.exists():
        _append_driver_components(components, solver_config_path, component_map)
    return components, verify_coverage(all_lines, components)


def verify_coverage(all_lines: list[ChangedLine], components: list[Component]) -> dict[str, Any]:
    """Verify 100% disjoint coverage: every changed line maps to exactly one native component."""
    seen: dict[str, list[str]] = defaultdict(list)
    for c in components:
        if c.layer == "native":
            for uid in c.line_uids:
                seen[uid].append(c.id)

    all_uids = [l.uid for l in all_lines]
    all_set = set(all_uids)
    uncovered = [u for u in all_uids if u not in seen]
    overlapping = {u: cs for u, cs in seen.items() if len(cs) > 1}
    extra = [u for u in seen if u not in all_set]

    return {
        "exhaustive": not uncovered and not overlapping and not extra,
        "total_changed_lines": len(all_lines),
        "total_added": sum(1 for l in all_lines if l.kind == "+"),
        "total_removed": sum(1 for l in all_lines if l.kind == "-"),
        "covered_added": sum(c.lines_added for c in components if c.layer == "native"),
        "covered_removed": sum(c.lines_removed for c in components if c.layer == "native"),
        "coverage_pct": 100.0 * (len(all_lines) - len(uncovered)) / max(1, len(all_lines)),
        "uncovered_count": len(uncovered),
        "overlapping_count": len(overlapping),
        "uncovered_sample": uncovered[:20],
        "overlapping_sample": dict(list(overlapping.items())[:20]),
    }


def check_upstream_symbols(
    components: list[Component],
    upstream_repo: Path | None,
    patch_path: Path | None = None,
    base_commit: str | None = None,
) -> list[dict[str, Any]]:
    """Check whether component files/symbols/lines already landed on origin/main (independent of checked-out branch)."""
    results: list[dict[str, Any]] = []
    if not upstream_repo or not (upstream_repo / ".git").exists():
        return [
            {"id": c.id, "status": c.upstream_status, "source": "no_repo"}
            for c in components if c.layer == "native"
        ]

    def _git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(upstream_repo), *args], capture_output=True, text=True, check=False)

    up_ref = next((r for r in ("origin/main", "origin/HEAD", "main") if _git("rev-parse", "--verify", "--quiet", r).returncode == 0), "HEAD")
    base_ref = base_commit if (base_commit and _git("rev-parse", "--verify", "--quiet", f"{base_commit}^{{commit}}").returncode == 0) else None
    lines_by_uid = {l.uid: l for l in parse_diff_file(patch_path)[1]} if (patch_path and patch_path.exists()) else {}
    file_cache: dict[tuple[str, str], set[str]] = {}

    def _ref_lines(ref: str, rel: str) -> set[str]:
        if (ref, rel) not in file_cache:
            p = _git("show", f"{ref}:{rel}")
            file_cache[(ref, rel)] = {ln.strip() for ln in p.stdout.splitlines() if len(ln.strip()) >= 12} if p.returncode == 0 else set()
        return file_cache[(ref, rel)]

    for c in components:
        if c.layer != "native":
            continue
        hit, reason = False, ""

        for nf in c.sources.get("new_files", []):
            in_up = _git("cat-file", "-e", f"{up_ref}:{nf}").returncode == 0
            in_base = base_ref is not None and _git("cat-file", "-e", f"{base_ref}:{nf}").returncode == 0
            if in_up and not in_base:
                hit, reason = True, f"new file {nf} on {up_ref}"
                break

        if not hit:
            for sym in c.sources.get("defined_symbols", []):
                if _git("grep", "-q", "-F", sym, up_ref).returncode == 0:
                    if base_ref is None or _git("grep", "-q", "-F", sym, base_ref).returncode != 0:
                        hit, reason = True, f"symbol `{sym}` on {up_ref}"
                        break

        if not hit and lines_by_uid and c.lines_added >= 3:
            added = [lines_by_uid[u] for u in c.line_uids if u in lines_by_uid and lines_by_uid[u].kind == "+" and len(lines_by_uid[u].content.strip()) >= 16]
            if added:
                matched = sum(
                    1 for l in added
                    if l.content.strip() in _ref_lines(up_ref, l.file_path)
                    and (base_ref is None or l.content.strip() not in _ref_lines(base_ref, l.file_path))
                )
                if matched / len(added) >= 0.7:
                    hit, reason = True, f"{matched}/{len(added)} added lines on {up_ref}"

        if hit:
            c.upstream_status = "already_upstream"
            if c.triage_status == "include":
                c.triage_status = "already_upstream"
                c.triage_notes = c.triage_notes or f"Detected upstream ({reason})."
        results.append({"id": c.id, "status": c.upstream_status, "reason": reason, "ref": up_ref})
    return results


def write_manifest(components: list[Component], output_path: Path) -> None:
    payload = {"version": 1, "components": [c.to_manifest_dict(include_line_uids=False) for c in components]}
    output_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    uid_map = {c.id: c.line_uids for c in components if c.line_uids}
    if uid_map:
        (output_path.parent / "line_map.json").write_text(json.dumps(uid_map, indent=2), encoding="utf-8")


def load_manifest(work_dir: Path, manifest_path: Path | None = None, required: bool = True) -> list[Component]:
    """Load component_manifest.yaml + optional line_map.json sidecar into Component objects."""
    man_p = manifest_path or next(
        (p for p in (work_dir / "step2/component_manifest.yaml", work_dir / "component_manifest.yaml") if p.exists()),
        None,
    )
    if not man_p or not man_p.exists():
        if required:
            raise FileNotFoundError("component_manifest.yaml not found; run `ablation-kit decompose` first.")
        return []
    raw = (yaml.safe_load(man_p.read_text(encoding="utf-8")) or {}).get("components", [])
    comps = [Component(**{k: v for k, v in r.items() if k in Component.__dataclass_fields__}) for r in raw]
    lmap_p = man_p.parent / "line_map.json"
    if lmap_p.exists():
        lmap = json.loads(lmap_p.read_text(encoding="utf-8"))
        for c in comps:
            if not c.line_uids and c.id in lmap:
                c.line_uids = lmap[c.id]
    return comps


def write_triage_table(components: list[Component], coverage: dict[str, Any], output_path: Path) -> None:
    """Emit human-reviewable Atomic Patch Triage Table + automated callouts."""
    native = [c for c in components if c.layer == "native"]
    lines = [
        "# Step 2 Atomic Patch Triage Table",
        "",
        "| # | Block | + / - | Area | Scope | Impact (run) | Impact (default) | Risk | Flags | Upstream | Triage |",
        "|---:|---|---:|---|---|---|---|---|---|---|---|",
    ]
    for c in native:
        bnum = c.block_number if c.block_number is not None else "-"
        flags = ", ".join(c.sources.get("triage_flags", [])) or "—"
        lines.append(
            f"| {bnum} | **{c.title}** (`{c.id}`) | +{c.lines_added} / -{c.lines_removed} | "
            f"`{c.area}` | {c.scope} | {c.impact_run} | {c.impact_default} | {c.risk} | {flags} | `{c.upstream_status}` | `{c.triage_status}` |"
        )
    lines.append(f"| | **Total (native)** | **+{coverage['covered_added']} / -{coverage['covered_removed']}** | | | | | | | | |")

    fmt = lambda cs: ", ".join(f"`#{c.block_number} {c.id}`" for c in cs) or "None"
    up = [c for c in native if c.upstream_status == "already_upstream"]
    rep = [c for c in native if any(f in c.sources.get("triage_flags", []) for f in ("replace_risk", "bypass_risk"))]
    uov = [c for c in native if "user_override_risk" in c.sources.get("triage_flags", [])]
    det = [c for c in native if "determinism_risk" in c.sources.get("triage_flags", [])]
    drv = [c for c in native if any(f in c.sources.get("triage_flags", []) for f in ("driver_overridden", "dead_in_driver_run"))]

    lines += [
        "", "## Automated Human-Triage Callouts", "",
        f"- **Already upstream ({len(up)}):** {fmt(up)}",
        f"- **Replace / bypass-risk (`replace` vs `alongside`) ({len(rep)}):** {fmt(rep)}",
        f"- **User-setting override risk ({len(uov)}):** {fmt(uov)}",
        f"- **Determinism / threading risk ({len(det)}):** {fmt(det)}",
        f"- **Overridden or disabled by driver settings ({len(drv)}):** {fmt(drv)}",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_coverage_report(components: list[Component], coverage: dict[str, Any], output_path: Path) -> None:
    native = [c for c in components if c.layer == "native"]
    lines = [
        "# Step 2 Coverage & Triage Report", "", "## Exhaustiveness Check", "",
        f"- **Exhaustive (100% disjoint coverage):** `{'PASS' if coverage['exhaustive'] else 'FAIL'}`",
        f"- **Native patch changed lines:** `+{coverage['total_added']} / -{coverage['total_removed']}` ({coverage['total_changed_lines']} total)",
        f"- **Covered by components:** `+{coverage['covered_added']} / -{coverage['covered_removed']}` ({coverage['coverage_pct']:.2f}%)",
        f"- **Uncovered lines:** `{coverage['uncovered_count']}` | **Overlapping lines:** `{coverage['overlapping_count']}`",
        "", "## Components", "",
        "| # | ID | Block | + / - | Area | Type | Risk | Upstream | Triage |",
        "|---:|---|---|---:|---|---|---|---|---|",
    ]
    for c in native:
        bnum = c.block_number if c.block_number is not None else "-"
        lines.append(f"| {bnum} | `{c.id}` | {c.title} | +{c.lines_added} / -{c.lines_removed} | `{c.area}` | `{c.type}` | {c.risk} | `{c.upstream_status}` | `{c.triage_status}` |")
    inc = [c for c in native if c.triage_status == "include"]
    flt = [c for c in native if c.triage_status != "include"]
    lines += ["", f"- **Included ({len(inc)}):** " + ", ".join(f"`{c.id}`" for c in inc), f"- **Filtered ({len(flt)}):** " + ", ".join(f"`{c.id}` (`{c.triage_status}`)" for c in flt)]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
