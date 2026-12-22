"""Unified CLI for the ablation testing toolkit."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ablation_kit.ablation_runner import run_ablation_study, run_live_two_stage
from ablation_kit.backends import ExecutionBackend, LocalCuOptBackend, ReplayBackend, SlurmBackend
from ablation_kit.classifier import classify_wins
from ablation_kit.decomposer import (
    check_upstream_symbols,
    decompose_auto,
    decompose_with_rules,
    load_component_map,
    verify_coverage,
    write_coverage_report,
    write_manifest,
    write_triage_table,
)
from ablation_kit.env_detect import detect_environment
from ablation_kit.intake import ingest_handoff, init_run_spec
from ablation_kit.log_parser import load_handoff_run_records
from ablation_kit.metrics import MetricRegistry
from ablation_kit.regression import run_regression_suite
from ablation_kit.review import (
    assign_code_owners,
    generate_live_report,
    generate_plots,
    generate_review_packages,
    write_final_ablation_report,
)
from ablation_kit.toggle_builder import (
    compile_toggle_build,
    materialize_toggle_artifacts,
    parse_base_commit_file,
    prepare_worktree,
    run_gate_b_smoke,
)

DEFAULT_MAP = Path(__file__).resolve().parents[2] / "reference" / "cuopt_component_map.yaml"


def evaluate_handoff_claims(handoff_dir: Path, registry: MetricRegistry) -> dict[str, Any]:
    """Verify patched vs vanilla records from an external handoff bundle."""
    patched, vanilla = load_handoff_run_records(handoff_dir)
    van_by_inst = {r.instance: r for r in vanilla}
    by_inst: dict[str, list[Any]] = {}
    sources: dict[str, int] = {}
    feasible, opt_gaps, primal_integrals = 0, [], []

    for r in patched:
        by_inst.setdefault(r.instance, []).append(r)
        feasible += int(registry.evaluate("feasibility", r) >= 1.0)
        if (pi := registry.evaluate("primal_integral", r)) is not None:
            primal_integrals.append(pi)
        if (og := registry.evaluate("final_optimality_gap", r)) is not None:
            opt_gaps.append(og * 100.0)
        src = r.incumbent_source or "unknown"
        sources[src] = sources.get(src, 0) + 1

    per_inst, p_all, p_dev, p_ho, v_all, v_dev, v_ho = {}, [], [], [], [], [], []
    for inst, recs in sorted(by_inst.items()):
        pm = float(np.mean([registry.evaluate("primal_gap_to_reference", r) * 100.0 for r in recs]))
        vr = van_by_inst.get(inst)
        vg = registry.evaluate("primal_gap_to_reference", vr) * 100.0 if vr else float("nan")
        split = recs[0].instance_split
        p_all.append(pm)
        v_all.append(vg)
        (p_dev if split == "dev" else p_ho).append(pm)
        (v_dev if split == "dev" else v_ho).append(vg)
        per_inst[inst] = {"split": split, "patched_gap_pct": round(pm, 5), "vanilla_gap_pct": round(vg, 5), "runs": len(recs)}

    mean_or_zero = lambda xs: float(np.mean(xs)) if xs else 0.0
    return {
        "total_runs": len(patched), "feasible_runs": feasible,
        "patched_mean_gap_pct": mean_or_zero(p_all), "patched_dev_gap_pct": mean_or_zero(p_dev), "patched_held_out_gap_pct": mean_or_zero(p_ho),
        "vanilla_mean_gap_pct": mean_or_zero(v_all), "vanilla_dev_gap_pct": mean_or_zero(v_dev), "vanilla_held_out_gap_pct": mean_or_zero(v_ho),
        "mean_primal_integral": mean_or_zero(primal_integrals), "mean_optimality_gap_pct": mean_or_zero(opt_gaps),
        "final_incumbent_sources": sources, "per_instance": per_inst,
    }


def _make_backend(args: argparse.Namespace, input_dir: Path, work_dir: Path) -> ExecutionBackend:
    if args.backend == "replay":
        if not args.replay_data:
            raise ValueError("--replay-data is required for --backend replay")
        return ReplayBackend(Path(args.replay_data))
    if args.backend == "local":
        gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else [0]
        return LocalCuOptBackend(
            driver_script=input_dir / "code/solve.py", instances_dir=Path(args.instances_dir),
            output_root=work_dir / "runs", num_cpu_threads=args.threads, python_executable=args.python,
            gpus=gpus, cuopt_cli_path=Path(args.cuopt_cli).resolve() if args.cuopt_cli else None,
        )
    if args.backend == "slurm":
        return SlurmBackend(
            driver_script=input_dir / "code/solve.py", instances_dir=Path(args.instances_dir),
            output_root=work_dir / "runs", cpus_per_task=args.threads,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def _resolve_repo(arg: str | None) -> Path | None:
    if arg:
        return Path(arg).resolve()
    local = Path.cwd() / "cuopt"
    return local.resolve() if (local / ".git").exists() else None


def run_full_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    work = Path(args.output_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    in_dir = work / "ablation-input"
    opt_path = lambda v: Path(v).resolve() if v else None

    intake_info = ingest_handoff(
        Path(args.handoff).resolve(), in_dir,
        opt_path(args.ablation_config), opt_path(args.ablation_instances),
        opt_path(args.regression_config), opt_path(args.regression_instances),
    )
    if not intake_info["validation"]["valid"]:
        raise RuntimeError(f"Input directory invalid: {intake_info['validation']}")

    cmap = load_component_map(Path(args.component_map).resolve())
    patch_path, scfg_path, repo = in_dir / "code/patch.diff", in_dir / "code/solver_config.yaml", _resolve_repo(args.cuopt_repo)
    comps, cov = (
        decompose_with_rules(patch_path, cmap, Path(args.rules).resolve(), scfg_path)
        if args.rules else decompose_auto(patch_path, cmap, scfg_path, base_repo=repo)
    )
    if not cov["exhaustive"]:
        raise RuntimeError(f"Coverage FAILED: {cov['uncovered_count']} uncovered, {cov['overlapping_count']} overlapping")

    base_file = in_dir / "code/base_commit.txt"
    base_meta = parse_base_commit_file(base_file) if base_file.exists() else {}
    upstream = check_upstream_symbols(comps, repo, patch_path=patch_path, base_commit=base_meta.get("commit"))
    write_coverage_report(comps, cov, work / "coverage_report.md")
    write_triage_table(comps, cov, work / "triage_table.md")

    toggle_plan = materialize_toggle_artifacts(patch_path, comps, work / "toggle_build", default_cuopt_repo=repo, base_commit_path=base_file if base_file.exists() else None)

    load_y = lambda rel: yaml.safe_load((in_dir / rel).read_text(encoding="utf-8"))
    abl_cfg, abl_inst, links = load_y("ablation_config/ablation_config.yaml"), load_y("ablation_config/ablation_instances.yaml"), load_y("instances/instance_links.yaml")
    reg_cfg, reg_inst = load_y("regression_config/regression_config.yaml"), load_y("regression_config/regression_instances.yaml")

    reg = MetricRegistry()
    if abl_cfg.get("custom_metrics"):
        reg.load_custom_metrics(abl_cfg["custom_metrics"])

    handoff_summary = evaluate_handoff_claims(Path(intake_info["handoff_dir"]), reg)
    (work / "handoff_verification.json").write_text(json.dumps(handoff_summary, indent=2), encoding="utf-8")

    by_name = {i["name"]: i for i in links.get("instances", [])}
    split_map, targets = {}, []
    for split in ("dev", "held_out"):
        for name in abl_inst.get(split, []):
            split_map[name] = split
            targets.append(by_name.get(name, {"name": name}))

    backend = _make_backend(args, in_dir, work)
    abl_res = run_ablation_study(comps, backend, reg, targets, abl_cfg, split_map)
    reg_res = run_regression_suite(comps, backend, reg, reg_cfg, reg_inst)
    cls_res = classify_wins(comps, abl_cfg, abl_res["noise_floor"], backend.sensitivity if isinstance(backend, ReplayBackend) else None)
    for fn, obj in (("ablation_results.json", abl_res), ("regression_results.json", reg_res), ("classifications.json", cls_res)):
        (work / fn).write_text(json.dumps(obj, indent=2), encoding="utf-8")

    assign_code_owners(comps, cmap, cuopt_repo=repo)
    pkgs = generate_review_packages(comps, patch_path, work / "review_packages")
    write_manifest(comps, work / "component_manifest.yaml")

    variant = base_meta.get("variant_id") or "candidate"
    hname = re.sub(r"\.(tar\.gz|tgz|tar)$", "", Path(args.handoff).name) or Path(intake_info["handoff_dir"]).name
    plots = generate_plots(abl_res, handoff_summary, work / "plots", variant_label=variant, repeats=abl_cfg.get("repeats"))
    write_final_ablation_report(
        components=comps, coverage=cov, handoff_summary=handoff_summary, ablation_results=abl_res,
        regression_results=reg_res, plots=plots, output_path=work / "ablation_report.md",
        backend_label=f"replay ({Path(args.replay_data).name})" if args.backend == "replay" else args.backend,
        variant_name=variant, handoff_name=hname, base_commit=base_meta.get("commit"),
    )
    return {
        "work_dir": str(work), "coverage": cov, "upstream_checks": len(upstream),
        "toggle_patches": toggle_plan["isolated_patches_count"],
        "ablation_base_gap_pct": round(abl_res["base_mean_gap_pct"], 2),
        "ablation_all_gap_pct": round(abl_res["all_mean_gap_pct"], 2),
        "regression_passed": reg_res["passed"], "review_packages": len(pkgs),
        "plots": plots, "report": str(work / "ablation_report.md"),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ablation-kit", description="Solver ablation testing toolkit (cuOpt).")
    sub = p.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Detect cuOpt repo, builds, CPUs, and idle exclusive GPUs")
    p_doc.add_argument("--cuopt-repo", default=None)

    p_init = sub.add_parser("init", help="Step 1: Initialize run_spec.yaml + minimal ablation-input/")
    src = p_init.add_mutually_exclusive_group(required=True)
    for flag, h in (("--patch", "Raw .patch/.diff file"), ("--pr", "GitHub PR number/URL"), ("--git-range", "Git range/commit"), ("--handoff", "Handoff .tar.gz or dir")):
        src.add_argument(flag, default=None, help=h)
    src.add_argument("--working-tree", action="store_true", help="Uncommitted git diff HEAD")
    p_init.add_argument("--output-dir", required=True)
    p_init.add_argument("--cuopt-repo", default=None)
    p_init.add_argument("--base-commit", default=None)
    p_init.add_argument("--mode", choices=["auto", "static", "live"], default="auto")
    p_init.add_argument("--instances", default=None)
    p_init.add_argument("--references", default=None)
    p_init.add_argument("--controls", default=None)
    p_init.add_argument("--time-limit", type=int, default=300)
    p_init.add_argument("--repeats", type=int, default=2)
    p_init.add_argument("--metric", default=None)
    p_init.add_argument("--solver-flag", action="append", default=[])
    p_init.add_argument("--autonomy", choices=["pause_at_triage", "unattended"], default="pause_at_triage")

    p_in = sub.add_parser("intake", help="Ingest structured handoff bundle into ablation-input/")
    p_in.add_argument("--handoff", required=True)
    p_in.add_argument("--output-dir", required=True)

    p_dec = sub.add_parser("decompose", help="Step 2: Decompose patch.diff into atomic components")
    for flag, req, default in (("--patch", True, None), ("--output-dir", True, None), ("--component-map", False, str(DEFAULT_MAP)), ("--rules", False, None), ("--solver-config", False, None), ("--cuopt-repo", False, None), ("--base-commit-file", False, None)):
        p_dec.add_argument(flag, required=req, default=default)

    p_bld = sub.add_parser("build", help="Step 3: Prepare isolated git worktree and/or compile cuopt_cli via ./build.sh")
    p_bld.add_argument("--run-spec", required=True, help="Path to run_spec.yaml")
    p_bld.add_argument("--prepare", action="store_true", help="Create isolated worktree, install toggles header, apply patch")
    p_bld.add_argument("--compile", action="store_true", help="Compile cuopt_cli via ./build.sh (or --build-cmd)")
    p_bld.add_argument("--toggle-header", default=None)
    p_bld.add_argument("--worktree-dir", default=None)
    p_bld.add_argument("--build-dir", default=None)
    p_bld.add_argument("--build-cmd", default=None)
    p_bld.add_argument("--dry-run", action="store_true")

    p_smk = sub.add_parser("smoke", help="Step 3 Gate B: Deterministic ALL_OFF/ALL_ON/mode smoke test")
    p_smk.add_argument("--run-spec", required=True)
    p_smk.add_argument("--instance", required=True, help="Fast deterministic .mps/.lp smoke instance")
    p_smk.add_argument("--cuopt-cli", default=None)
    p_smk.add_argument("--time-limit", type=int, default=30)
    p_smk.add_argument("--work-limit", type=float, default=50.0)
    p_smk.add_argument("--gpu", type=int, default=None)

    p_exe = sub.add_parser("execute", help="Step 4: Run adaptive 2-stage live GPU ablation + controls")
    p_exe.add_argument("--run-spec", required=True, help="Path to run_spec.yaml")
    p_exe.add_argument("--manifest", default=None, help="Path to component_manifest.yaml (auto-located if omitted)")
    p_exe.add_argument("--stage1-instances", type=int, default=5)
    p_exe.add_argument("--top-k", type=int, default=3)
    p_exe.add_argument("--no-stage1", action="store_true")
    p_exe.add_argument("--stage1-only", action="store_true")
    p_exe.add_argument("--strategy", choices=["greedy", "add_one", "drop_one"], default="greedy", help="Screening strategy: greedy (Fawcett-Hoos forward rounds), add_one, or drop_one")
    p_exe.add_argument("--max-rounds", type=int, default=3, help="Max greedy forward rounds (default 3, early-stops at >=95% recovery)")
    p_exe.add_argument("--allow-shared-gpu", action="store_true")

    p_rep = sub.add_parser("report", help="Step 5: Generate SUMMARY.md, plots, owners, and winning_components.diff")
    p_rep.add_argument("--run-spec", required=True, help="Path to run_spec.yaml")
    p_rep.add_argument("--manifest", default=None)
    p_rep.add_argument("--component-map", default=str(DEFAULT_MAP))

    p_spl = sub.add_parser("split-prs", help="Step 6: Split changes into reviewable layer-separated PRs, bug audit, and local branches")
    p_spl.add_argument("--run-spec", required=True, help="Path to run_spec.yaml")
    p_spl.add_argument("--manifest", default=None)
    p_spl.add_argument("--scope", choices=["auto", "winners", "all_clean"], default="auto")
    p_spl.add_argument("--no-branches", action="store_true", help="Export PR patch folders only without local git branches")

    p_ev = sub.add_parser("evaluate-handoff", help="Verify external handoff logs & results")
    p_ev.add_argument("--handoff", required=True)

    p_all = sub.add_parser("run-all", help="Run full ablation pipeline")
    p_all.add_argument("--handoff", required=True)
    p_all.add_argument("--output-dir", required=True)
    p_all.add_argument("--component-map", default=str(DEFAULT_MAP))
    for opt in ("--rules", "--ablation-config", "--ablation-instances", "--regression-config", "--regression-instances", "--replay-data", "--python", "--cuopt-cli", "--cuopt-repo"):
        p_all.add_argument(opt, default=None)
    p_all.add_argument("--backend", choices=["replay", "local", "slurm"], default="replay")
    p_all.add_argument("--instances-dir", default="/opt/benchmark/instances")
    p_all.add_argument("--threads", type=int, default=24)
    p_all.add_argument("--gpus", default="0")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    opt = lambda v: Path(v).resolve() if v else None

    if args.command == "doctor":
        print(json.dumps(detect_environment(cuopt_repo=opt(args.cuopt_repo)), indent=2))
        return 0
    if args.command == "init":
        info = init_run_spec(
            output_dir=Path(args.output_dir).resolve(), patch_file=opt(args.patch), pr=args.pr,
            git_range=args.git_range, working_tree=args.working_tree, handoff=opt(args.handoff),
            cuopt_repo=opt(args.cuopt_repo), explicit_base=args.base_commit, mode=args.mode,
            instances_source=args.instances, references_path=opt(args.references), controls_source=args.controls,
            time_limit_seconds=args.time_limit, repeats=args.repeats, metric=args.metric,
            solver_flags=args.solver_flag, autonomy=args.autonomy,
        )
        print(json.dumps(info, indent=2))
        return 0 if info["ready"] else 2
    if args.command == "intake":
        print(json.dumps(ingest_handoff(Path(args.handoff).resolve(), Path(args.output_dir).resolve()), indent=2))
        return 0
    if args.command == "decompose":
        out = Path(args.output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        cmap, patch, scfg, repo = load_component_map(Path(args.component_map).resolve()), Path(args.patch).resolve(), opt(args.solver_config), _resolve_repo(args.cuopt_repo)
        comps, cov = decompose_with_rules(patch, cmap, Path(args.rules).resolve(), scfg) if args.rules else decompose_auto(patch, cmap, scfg, base_repo=repo)
        base_file = opt(args.base_commit_file)
        base_meta = parse_base_commit_file(base_file) if (base_file and base_file.exists()) else {}
        check_upstream_symbols(comps, repo, patch_path=patch, base_commit=base_meta.get("commit"))
        write_manifest(comps, out / "component_manifest.yaml")
        write_coverage_report(comps, cov, out / "coverage_report.md")
        write_triage_table(comps, cov, out / "triage_table.md")
        materialize_toggle_artifacts(patch, comps, out / "toggle_build", default_cuopt_repo=repo, base_commit_path=base_file)
        print(json.dumps(cov, indent=2))
        return 0 if cov["exhaustive"] else 1
    if args.command == "build":
        spec_p = Path(args.run_spec).resolve()
        res: dict[str, Any] = {}
        do_prep = args.prepare or (not args.prepare and not args.compile)
        do_comp = args.compile or (not args.prepare and not args.compile)
        if do_prep:
            res["prepare"] = prepare_worktree(spec_p, toggle_header=opt(args.toggle_header), worktree_dir=opt(args.worktree_dir))
        if do_comp:
            res["compile"] = compile_toggle_build(spec_p, build_dir=opt(args.build_dir), build_cmd=args.build_cmd, dry_run=args.dry_run)
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "smoke":
        rep = run_gate_b_smoke(
            Path(args.run_spec).resolve(), Path(args.instance).resolve(),
            cuopt_cli=opt(args.cuopt_cli), time_limit=args.time_limit, work_limit=args.work_limit, gpu_id=args.gpu,
        )
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1
    if args.command == "execute":
        from ablation_kit.decomposer import load_manifest
        from ablation_kit.intake import discover_instances

        spec_p = Path(args.run_spec).resolve()
        spec = yaml.safe_load(spec_p.read_text(encoding="utf-8"))
        work = spec_p.parent
        comps = load_manifest(work, manifest_path=opt(args.manifest), required=True)
        links = yaml.safe_load((work / "ablation-input/instances/instance_links.yaml").read_text(encoding="utf-8"))
        insts = links.get("instances", [])
        ctrl_src = spec.get("controls", {}).get("source")
        ctrls = discover_instances(ctrl_src)["instances"] if ctrl_src else []
        rcfg, bcfg = spec["run_config"], spec["build"]
        backend = LocalCuOptBackend(
            driver_script=work / "ablation-input/code/solve.py",
            instances_dir=None,
            output_root=work / "results/raw",
            num_cpu_threads=int(rcfg.get("threads_per_gpu", 16)),
            gpus=rcfg.get("gpus") or [0],
            cuopt_cli_path=Path(bcfg["cuopt_cli"]).resolve() if bcfg.get("cuopt_cli") else None,
            ld_library_path=bcfg.get("ld_library_path"),
            solver_flags=rcfg.get("solver_flags", []),
            enforce_exclusive_gpu=not args.allow_shared_gpu,
        )
        res = run_live_two_stage(
            comps, backend, insts, output_dir=work / "results",
            time_limit=float(rcfg.get("time_limit_seconds", 300)),
            repeats=int(rcfg.get("repeats", 2)),
            stage1_instances=args.stage1_instances,
            top_k=args.top_k,
            no_stage1=args.no_stage1,
            stage1_only=args.stage1_only,
            strategy=args.strategy,
            max_rounds=args.max_rounds,
            controls=ctrls,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "report":
        res = generate_live_report(
            Path(args.run_spec).resolve(),
            manifest_path=opt(args.manifest),
            component_map_path=opt(args.component_map),
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "split-prs":
        from ablation_kit.pr_splitter import materialize_pr_splits

        res = materialize_pr_splits(
            Path(args.run_spec).resolve(),
            manifest_path=opt(args.manifest),
            scope=args.scope,
            create_branches=not args.no_branches,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "evaluate-handoff":
        print(json.dumps(evaluate_handoff_claims(Path(args.handoff).resolve(), MetricRegistry()), indent=2))
        return 0
    if args.command == "run-all":
        print(json.dumps(run_full_pipeline(args), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
