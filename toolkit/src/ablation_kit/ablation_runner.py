"""Step 3: Ablation runs — A/A noise floor, single-feature triage, Fawcett-Hoos group path
with racing, leave-one-out inside top groups, combination confirmation, and cumulative curve.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from typing import Any

import numpy as np

from ablation_kit.backends import ExecutionBackend
from ablation_kit.metrics import (
    MetricRegistry,
    paired_bootstrap_ci,
    racing_screen_candidates,
    summarize_records_by_instance,
    win_tie_loss,
)
from ablation_kit.models import Component, RunRecord


def _group_dependency_map(components: list[Component]) -> dict[str, set[str]]:
    comp_to_group = {c.id: c.group for c in components if c.layer == "native"}
    deps: dict[str, set[str]] = defaultdict(set)
    for c in components:
        if c.layer != "native" or c.triage_status != "include":
            continue
        deps.setdefault(c.group, set())
        for d in c.depends_on:
            dg = comp_to_group.get(d)
            if dg and dg != c.group and dg in {x.group for x in components if x.triage_status == "include"}:
                deps[c.group].add(dg)
    return deps


def _paired_deltas(
    base_summary: dict[str, Any],
    arm_summary: dict[str, Any],
    direction: str = "minimize",
) -> list[float]:
    """Compute paired per-instance improvement of arm over base (clustered by instance).

    Positive value ALWAYS means arm improves over base. Pairing at the instance level avoids
    treating repeats of the same instance as independent samples in bootstrap CIs.
    """
    b_inst = base_summary["inst_means"]
    a_inst = arm_summary["inst_means"]
    return [
        (b_inst[i] - a_inst[i]) if direction == "minimize" else (a_inst[i] - b_inst[i])
        for i in sorted(set(b_inst) & set(a_inst))
    ]


def _classify_sign(contribution: float, ci_low: float, ci_high: float, noise_floor: float) -> str:
    if abs(contribution) <= noise_floor:
        return "indistinguishable_from_zero"
    if contribution > noise_floor and ci_low > 0:
        return "helps"
    if contribution < -noise_floor and ci_high < 0:
        return "hurts"
    # Effect exceeds noise floor but CI straddles zero
    return "helps" if contribution > 1.5 * noise_floor else ("hurts" if contribution < -1.5 * noise_floor else "indistinguishable_from_zero")


def run_ablation_study(
    components: list[Component],
    backend: ExecutionBackend,
    registry: MetricRegistry,
    instances: list[dict[str, Any]],
    ablation_config: dict[str, Any],
    split_map: dict[str, str],
) -> dict[str, Any]:
    """Execute Step 3 end-to-end and populate each component's `.ablation` field."""
    primary_cfg = ablation_config.get("primary_metric", {})
    primary_metric = primary_cfg.get("name", "primal_gap_to_reference")
    direction = primary_cfg.get("direction", "minimize")
    time_limit = float(ablation_config.get("time_limit_seconds", 300))
    repeats = int(ablation_config.get("repeats", 3))
    budget_gpu_hours = float(ablation_config.get("compute_budget_gpu_hours", 200.0))

    native = [c for c in components if c.layer == "native"]
    included = [c for c in native if c.triage_status == "include"]
    all_native_ids = {c.id for c in native}

    all_records: dict[str, list[RunRecord]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    gpu_hours_spent = 0.0

    def execute_arm(
        arm_name: str,
        enabled_ids: set[str],
        mode_overrides: dict[str, str] | None = None,
        inst_subset: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        nonlocal gpu_hours_spent
        if arm_name in arm_summaries and inst_subset is None:
            return arm_summaries[arm_name]
        run_insts = inst_subset or instances
        recs = backend.run_arm(
            arm_name=arm_name,
            components=components,
            enabled_ids=enabled_ids,
            instances=run_insts,
            time_limit=time_limit,
            repeats=repeats,
            settings_mode="claimed",
            mode_overrides=mode_overrides,
            split_map=split_map,
            instance_class=ablation_config.get("instance_class", "target"),
        )
        gpu_hours_spent += len(recs) * (time_limit / 3600.0)
        summary = summarize_records_by_instance(recs, registry, primary_metric)
        if inst_subset is None:
            all_records[arm_name] = recs
            arm_summaries[arm_name] = summary
        return summary

    # ------------------------------------------------------------------
    # Step 3a: Noise floor (A/A test) and Total Gain (base vs all)
    # ------------------------------------------------------------------
    base_summary = execute_arm("base", set())
    base_aa_summary = execute_arm("base_aa", set())
    all_summary = execute_arm("all", all_native_ids)

    aa_deltas = _paired_deltas(base_summary, base_aa_summary, direction=direction)
    aa_mean_diff = abs(float(np.mean(aa_deltas))) if aa_deltas else 0.0
    # Repeat-to-repeat noise floor: standard error of a 3-repeat instance mean on base
    # scaled for the paired comparison against base (sqrt(2) * repeat_std / sqrt(repeats))
    base_repeat_se = base_summary["mean_repeat_std"] / math.sqrt(max(1, repeats))
    configured_noise = ablation_config.get("noise_threshold", "auto")
    if isinstance(configured_noise, (int, float)):
        noise_floor = float(configured_noise)
    else:
        noise_floor = max(aa_mean_diff, math.sqrt(2.0) * base_repeat_se, 0.002)

    total_gain_deltas = _paired_deltas(base_summary, all_summary, direction=direction)
    total_gain, total_ci_lo, total_ci_hi = paired_bootstrap_ci(total_gain_deltas)

    # ------------------------------------------------------------------
    # Step 3b: Group Ranking via Fawcett & Hoos (2016) Greedy Forward Path + Racing
    # ------------------------------------------------------------------
    groups: dict[str, list[Component]] = defaultdict(list)
    for c in included:
        groups[c.group].append(c)
    group_deps = _group_dependency_map(components)

    active_groups: list[str] = []
    active_ids: set[str] = set()
    current_summary = base_summary
    group_path: list[dict[str, Any]] = []
    remaining_groups = set(groups.keys())

    while remaining_groups and gpu_hours_spent < budget_gpu_hours:
        eligible = [g for g in sorted(remaining_groups) if group_deps.get(g, set()).issubset(set(active_groups))]
        if not eligible:
            eligible = sorted(remaining_groups)

        # Racing on first 5 instances when >= 3 candidates
        race_dropped: set[str] = set()
        if len(eligible) >= 3 and len(instances) >= 5:
            race_scores: dict[str, list[float]] = {}
            for g in eligible:
                cand_ids = active_ids | {c.id for c in groups[g]}
                probe_sum = execute_arm(f"path_probe_{'+'.join(active_groups + [g])}", cand_ids, inst_subset=instances[:5])
                race_scores[g] = [probe_sum["inst_means"][i["name"]] for i in instances[:5] if i["name"] in probe_sum["inst_means"]]
            race_dropped = set(racing_screen_candidates(race_scores, direction=direction, min_instances=5))

        best_group: str | None = None
        best_gain = -float("inf")
        best_summary: dict[str, Any] | None = None
        round_evals: dict[str, float] = {}

        for g in eligible:
            if g in race_dropped:
                continue
            cand_ids = active_ids | {c.id for c in groups[g]}
            arm_name = f"group_path_{len(active_groups)+1}_{g}"
            cand_summary = execute_arm(arm_name, cand_ids)
            deltas = _paired_deltas(current_summary, cand_summary, direction=direction)
            gain = float(np.mean(deltas)) if deltas else 0.0
            round_evals[g] = gain
            if gain > best_gain:
                best_gain = gain
                best_group = g
                best_summary = cand_summary

        assert best_group is not None and best_summary is not None
        deltas = _paired_deltas(current_summary, best_summary, direction=direction)
        mean_g, ci_lo, ci_hi = paired_bootstrap_ci(deltas)
        active_groups.append(best_group)
        active_ids |= {c.id for c in groups[best_group]}
        remaining_groups.remove(best_group)
        current_summary = best_summary

        group_path.append(
            {
                "step": len(active_groups),
                "group": best_group,
                "components": [c.id for c in groups[best_group]],
                "contribution": mean_g,
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                "cumulative_score": best_summary["mean"],
                "raced_out": sorted(race_dropped),
            }
        )

    # ------------------------------------------------------------------
    # Step 3c: Single-Feature Add-One-In Arms (incl. Variant Modes) + LOO inside Top Groups
    # ------------------------------------------------------------------
    single_arm_table: list[dict[str, Any]] = []
    component_results: dict[str, dict[str, Any]] = {}

    # Always include base and all in the single-arm comparison table (mirrors OpenAI Heuristic.txt!)
    def _arm_row(label: str, comp_id: str | None, summary: dict[str, Any], block_num: int | None = None) -> dict[str, Any]:
        wins, ties, losses = win_tie_loss(summary["inst_means"], base_summary["inst_means"], direction=direction)
        deltas = _paired_deltas(base_summary, summary, direction=direction)
        contrib, ci_lo, ci_hi = paired_bootstrap_ci(deltas)
        # Dev vs Held-out breakdown
        dev_deltas = [
            (base_summary["inst_means"][i] - summary["inst_means"][i])
            for i in summary["inst_means"]
            if split_map.get(i) == "dev" and i in base_summary["inst_means"]
        ]
        ho_deltas = [
            (base_summary["inst_means"][i] - summary["inst_means"][i])
            for i in summary["inst_means"]
            if split_map.get(i) == "held_out" and i in base_summary["inst_means"]
        ]
        dev_base_vals = [
            base_summary["inst_means"][i]
            for i in summary["inst_means"]
            if split_map.get(i) == "dev" and i in base_summary["inst_means"]
        ]
        ho_base_vals = [
            base_summary["inst_means"][i]
            for i in summary["inst_means"]
            if split_map.get(i) == "held_out" and i in base_summary["inst_means"]
        ]
        return {
            "arm": label,
            "component_id": comp_id,
            "block_number": block_num,
            "mean_gap_pct": summary["mean"] * 100.0,
            "median_gap_pct": summary["median"] * 100.0,
            "max_gap_pct": summary["max"] * 100.0,
            "wins_vs_base": wins,
            "ties_vs_base": ties,
            "losses_vs_base": losses,
            "n_instances": summary["n_instances"],
            "mean_repeat_std_pct": summary["mean_repeat_std"] * 100.0,
            "max_repeat_std_pct": summary["max_repeat_std"] * 100.0,
            "contribution": contrib,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "dev_contribution": float(np.mean(dev_deltas)) if dev_deltas else float("nan"),
            "held_out_contribution": float(np.mean(ho_deltas)) if ho_deltas else float("nan"),
            "dev_base_mean": float(np.mean(dev_base_vals)) if dev_base_vals else float("nan"),
            "held_out_base_mean": float(np.mean(ho_base_vals)) if ho_base_vals else float("nan"),
            "incumbent_sources": summary["incumbent_sources"],
        }

    single_arm_table.append(_arm_row("all", None, all_summary))
    single_arm_table.append(_arm_row("base", None, base_summary))

    for c in included:
        if gpu_hours_spent >= budget_gpu_hours:
            # Budget exhausted: fall back to group contribution
            grp_entry = next((g for g in group_path if g["group"] == c.group), None)
            grp_contrib = grp_entry["contribution"] if grp_entry else 0.0
            component_results[c.id] = {
                "contribution": grp_contrib,
                "ci_low": grp_entry["ci_low"] if grp_entry else 0.0,
                "ci_high": grp_entry["ci_high"] if grp_entry else 0.0,
                "snr": grp_contrib / max(noise_floor, 1e-9),
                "contribution_per_100_lines": grp_contrib / max(1, c.lines_added + c.lines_removed) * 100.0,
                "sign": _classify_sign(grp_contrib, grp_contrib, grp_contrib, noise_floor),
                "measured_individually": False,
                "best_arm": None,
            }
            continue

        # Evaluate each variant mode (or single default arm)
        variant_specs = c.variants if c.variants else [{"mode": "default", "label": c.id.replace("_", "-")}]
        variant_rows: list[dict[str, Any]] = []
        for vs in variant_specs:
            label = vs.get("label", c.id.replace("_", "-"))
            mode = vs.get("mode", "default")
            # Skip un-tested original replace variant of graph_lns if alongside is primary
            if c.id == "graph_lns" and mode == "replace":
                continue
            summary = execute_arm(label, {c.id}, mode_overrides={c.id: mode})
            row = _arm_row(label, c.id, summary, c.block_number)
            row["mode"] = mode
            single_arm_table.append(row)
            variant_rows.append(row)

        # Pick best variant for component ranking
        best_v = max(variant_rows, key=lambda r: r["contribution"])
        lines_changed = max(1, c.lines_added + c.lines_removed)
        contrib = best_v["contribution"]
        snr = contrib / max(noise_floor, 1e-9)
        sign = _classify_sign(contrib, best_v["ci_low"], best_v["ci_high"], noise_floor)

        # Optional LOO measurement for positive components inside top groups
        loo_contrib: float | None = None
        if sign == "helps" and gpu_hours_spent < budget_gpu_hours:
            loo_summary = execute_arm(f"loo_without_{c.id}", all_native_ids - {c.id})
            loo_deltas = _paired_deltas(loo_summary, all_summary, direction=direction)
            loo_contrib = float(np.mean(loo_deltas)) if loo_deltas else None

        component_results[c.id] = {
            "best_arm": best_v["arm"],
            "best_mode": best_v["mode"],
            "mean_gap_pct": best_v["mean_gap_pct"],
            "median_gap_pct": best_v["median_gap_pct"],
            "max_gap_pct": best_v["max_gap_pct"],
            "wins_vs_base": best_v["wins_vs_base"],
            "n_instances": best_v["n_instances"],
            "mean_repeat_std_pct": best_v["mean_repeat_std_pct"],
            "max_repeat_std_pct": best_v["max_repeat_std_pct"],
            "contribution": contrib,
            "ci_low": best_v["ci_low"],
            "ci_high": best_v["ci_high"],
            "dev_contribution": best_v["dev_contribution"],
            "held_out_contribution": best_v["held_out_contribution"],
            "dev_base_mean": best_v["dev_base_mean"],
            "held_out_base_mean": best_v["held_out_base_mean"],
            "loo_contribution": loo_contrib,
            "snr": snr,
            "contribution_per_100_lines": (contrib / lines_changed) * 100.0,
            "sign": sign,
            "measured_individually": True,
            "incumbent_sources": best_v["incumbent_sources"],
            "variants_evaluated": variant_rows,
        }

    # Sort single-arm comparison table by mean gap ascending (matches OpenAI Heuristic.txt)
    single_arm_table.sort(key=lambda r: r["mean_gap_pct"])

    # ------------------------------------------------------------------
    # Step 3d: Overall Ranking & Cumulative Recovery Curve (Combination Confirmation)
    # ------------------------------------------------------------------
    ranked_ids = sorted(
        component_results.keys(),
        key=lambda cid: component_results[cid]["contribution"],
        reverse=True,
    )
    ranked_components: list[dict[str, Any]] = []
    comp_by_id = {c.id: c for c in components}

    for rank_idx, cid in enumerate(ranked_ids, start=1):
        res = component_results[cid]
        res["rank"] = rank_idx
        comp = comp_by_id[cid]
        comp.ablation = res
        ranked_components.append({"id": cid, "block_number": comp.block_number, "title": comp.title, **res})

    # Cumulative curve: top-1, top-2 (if positive), ..., all + A/A rerun confirmation
    positive_ids = [cid for cid in ranked_ids if component_results[cid]["sign"] == "helps"]
    cumulative_curve: list[dict[str, Any]] = [
        {
            "k": 0,
            "label": "base",
            "components": [],
            "mean_gap_pct": base_summary["mean"] * 100.0,
            "median_gap_pct": base_summary["median"] * 100.0,
            "max_gap_pct": base_summary["max"] * 100.0,
            "gain_vs_base": 0.0,
            "pct_total_gain_recovered": 0.0,
        }
    ]
    combo_ids: set[str] = set()
    for k, cid in enumerate(positive_ids[:4], start=1):
        combo_ids.add(cid)
        label = "+".join(sorted(combo_ids))
        csum = execute_arm(label, set(combo_ids))
        gain = float(np.mean(_paired_deltas(base_summary, csum, direction=direction)))
        pct_rec = (100.0 * gain / total_gain) if abs(total_gain) > 1e-9 else 0.0
        cumulative_curve.append(
            {
                "k": k,
                "label": label,
                "components": sorted(combo_ids),
                "mean_gap_pct": csum["mean"] * 100.0,
                "median_gap_pct": csum["median"] * 100.0,
                "max_gap_pct": csum["max"] * 100.0,
                "gain_vs_base": gain,
                "pct_total_gain_recovered": pct_rec,
                "repeat_means_pct": _per_repeat_means(all_records.get(label, []), registry, primary_metric),
            }
        )

    # Always append 'all' as 100% reference point
    cumulative_curve.append(
        {
            "k": len(native),
            "label": "all",
            "components": sorted(all_native_ids),
            "mean_gap_pct": all_summary["mean"] * 100.0,
            "median_gap_pct": all_summary["median"] * 100.0,
            "max_gap_pct": all_summary["max"] * 100.0,
            "gain_vs_base": total_gain,
            "pct_total_gain_recovered": 100.0,
            "repeat_means_pct": _per_repeat_means(all_records.get("all", []), registry, primary_metric),
        }
    )

    # Same-node A/A rerun check for top-1 component
    top1_id = positive_ids[0] if positive_ids else None
    top1_aa_label = f"{top1_id.replace('_', '-')}-r2" if top1_id else None
    top1_aa_summary = execute_arm(top1_aa_label, {top1_id}) if top1_id and top1_aa_label else None
    combination_confirmation = {
        "top_components": positive_ids,
        "top1_rerun_arm": (
            {
                "label": top1_aa_label,
                "mean_gap_pct": top1_aa_summary["mean"] * 100.0,
                "median_gap_pct": top1_aa_summary["median"] * 100.0,
                "max_gap_pct": top1_aa_summary["max"] * 100.0,
                "repeat_means_pct": _per_repeat_means(all_records.get(top1_aa_label, []), registry, primary_metric),
            }
            if top1_aa_summary and top1_aa_label
            else None
        ),
    }

    return {
        "primary_metric": primary_metric,
        "direction": direction,
        "noise_floor": noise_floor,
        "noise_floor_pct": noise_floor * 100.0,
        "aa_mean_diff_pct": aa_mean_diff * 100.0,
        "base_mean_gap_pct": base_summary["mean"] * 100.0,
        "all_mean_gap_pct": all_summary["mean"] * 100.0,
        "total_gain": total_gain,
        "total_gain_pct": total_gain * 100.0,
        "total_gain_ci_pct": [total_ci_lo * 100.0, total_ci_hi * 100.0],
        "gpu_hours_estimated": round(gpu_hours_spent, 2),
        "compute_budget_gpu_hours": budget_gpu_hours,
        "group_path": group_path,
        "single_arm_table": single_arm_table,
        "ranked_components": ranked_components,
        "cumulative_curve": cumulative_curve,
        "combination_confirmation": combination_confirmation,
        "all_records": {k: [r.to_dict() for r in v] for k, v in all_records.items()},
    }


def _per_repeat_means(
    records: list[RunRecord],
    registry: MetricRegistry,
    metric_name: str,
) -> list[float]:
    by_rep: dict[int, list[float]] = defaultdict(list)
    for r in records:
        val = registry.evaluate(metric_name, r)
        if val is not None and math.isfinite(val):
            by_rep[r.repeat].append(val * 100.0)
    return [round(float(np.mean(by_rep[k])), 2) for k in sorted(by_rep)]


def _stratified_subset(instances: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if len(instances) <= k:
        return list(instances)
    idxs = sorted({round(i * (len(instances) - 1) / max(1, k - 1)) for i in range(k)})
    return [instances[i] for i in idxs]


def _score_arm_records(
    records: list[RunRecord],
    base_obj_by_inst: dict[str, float],
    has_references: bool,
) -> dict[str, Any]:
    """Compute per-instance primal gap % (vs reference_objective if present, else vs base)."""
    by_inst: dict[str, list[float]] = defaultdict(list)
    sources: dict[str, int] = defaultdict(int)
    failed_runs = 0
    for r in records:
        if r.status == "Failed" or (r.diagnostics and r.diagnostics.get("returncode", 0) != 0):
            failed_runs += 1
        if r.incumbent_source:
            sources[r.incumbent_source] += 1
        if r.objective is None or not math.isfinite(r.objective):
            continue
        ref = r.reference_objective if (has_references and r.reference_objective is not None) else base_obj_by_inst.get(r.instance)
        if ref is None or not math.isfinite(ref):
            continue
        gap = 100.0 * (r.objective - ref) / max(1.0, abs(ref))
        by_inst[r.instance].append(gap)

    inst_means = {k: float(np.mean(v)) for k, v in sorted(by_inst.items()) if v}
    inst_stds = {k: (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for k, v in sorted(by_inst.items()) if v}
    vals = list(inst_means.values())
    return {
        "n_instances": len(inst_means),
        "n_runs": len(records),
        "failed_runs": failed_runs,
        "mean_gap_pct": float(np.mean(vals)) if vals else float("nan"),
        "median_gap_pct": float(np.median(vals)) if vals else float("nan"),
        "max_gap_pct": float(np.max(vals)) if vals else float("nan"),
        "mean_repeat_std_pct": float(np.mean(list(inst_stds.values()))) if inst_stds else 0.0,
        "inst_means": inst_means,
        "inst_stds": inst_stds,
        "incumbent_sources": dict(sources),
    }


def run_live_two_stage(
    components: list[Component],
    backend: ExecutionBackend,
    instances: list[dict[str, Any]],
    *,
    output_dir: Path,
    time_limit: float = 300.0,
    repeats: int = 2,
    stage1_instances: int = 5,
    top_k: int = 3,
    no_stage1: bool = False,
    stage1_only: bool = False,
    strategy: str = "hybrid",
    controls: list[dict[str, Any]] | None = None,
    control_time_limit: float = 120.0,
) -> dict[str, Any]:
    """Step 4: Adaptive 2-stage live GPU ablation (Screen -> Optional LOO Synergy -> Stage 2 Confirm -> Controls)."""
    import json

    if strategy not in ("hybrid", "add_one", "drop_one"):
        raise ValueError(f"Unsupported ablation strategy '{strategy}' (expected hybrid|add_one|drop_one)")

    output_dir.mkdir(parents=True, exist_ok=True)
    native = [c for c in components if c.layer == "native"]
    included = [c for c in native if c.triage_status == "include"]
    rejected = [c for c in native if c.triage_status == "filter_rejected"]
    all_ids = {c.id for c in native}
    general_ids = {c.id for c in native if c.triage_status != "filter_rejected"}
    anchor_name = "all_general" if rejected else "all"
    anchor_ids = general_ids if rejected else all_ids

    # Build arm specs: base, all, optional all_general (only if rejected exist), + included components/variants
    arm_specs: dict[str, dict[str, Any]] = {
        "base": {"enabled": set(), "modes": {}, "component": "base"},
        "all": {"enabled": set(all_ids), "modes": {}, "component": "all"},
    }
    if rejected:
        arm_specs["all_general"] = {"enabled": set(general_ids), "modes": {}, "component": "all_general"}

    comp_arms: dict[str, list[str]] = defaultdict(list)
    for c in included:
        if c.variants:
            for v in c.variants:
                mode = v.get("mode", "default")
                aname = f"{c.id}_{mode}"
                arm_specs[aname] = {"enabled": {c.id}, "modes": {c.id: mode}, "component": c.id}
                comp_arms[c.id].append(aname)
        else:
            arm_specs[c.id] = {"enabled": {c.id}, "modes": {}, "component": c.id}
            comp_arms[c.id].append(c.id)

    has_refs = any(i.get("reference_objective") is not None for i in instances)
    total_full_solves = len(arm_specs) * len(instances) * repeats
    use_stage1 = (not no_stage1) and total_full_solves > 120 and len(instances) > stage1_instances and len(arm_specs) > 4

    def _run_suite(arm_names: list[str], inst_list: list[dict[str, Any]], reps: int, mode: str = "claimed", tl: float = time_limit, stage_label: str = "") -> dict[str, list[RunRecord]]:
        recs: dict[str, list[RunRecord]] = {}
        total_arms = len(arm_names)
        for idx, name in enumerate(arm_names, 1):
            sp = arm_specs[name]
            if stage_label:
                print(f"[{stage_label}] ({idx}/{total_arms}) running arm={name} ({len(inst_list)} inst x {reps} rep, tl={tl:.0f}s)...", file=sys.stderr, flush=True)
            recs[name] = backend.run_arm(
                arm_name=name, components=components, enabled_ids=sp["enabled"],
                instances=inst_list, time_limit=tl, repeats=reps,
                settings_mode=mode, mode_overrides=sp["modes"],
            )
            if stage_label:
                ok_objs = [r.objective for r in recs[name] if r.objective is not None and math.isfinite(r.objective)]
                print(f"[{stage_label}] ({idx}/{total_arms}) done arm={name}: {len(ok_objs)}/{len(recs[name])} valid objectives", file=sys.stderr, flush=True)
        return recs

    def _summarize(recs_by_arm: dict[str, list[RunRecord]]) -> dict[str, Any]:
        base_objs: dict[str, list[float]] = defaultdict(list)
        for r in recs_by_arm.get("base", []):
            if r.objective is not None and math.isfinite(r.objective):
                base_objs[r.instance].append(r.objective)
        base_obj_mean = {k: float(np.mean(v)) for k, v in base_objs.items()}
        summaries = {a: _score_arm_records(rs, base_obj_mean, has_refs) for a, rs in recs_by_arm.items()}
        base_s = summaries["base"]
        total_gain = base_s["mean_gap_pct"] - summaries["all"]["mean_gap_pct"]
        for a, s in summaries.items():
            deltas = [base_s["inst_means"][i] - s["inst_means"][i] for i in sorted(set(base_s["inst_means"]) & set(s["inst_means"]))]
            gain, ci_lo, ci_hi = paired_bootstrap_ci(deltas) if deltas else (0.0, 0.0, 0.0)
            wtl = win_tie_loss(s["inst_means"], base_s["inst_means"], tol=1e-4, direction="minimize")
            s.update({
                "gain_vs_base_pts": round(gain, 4),
                "ci95_pts": [round(ci_lo, 4), round(ci_hi, 4)],
                "wins_ties_losses": wtl,
                "pct_of_total_gain": round(100.0 * gain / total_gain, 2) if abs(total_gain) > 1e-6 else 0.0,
            })
        return summaries

    def _best_arm_for_comp(cid: str, ref_summary: dict[str, Any]) -> str:
        cands = comp_arms.get(cid, [cid])
        if ref_summary:
            cands = sorted(
                cands,
                key=lambda a: v if math.isfinite(v := float(ref_summary.get(a, {}).get("mean_gap_pct", float("inf")))) else float("inf"),
            )
        return cands[0]

    def _run_loo_screen(
        target_cids: list[str],
        inst_list: list[dict[str, Any]],
        anchor_recs_map: dict[str, list[RunRecord]],
    ) -> tuple[dict[str, Any], list[tuple[str, float]]]:
        loo_names: list[str] = []
        for cid in target_cids:
            lname = f"loo_without_{cid}"
            arm_specs[lname] = {"enabled": set(anchor_ids) - {cid}, "modes": {}, "component": cid}
            loo_names.append(lname)
        loo_recs = _run_suite(loo_names, inst_list, reps=1, stage_label="Stage1b-LOO")
        combined = _summarize({**anchor_recs_map, **loo_recs})
        anchor_gap = float(combined[anchor_name]["mean_gap_pct"])
        loo_summary: dict[str, Any] = {}
        ranked_losses: list[tuple[str, float]] = []
        for cid, lname in zip(target_cids, loo_names):
            entry = dict(combined[lname])
            g = float(entry.get("mean_gap_pct", float("nan")))
            loss = (g - anchor_gap) if (math.isfinite(g) and math.isfinite(anchor_gap)) else float("-inf")
            entry["dropped_component"] = cid
            entry["anchor"] = anchor_name
            entry["loo_loss_pts"] = round(loss, 4) if math.isfinite(loss) else 0.0
            loo_summary[lname] = entry
            if math.isfinite(loss):
                ranked_losses.append((cid, loss))
        ranked_losses.sort(key=lambda kv: kv[1], reverse=True)
        (output_dir / "stage1b_loo_summary.json").write_text(json.dumps(loo_summary, indent=2), encoding="utf-8")
        return loo_summary, ranked_losses

    stage1_summary: dict[str, Any] = {}
    stage1b_summary: dict[str, Any] = {}
    selected_top: list[str] = []
    synergy_arms: list[str] = []

    if use_stage1:
        s1_insts = _stratified_subset(instances, stage1_instances)
        anchors = ["base", "all"] + (["all_general"] if rejected else [])
        if strategy == "drop_one":
            anchor_recs = _run_suite(anchors, s1_insts, reps=1, stage_label="Stage1-Anchors")
            stage1_summary = _summarize(anchor_recs)
            (output_dir / "stage1_summary.json").write_text(json.dumps(stage1_summary, indent=2), encoding="utf-8")
            stage1b_summary, ranked_losses = _run_loo_screen([c.id for c in included], s1_insts, anchor_recs)
            selected_top = [_best_arm_for_comp(cid, {}) for cid, _ in ranked_losses[:top_k]]
        else:
            s1_recs = _run_suite(list(arm_specs.keys()), s1_insts, reps=1, stage_label="Stage1")
            stage1_summary = _summarize(s1_recs)
            (output_dir / "stage1_summary.json").write_text(json.dumps(stage1_summary, indent=2), encoding="utf-8")

            # Promote top-K distinct components ranked by mean_gap_pct (NaN sorts last)
            cand_arms = [a for a in arm_specs if a not in ("base", "all", "all_general")]
            cand_arms.sort(key=lambda a: v if math.isfinite(v := float(stage1_summary[a]["mean_gap_pct"])) else float("inf"))
            seen_comp: set[str] = set()
            for a in cand_arms:
                comp_id = arm_specs[a]["component"]
                if comp_id not in seen_comp:
                    selected_top.append(a)
                    seen_comp.add(comp_id)
                if len(selected_top) >= top_k:
                    break

            # Hybrid Stage 1b: if top-1 recovered < 90% of anchor's gain, run LOO from anchor to catch synergies
            if strategy == "hybrid" and selected_top and len(included) >= 2:
                anchor_gain = float(stage1_summary[anchor_name].get("gain_vs_base_pts", 0.0))
                top1_gain = float(stage1_summary[selected_top[0]].get("gain_vs_base_pts", 0.0))
                if anchor_gain > 0.5 and top1_gain < 0.90 * anchor_gain:
                    top1_cid = arm_specs[selected_top[0]]["component"]
                    rem_cids = [c.id for c in included if c.id != top1_cid]
                    anchor_recs = {k: s1_recs[k] for k in anchors}
                    stage1b_summary, ranked_losses = _run_loo_screen(rem_cids, s1_insts, anchor_recs)
                    for syn_cid, loss in ranked_losses[:2]:
                        if loss > 0.5:
                            syn_arm = _best_arm_for_comp(syn_cid, stage1_summary)
                            synergy_arms.append(syn_arm)

        if stage1_only:
            return {
                "used_stage1": True, "stage1_only": True, "strategy": strategy,
                "has_all_general": bool(rejected), "stage1_summary": stage1_summary,
                "stage1b_loo_summary": stage1b_summary, "selected_top": selected_top,
                "synergy_arms": synergy_arms,
            }
        stage2_arms = ["base", "all"] + (["all_general"] if rejected else []) + selected_top
    else:
        stage2_arms = list(arm_specs.keys())

    # Add top-2 combination arm + any LOO-discovered synergy combo with top-1
    combo_name = None
    combo_candidates = selected_top if use_stage1 else [a for a in stage2_arms if a not in ("base", "all", "all_general")]
    combo_pairs: list[tuple[str, str]] = []
    if len(combo_candidates) >= 2:
        combo_pairs.append((combo_candidates[0], combo_candidates[1]))
    if combo_candidates and synergy_arms:
        for syn_arm in synergy_arms:
            if syn_arm != combo_candidates[0] and (combo_candidates[0], syn_arm) not in combo_pairs:
                combo_pairs.append((combo_candidates[0], syn_arm))

    added_combos: list[str] = []
    for a1, a2 in combo_pairs:
        cname = f"{a1}+{a2}"
        if cname not in arm_specs:
            arm_specs[cname] = {
                "enabled": arm_specs[a1]["enabled"] | arm_specs[a2]["enabled"],
                "modes": {**arm_specs[a1]["modes"], **arm_specs[a2]["modes"]},
                "component": cname,
            }
        if cname not in stage2_arms:
            stage2_arms.append(cname)
            added_combos.append(cname)
    combo_name = added_combos[0] if added_combos else None

    s2_recs = _run_suite(stage2_arms, instances, reps=repeats, stage_label="Stage2")
    stage2_summary = _summarize(s2_recs)
    (output_dir / "stage2_summary.json").write_text(json.dumps(stage2_summary, indent=2), encoding="utf-8")

    # Controls check (default settings mode)
    controls_summary: list[dict[str, Any]] = []
    if controls:
        ctrl_arms = ["base", "all"] + added_combos[:2]
        c_recs = _run_suite(ctrl_arms, controls, reps=1, mode="default", tl=control_time_limit)
        for a, rs in c_recs.items():
            for r in rs:
                controls_summary.append({
                    "arm": a, "instance": r.instance, "status": r.status,
                    "objective": r.objective, "dual_bound": r.dual_bound, "solve_time": r.solve_time,
                })
        (output_dir / "controls_summary.json").write_text(json.dumps(controls_summary, indent=2), encoding="utf-8")

    meta = {
        "used_stage1": use_stage1,
        "strategy": strategy,
        "has_all_general": bool(rejected),
        "scoring_mode": "gap_vs_reference" if has_refs else "gap_vs_base",
        "selected_top": selected_top,
        "synergy_arms": synergy_arms,
        "combo_arm": combo_name,
        "combo_arms": added_combos,
        "arm_components": {a: sorted(sp["enabled"]) for a, sp in arm_specs.items()},
        "retired_gpus": sorted(getattr(backend, "retired_gpus", set())),
    }
    (output_dir / "execution_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        **meta,
        "stage1_summary": stage1_summary,
        "stage1b_loo_summary": stage1b_summary,
        "stage2_summary": stage2_summary,
        "controls_summary": controls_summary,
    }
