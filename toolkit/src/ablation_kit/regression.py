"""Step 4: Regression runs (claimed & default settings modes) and regression attribution."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ablation_kit.backends import ExecutionBackend
from ablation_kit.metrics import MetricRegistry, summarize_records_by_instance
from ablation_kit.models import Component


def run_regression_suite(
    components: list[Component],
    backend: ExecutionBackend,
    registry: MetricRegistry,
    regression_config: dict[str, Any],
    regression_instances: dict[str, Any],
) -> dict[str, Any]:
    """Execute Step 4: check whole patch (all-off vs all-on) under claimed & default settings.

    If any instance set regresses beyond allowed tolerances or fails a gate, runs Step 4c
    attribution to identify the responsible components.
    """
    goals = regression_config.get("goals", {})
    max_loss = float(goals.get("max_loss_per_instance_class", 0.02))
    max_fail_inc = float(goals.get("max_failure_rate_increase", 0.0))
    gates = list(goals.get("gates", ["feasibility", "status_agreement"]))
    time_limit = float(regression_config.get("time_limit_seconds", 300))
    repeats = int(regression_config.get("repeats", 3))
    primary_metric = regression_config.get("metrics", ["primal_gap_to_reference"])[0]

    native = [c for c in components if c.layer == "native"]
    all_ids = {c.id for c in native}
    included = [c for c in native if c.triage_status == "include"]

    set_results: list[dict[str, Any]] = []
    any_regression = False
    component_reg_contribs: dict[str, dict[str, Any]] = {
        c.id: {"regressed": False, "mean_delta_on_regression_sets": 0.0, "per_set": {}}
        for c in native
    }

    for iset in regression_instances.get("instance_sets", []):
        set_name = iset["name"]
        ptype = iset.get("problem_type", "MILP")
        inst_list = [dict(i, problem_type=ptype) for i in iset.get("instances", [])]
        split_map = {i["name"]: "regression" for i in inst_list}

        mode_reports: dict[str, Any] = {}
        set_regressed = False

        for mode in ("claimed", "default"):
            base_recs = backend.run_arm(
                arm_name="base",
                components=components,
                enabled_ids=set(),
                instances=inst_list,
                time_limit=time_limit,
                repeats=repeats,
                settings_mode=mode,
                split_map=split_map,
                instance_class=set_name,
            )
            all_recs = backend.run_arm(
                arm_name="all",
                components=components,
                enabled_ids=all_ids,
                instances=inst_list,
                time_limit=time_limit,
                repeats=repeats,
                settings_mode=mode,
                split_map=split_map,
                instance_class=set_name,
            )
            base_sum = summarize_records_by_instance(base_recs, registry, primary_metric)
            all_sum = summarize_records_by_instance(all_recs, registry, primary_metric)

            base_fail = registry.aggregate("mean", [registry.evaluate("failure_rate", r) for r in base_recs])
            all_fail = registry.aggregate("mean", [registry.evaluate("failure_rate", r) for r in all_recs])
            fail_increase = (all_fail - base_fail) if (math.isfinite(all_fail) and math.isfinite(base_fail)) else 0.0

            gate_results: dict[str, bool] = {}
            for g in gates:
                vals = [registry.evaluate(g, r) for r in all_recs]
                gate_results[g] = all(v is not None and v >= 1.0 for v in vals)

            # Positive loss means `all` got worse than `base` (for minimize metric)
            mean_loss = (
                (all_sum["mean"] - base_sum["mean"])
                if (math.isfinite(all_sum["mean"]) and math.isfinite(base_sum["mean"]))
                else 0.0
            )
            passed = (
                mean_loss <= max_loss
                and fail_increase <= max_fail_inc
                and all(gate_results.values())
            )
            if not passed:
                set_regressed = True
                any_regression = True

            per_instance = {}
            for inst in inst_list:
                n = inst["name"]
                b_val = base_sum["inst_means"].get(n)
                a_val = all_sum["inst_means"].get(n)
                a_times = [r.solve_time for r in all_recs if r.instance == n and r.solve_time is not None]
                a_statuses = [r.status for r in all_recs if r.instance == n]
                per_instance[n] = {
                    "base_gap_pct": round(b_val * 100.0, 3) if b_val is not None else None,
                    "all_gap_pct": round(a_val * 100.0, 3) if a_val is not None else None,
                    "delta_pct": round((a_val - b_val) * 100.0, 3) if (a_val is not None and b_val is not None) else None,
                    "mean_solve_time_s": round(float(np.mean(a_times)), 1) if a_times else None,
                    "statuses": a_statuses,
                }

            mode_reports[mode] = {
                "passed": passed,
                "base_mean": base_sum["mean"],
                "all_mean": all_sum["mean"],
                "mean_loss": mean_loss,
                "mean_loss_pct": mean_loss * 100.0,
                "max_allowed_loss_pct": max_loss * 100.0,
                "failure_rate_increase": fail_increase,
                "gates": gate_results,
                "per_instance": per_instance,
            }

            # Also record per-component regression check for top included components
            for c in included:
                c_recs = backend.run_arm(
                    arm_name=c.id.replace("_", "-"),
                    components=components,
                    enabled_ids={c.id},
                    instances=inst_list,
                    time_limit=time_limit,
                    repeats=repeats,
                    settings_mode=mode,
                    split_map=split_map,
                    instance_class=set_name,
                )
                c_sum = summarize_records_by_instance(c_recs, registry, primary_metric)
                c_delta = (
                    (base_sum["mean"] - c_sum["mean"])
                    if (math.isfinite(base_sum["mean"]) and math.isfinite(c_sum["mean"]))
                    else 0.0
                )
                component_reg_contribs[c.id]["per_set"][f"{set_name}:{mode}"] = c_delta
                if -c_delta > max_loss:
                    component_reg_contribs[c.id]["regressed"] = True

        attribution: list[dict[str, Any]] = []
        if set_regressed:
            # Step 4c: Leave-one-out attribution over included components on the regressing set
            for c in included:
                loo_recs = backend.run_arm(
                    arm_name=f"reg_loo_{c.id}",
                    components=components,
                    enabled_ids=all_ids - {c.id},
                    instances=inst_list,
                    time_limit=time_limit,
                    repeats=repeats,
                    settings_mode="claimed",
                    split_map=split_map,
                    instance_class=set_name,
                )
                loo_sum = summarize_records_by_instance(loo_recs, registry, primary_metric)
                all_mean = mode_reports["claimed"]["all_mean"]
                # Positive attribution means removing `c` reduced the regression loss
                attrib = all_mean - loo_sum["mean"]
                attribution.append({"component_id": c.id, "regression_caused": attrib})
                if attrib > max_loss * 0.25:
                    component_reg_contribs[c.id]["regressed"] = True
            attribution.sort(key=lambda x: x["regression_caused"], reverse=True)

        set_results.append(
            {
                "name": set_name,
                "problem_type": ptype,
                "passed": not set_regressed,
                "modes": mode_reports,
                "attribution": attribution,
            }
        )

    # Write regression results onto every component manifest entry
    for c in native:
        entry = component_reg_contribs[c.id]
        vals = list(entry["per_set"].values())
        entry["mean_delta_on_regression_sets"] = float(np.mean(vals)) if vals else 0.0
        c.regression = entry

    return {
        "passed": not any_regression,
        "any_regression": any_regression,
        "instance_sets": set_results,
    }
