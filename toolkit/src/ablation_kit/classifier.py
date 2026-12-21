"""Step 5: Classify each positive, non-regressing win and attach fragility flags."""

from __future__ import annotations

import math
from typing import Any

from ablation_kit.models import Component


def classify_wins(
    components: list[Component],
    ablation_config: dict[str, Any],
    noise_floor: float,
    sensitivity_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Classify each component with positive Step 3 contribution and no Step 4 regression.

    Classes (from ablation_testing.md Step 5):
      - general_win: positive contribution on regression sets as well as target family
      - structure_specific_win: gain on target family only, survives held-out and perturbed copies
      - instance_specific_win: gain shrinks on held-out or perturbed instances below thresholds
      - unclear: too little evidence (unmeasured individually, few held-out, or wide CIs)

    Fragile flag: added if constant at 0.5x/2x loses > fragile_if_gain_drop_over share of gain,
    or gain collapses under alternate time limit / thread count, or high repeat-to-repeat variance.
    """
    cls_cfg = ablation_config.get("classification", {})
    min_gen_ratio = float(cls_cfg.get("min_generalization_ratio", 0.7))
    min_perturbed = float(cls_cfg.get("min_gain_retained_perturbed", 0.7))
    fragile_drop = float(cls_cfg.get("fragile_if_gain_drop_over", 0.5))
    sens_map = sensitivity_data or {}

    results: list[dict[str, Any]] = []
    for c in components:
        if c.layer != "native":
            continue
        abl = c.ablation
        reg = c.regression or {}

        # Components not winning beyond noise floor or regressing are recorded cleanly
        if not abl:
            c.classification = {
                "eligible": False,
                "win_class": "not_evaluated",
                "fragile": False,
                "fragile_reasons": [],
                "reason": f"Skipped in Step 3 (triage_status={c.triage_status})",
            }
            results.append({"id": c.id, **c.classification})
            continue

        if abl.get("sign") != "helps":
            c.classification = {
                "eligible": False,
                "win_class": "no_win" if abl.get("sign") == "indistinguishable_from_zero" else "harmful",
                "fragile": False,
                "fragile_reasons": [],
                "reason": f"Step 3 sign={abl.get('sign')} (contribution={abl.get('contribution', 0)*100:+.2f}%, noise={noise_floor*100:.2f}%)",
            }
            results.append({"id": c.id, **c.classification})
            continue

        if reg.get("regressed", False):
            c.classification = {
                "eligible": False,
                "win_class": "regressing",
                "fragile": True,
                "fragile_reasons": ["Caused regression in Step 4"],
                "reason": "Excluded from win classification due to Step 4 regression",
            }
            results.append({"id": c.id, **c.classification})
            continue

        # Eligible positive non-regressing component -> evaluate Step 5 checks
        dev_c = abl.get("dev_contribution", float("nan"))
        ho_c = abl.get("held_out_contribution", float("nan"))
        dev_base = abl.get("dev_base_mean", float("nan"))
        ho_base = abl.get("held_out_base_mean", float("nan"))

        if math.isfinite(dev_c) and abs(dev_c) > 1e-6 and math.isfinite(ho_c):
            raw_gen_ratio = ho_c / dev_c
        else:
            raw_gen_ratio = float("nan")

        # Headroom-normalized generalization ratio: fraction of base gap closed on held-out
        # divided by fraction of base gap closed on dev. Prevents false overfitting flags when
        # held-out instances start with smaller baseline gaps than dev instances.
        if (
            math.isfinite(dev_base)
            and math.isfinite(ho_base)
            and abs(dev_base) > 1e-6
            and abs(ho_base) > 1e-6
            and math.isfinite(dev_c)
            and abs(dev_c) > 1e-6
            and math.isfinite(ho_c)
        ):
            norm_gen_ratio = (ho_c / ho_base) / (dev_c / dev_base)
        else:
            norm_gen_ratio = raw_gen_ratio

        gen_ratio = (
            max(raw_gen_ratio, norm_gen_ratio)
            if (math.isfinite(raw_gen_ratio) and math.isfinite(norm_gen_ratio))
            else raw_gen_ratio
        )

        reg_gain = float(reg.get("mean_delta_on_regression_sets", 0.0))
        comp_sens = sens_map.get(c.id, {})
        perturbed_retained = comp_sens.get("gain_retained_perturbed")
        const_max_drop = comp_sens.get("max_constant_gain_drop")
        alt_cond_retained = comp_sens.get("gain_retained_alt_conditions")

        ci_lo = abl.get("ci_low", 0.0)
        ci_hi = abl.get("ci_high", 0.0)
        contrib = abl.get("contribution", 0.0)
        ci_width = abs(ci_hi - ci_lo)
        measured_indiv = bool(abl.get("measured_individually", False))

        # Determine class
        if not measured_indiv or not math.isfinite(gen_ratio) or (ci_lo <= 0 and ci_width > abs(contrib) * 2.0):
            win_class = "unclear"
            reason = "Insufficient individual evidence or wide confidence interval spanning zero."
        elif reg_gain > noise_floor:
            win_class = "general_win"
            reason = f"Improves both target family (gen_ratio={gen_ratio:.2f}) and regression sets (+{reg_gain*100:.2f}%)."
        elif gen_ratio >= min_gen_ratio and (perturbed_retained is None or perturbed_retained >= min_perturbed):
            win_class = "structure_specific_win"
            reason = (
                f"Strong gain on target family generalizing to held-out (gen_ratio={gen_ratio:.2f}"
                + (f", perturbed_retained={perturbed_retained:.2f}" if perturbed_retained is not None else "")
                + "); neutral on control regression sets."
            )
        else:
            win_class = "instance_specific_win"
            reason = (
                f"Gain degrades on held-out or perturbed instances (gen_ratio={gen_ratio:.2f}"
                + (f", perturbed_retained={perturbed_retained:.2f}" if perturbed_retained is not None else "")
                + ")."
            )

        # Fragility checks
        fragile_reasons: list[str] = []
        if const_max_drop is not None and const_max_drop > fragile_drop:
            fragile_reasons.append(
                f"Constant sensitivity: 0.5x/2x constant loses {const_max_drop*100:.0f}% of gain (> {fragile_drop*100:.0f}%)"
            )
        if alt_cond_retained is not None and (1.0 - alt_cond_retained) > fragile_drop:
            fragile_reasons.append(
                f"Condition sensitivity: alternate time/thread budget retains only {alt_cond_retained*100:.0f}% of gain"
            )
        max_rep_std = abl.get("max_repeat_std_pct", 0.0)
        if max_rep_std > 10.0:
            fragile_reasons.append(
                f"Erratic repeat-to-repeat variance (max per-instance std = {max_rep_std:.1f} percentage points)"
            )

        c.classification = {
            "eligible": True,
            "win_class": win_class,
            "fragile": len(fragile_reasons) > 0,
            "fragile_reasons": fragile_reasons,
            "evidence": {
                "generalization_ratio": round(gen_ratio, 3) if math.isfinite(gen_ratio) else None,
                "raw_generalization_ratio": round(raw_gen_ratio, 3) if math.isfinite(raw_gen_ratio) else None,
                "normalized_generalization_ratio": round(norm_gen_ratio, 3) if math.isfinite(norm_gen_ratio) else None,
                "dev_contribution_pct": round(dev_c * 100.0, 3) if math.isfinite(dev_c) else None,
                "held_out_contribution_pct": round(ho_c * 100.0, 3) if math.isfinite(ho_c) else None,
                "regression_gain_pct": round(reg_gain * 100.0, 3),
                "gain_retained_perturbed": perturbed_retained,
                "max_constant_gain_drop": const_max_drop,
                "gain_retained_alt_conditions": alt_cond_retained,
            },
            "reason": reason,
        }
        results.append({"id": c.id, **c.classification})

    return results
