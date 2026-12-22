"""Step 5: Code owner attribution, verdicts, plots, winning diff, and summary reports."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from ablation_kit.models import Component
from ablation_kit.patch_parser import export_isolated_patch


def _mpl_plt():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-ablation-kit")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _plot_barh_ranking(
    labels: list[str],
    means: list[float],
    colors: list[str],
    base_val: float,
    xlabel: str,
    title: str,
    out_path: Path,
    bar_annotations: list[str] | None = None,
) -> str:
    plt = _mpl_plt()
    fig, ax = plt.subplots(figsize=(10.5, max(4.0, 0.48 * len(labels) + 1.6)))
    y = list(range(len(labels)))
    ax.barh(y, means, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.axvline(base_val, color="#444444", linestyle="--", linewidth=1.2, label=f"base ({base_val:.2f}%)")
    finite = [m for m in means if m == m and abs(m) != float("inf")]
    lo = min([0.0, base_val] + finite) if finite else 0.0
    hi = max([0.0, base_val] + finite) if finite else 1.0
    span = max(1.0, hi - lo)
    pad_l = span * 0.22 if lo < 0 else 0.0
    pad_r = span * 0.28
    ax.set_xlim(lo - pad_l, hi + pad_r)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    offset = span * 0.015
    for idx, m in enumerate(means):
        if m == m:
            txt = bar_annotations[idx] if bar_annotations else f"{m:.2f}%"
            ax.text(m + (offset if m >= 0 else -offset), idx, txt, va="center", ha="left" if m >= 0 else "right", fontsize=8.5)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def assign_code_owners(
    components: list[Component],
    component_map: dict[str, Any],
    cuopt_repo: Path | None = None,
) -> None:
    """Assign primary owner and secondary reviewers using component_map + 1-year git log."""
    area_by_id = {a["id"]: a for a in component_map.get("areas", [])}
    has_git = bool(cuopt_repo and (cuopt_repo / ".git").exists())

    for c in components:
        primary = area_by_id.get(c.area, {}).get("owner") or c.owner or "@cuopt-solver-owner"
        if has_git and c.files:
            authors: Counter[str] = Counter()
            for f in c.files:
                proc = subprocess.run(
                    ["git", "log", "--since=1.year", "--format=%an", "--", f],
                    cwd=cuopt_repo,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0:
                    authors.update(line.strip() for line in proc.stdout.splitlines() if line.strip())
            if authors:
                primary = authors.most_common(1)[0][0]
                c.reviewers = [a for a, _ in authors.most_common(3)[1:]]
        c.owner = primary
        secondary = set(c.reviewers)
        for f in c.files:
            for area in component_map.get("areas", []):
                if area["id"] != c.area and any(f == p or f.startswith(p) for p in area.get("paths", [])):
                    if area.get("owner") and area["owner"] != primary:
                        secondary.add(area["owner"])
        c.reviewers = sorted(secondary)


def _recommend_action(c: Component) -> tuple[str, str]:
    if c.upstream_status == "already_upstream":
        return "skip_already_upstream", "Already present on upstream cuOpt main."
    triage_map = {
        "filter_logging": ("drop", "Diagnostic logging noise only; no algorithmic improvement."),
        "filter_rejected": ("reject", c.triage_notes or "Rejected during pre-run triage due to architectural or correctness risk."),
        "filter_default_change": ("keep_behind_setting", c.triage_notes or "Default parameter change; keep behind user setting unless proven neutral/positive broadly."),
        "defer": ("defer_or_drop", c.triage_notes or "Deferred in triage; not needed to recover >95% of target gain."),
    }
    if c.triage_status in triage_map:
        return triage_map[c.triage_status]

    cls, abl = c.classification or {}, c.ablation or {}
    wclass, contrib = cls.get("win_class"), abl.get("contribution", 0.0) * 100
    if wclass == "general_win":
        return (
            ("accept_with_changes", "General win, but flagged fragile; stabilize or expose constants before default-on.")
            if cls.get("fragile")
            else ("accept", "General win across target and regression sets; candidate to enable by default.")
        )
    if wclass == "structure_specific_win":
        frag = f" Fragile ({'; '.join(cls.get('fragile_reasons', []))})." if cls.get("fragile") else ""
        return (
            "keep_behind_setting",
            f"Structure-specific win ({contrib:+.2f}% mean gap, {abl.get('wins_vs_base')}/{abl.get('n_instances')} wins, neutral on controls).{frag} Keep behind setting or structure detector.",
        )
    if wclass in ("instance_specific_win", "regressing"):
        return "reject", "Overfitted on held-out/perturbed instances." if wclass == "instance_specific_win" else "Causes regression on control sets."
    if wclass == "harmful":
        return "drop", f"Hurts primary metric ({contrib:+.2f}%)."
    return "drop", f"No measurable improvement above noise floor ({contrib:+.2f}%)."


def generate_review_packages(components: list[Component], patch_path: Path, output_dir: Path) -> list[str]:
    """Generate one review package directory per native component."""
    output_dir.mkdir(parents=True, exist_ok=True)
    diff_text = patch_path.read_text(encoding="utf-8")
    created: list[str] = []

    for c in components:
        if c.layer != "native":
            continue
        rec, rec_reason = _recommend_action(c)
        c.review = {"recommendation": rec, "recommendation_reason": rec_reason, "decision": "pending_owner_review", "reviewer": c.owner}

        pkg_dir = output_dir / (f"{c.block_number:02d}_{c.id}" if c.block_number is not None else c.id)
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "isolated.patch").write_text(export_isolated_patch(diff_text, c.line_uids), encoding="utf-8")
        (pkg_dir / "manifest_entry.yaml").write_text(yaml.safe_dump(c.to_manifest_dict(), sort_keys=False), encoding="utf-8")

        abl, reg, cls = c.ablation or {}, c.regression or {}, c.classification or {}
        md = [
            f"# Review Package: `#{c.block_number} {c.id}` — {c.title}",
            "",
            f"- **Owner:** `{c.owner}` | **Reviewers:** {', '.join(f'`{r}`' for r in c.reviewers) or 'None'}",
            f"- **Area / Group / Type:** `{c.area}` / `{c.group}` / `{c.type}` | **Toggle:** `{c.toggle}`",
            f"- **Diff:** `+{c.lines_added} / -{c.lines_removed}` across {', '.join(f'`{f}`' for f in c.files)}",
            f"- **Upstream / Triage:** `{c.upstream_status}` / `{c.triage_status}`" + (f" ({c.triage_notes})" if c.triage_notes else ""),
            "", "## Mechanism", "", c.mechanism, "", "## Ablation Evidence", "",
        ]
        if abl:
            md.extend([
                f"- **Rank:** #{abl.get('rank')} | **Best Arm:** `{abl.get('best_arm')}` (`{abl.get('best_mode')}`)",
                f"- **Mean / Median / Max Gap:** {abl.get('mean_gap_pct', 0):.2f}% / {abl.get('median_gap_pct', 0):.2f}% / {abl.get('max_gap_pct', 0):.2f}%",
                f"- **Contribution:** {abl.get('contribution', 0)*100:+.2f} pp (95% CI: [{abl.get('ci_low', 0)*100:+.2f}%, {abl.get('ci_high', 0)*100:+.2f}%]), SNR {abl.get('snr', 0):.2f}, wins {abl.get('wins_vs_base')}/{abl.get('n_instances')}",
            ])
        else:
            md.append(f"_Not run individually (`triage_status={c.triage_status}`)._")
        if reg:
            md.extend(["", "## Regression", "", f"- **Regressed:** `{reg.get('regressed')}` | **Mean delta:** {reg.get('mean_delta_on_regression_sets', 0)*100:+.3f}%"])
        if cls:
            md.extend(["", "## Classification", "", f"- **Class:** `{cls.get('win_class')}` | **Fragile:** `{cls.get('fragile')}` — {cls.get('reason', '')}"])
        md.extend(["", "## Recommendation", "", f"- **Action:** `{rec}` — {rec_reason}", "- **Isolated Diff:** `isolated.patch`"])
        (pkg_dir / "review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        created.append(str(pkg_dir))
    return created


def generate_plots(
    ablation_results: dict[str, Any],
    handoff_summary: dict[str, Any] | None,
    plots_dir: Path,
    variant_label: str = "patched",
    repeats: int | None = None,
) -> list[str]:
    """Generate charts for legacy `run-all` report."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt = _mpl_plt()
    created: list[str] = []

    table = ablation_results.get("single_arm_table", [])
    if table:
        base_g, nf = ablation_results["base_mean_gap_pct"], ablation_results["noise_floor_pct"]
        colors = [
            "#1f77b4" if r["arm"] == "all" else "#7f7f7f" if r["arm"] == "base"
            else "#2ca02c" if r["mean_gap_pct"] < base_g - nf
            else "#d62728" if r["mean_gap_pct"] > base_g + nf else "#bcbd22"
            for r in table
        ]
        bits = ([f"{table[0]['n_instances']} instances"] if table[0].get("n_instances") else []) + ([f"{repeats} repeats"] if repeats else [])
        created.append(_plot_barh_ranking(
            [r["arm"] for r in table], [r["mean_gap_pct"] for r in table], colors, base_g,
            "Mean Primal Gap vs Reference (%) — lower is better",
            f"Single-Feature Arm Ranking ({', '.join(bits)})" if bits else "Single-Feature Arm Ranking",
            plots_dir / "ablation_ranking.png",
        ))

    curve = ablation_results.get("cumulative_curve", [])
    if len(curve) >= 2:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        gaps, recs = [c["mean_gap_pct"] for c in curve], [c["pct_total_gain_recovered"] for c in curve]
        ax.plot(range(len(curve)), gaps, marker="o", linewidth=2.2, color="#1f77b4", markersize=8)
        ax.set_xticks(range(len(curve)))
        ax.set_xticklabels([c["label"] for c in curve], rotation=15, ha="right")
        ax.set_ylabel("Mean Primal Gap (%) — lower is better")
        ax.set_title("Cumulative Gain Recovery Curve")
        for i, (g, rec) in enumerate(zip(gaps, recs)):
            ax.annotate(f"{g:.2f}%\n({rec:.0f}% gain)", (i, g), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8.5)
        ax.set_ylim(0, max(gaps) * 1.25 if gaps else 1.0)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        p2 = plots_dir / "cumulative_recovery.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        created.append(str(p2))

    if handoff_summary and handoff_summary.get("per_instance"):
        per_inst = handoff_summary["per_instance"]
        dev = sorted(k for k, v in per_inst.items() if v.get("split") == "dev")
        ho = sorted(k for k, v in per_inst.items() if v.get("split") != "dev")
        insts = dev + ho
        van, pat = [per_inst[i]["vanilla_gap_pct"] for i in insts], [per_inst[i]["patched_gap_pct"] for i in insts]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        x, w = range(len(insts)), 0.38
        ax.bar([i - w / 2 for i in x], van, width=w, label="Base solver", color="#999999")
        ax.bar([i + w / 2 for i in x], pat, width=w, label=f"Patched ({variant_label})", color="#2ca02c")
        ax.set_xticks(list(x))
        ax.set_xticklabels(insts, rotation=25, ha="right")
        ax.set_ylabel("Primal Gap vs Reference (%)")
        ax.set_title(f"Handoff Verification ({variant_label})")
        if dev and ho:
            ax.axvline(len(dev) - 0.5, color="#333333", linestyle=":", linewidth=1.2)
        ax.axhline(0.0, color="#000000", linewidth=0.8)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        p3 = plots_dir / "handoff_verification.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        created.append(str(p3))
    return created


def write_final_ablation_report(
    components: list[Component],
    coverage: dict[str, Any],
    handoff_summary: dict[str, Any],
    ablation_results: dict[str, Any],
    regression_results: dict[str, Any],
    plots: list[str],
    output_path: Path,
    backend_label: str = "replay",
    variant_name: str = "candidate",
    handoff_name: str = "handoff",
    base_commit: str | None = None,
) -> None:
    """Write end-to-end report dynamically from `run-all` pipeline outputs."""
    native = [c for c in components if c.layer == "native"]
    comp_by_id = {c.id: c for c in native}
    fmt = lambda cs: ", ".join(f"`#{c.block_number} {c.id}`" if c.block_number else f"`{c.id}`" for c in cs) or "none"

    triage_bits = [
        f"{len(cs)} {lbl} ({fmt(cs)})"
        for lbl, st in (("already upstream", "already_upstream"), ("logging", "filter_logging"), ("default-parameter changes", "filter_default_change"), ("rejected in triage", "filter_rejected"))
        if (cs := [c for c in native if c.triage_status == st])
    ]
    inc = [c for c in native if c.triage_status == "include"]
    triage_txt = ("Pre-run triage filtered out " + ", ".join(triage_bits) + f", focusing compute on {len(inc)} included candidates.") if triage_bits else f"All {len(inc)} native components included."

    lines = [
        f"# Ablation Testing Report: `{variant_name}` (`{handoff_name}`)", "",
        f"> **Execution backend:** `{backend_label}`  ",
        *([f"> **Base commit:** `{base_commit}`  "] if base_commit else []),
        f"> **Native patch coverage:** `+{coverage['covered_added']} / -{coverage['covered_removed']}` ({coverage['coverage_pct']:.1f}% across {len(native)} blocks)",
        "", "## 1. Handoff Verification", "",
        f"- **Patched (`{variant_name}`):** `{handoff_summary['patched_mean_gap_pct']:+.4f}%` | **Base:** `{handoff_summary['vanilla_mean_gap_pct']:+.4f}%` | **Feasible:** `{handoff_summary['feasible_runs']}/{handoff_summary['total_runs']}`",
        "", "## 2. Decomposition & Triage", "",
        f"All `+{coverage['total_added']} / -{coverage['total_removed']}` lines partitioned into {len(native)} blocks (`{coverage['uncovered_count']}` uncovered, `{coverage['overlapping_count']}` overlapping). {triage_txt}",
        "", "## 3. Ablation Results", "",
        f"- **Metric:** `{ablation_results['primary_metric']}` | **Noise floor:** `{ablation_results['noise_floor_pct']:.2f}%` | **Total gain:** `{ablation_results['base_mean_gap_pct']:.2f}%` -> `{ablation_results['all_mean_gap_pct']:.2f}%` (`{ablation_results['total_gain_pct']:+.2f}` pp)",
        "", "| Arm | Block | Mean (%) | Median (%) | Max (%) | Wins | Rep Std (%) | Contrib (pp) | 95% CI (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_results.get("single_arm_table", []):
        b = f"#{r['block_number']}" if r.get("block_number") else "—"
        w = "—" if r["arm"] == "base" else f"{r['wins_vs_base']}/{r['n_instances']}"
        lines.append(f"| `{r['arm']}` | {b} | {r['mean_gap_pct']:.2f} | {r['median_gap_pct']:.2f} | {r['max_gap_pct']:.2f} | {w} | {r['mean_repeat_std_pct']:.2f} | {r['contribution']*100:+.2f} | [{r['ci_low']*100:+.2f}, {r['ci_high']*100:+.2f}] |")

    lines.extend(["", "## 4. Regression Results", "", f"- **Overall:** `{'PASS' if regression_results['passed'] else 'FAIL'}`"])
    ctrl_names: list[str] = []
    for iset in regression_results.get("instance_sets", []):
        for mode, mrep in iset.get("modes", {}).items():
            lines.append(f"- `{iset['name']}` (`{mode}`): `{'PASS' if mrep['passed'] else 'FAIL'}` (mean loss `{mrep['mean_loss_pct']:+.3f}%`)")
            for iname, idata in mrep.get("per_instance", {}).items():
                if iname not in ctrl_names:
                    ctrl_names.append(iname)
                lines.append(f"  - `{iname}`: base `{idata['base_gap_pct']}%`, all `{idata['all_gap_pct']}%` (delta `{idata['delta_pct']:+.3f}%`)")

    lines.extend(["", "## 5. Classification & Owners", "", "| # | Component | Owner | Win Class | Fragile | Recommendation |", "|---:|---|---|---|---|---|"])
    for c in native:
        cls, rev = c.classification or {}, c.review or {}
        lines.append(f"| #{c.block_number} | `{c.id}` | `{c.owner}` | `{cls.get('win_class', 'n/a')}` | {'Yes' if cls.get('fragile') else 'No'} | `{rev.get('recommendation', 'n/a')}` |")

    top = ablation_results.get("ranked_components", [])
    helping = [r for r in top if r.get("sign") == "helps"]
    non_helping = [r for r in top if r.get("sign") != "helps"]
    lines.extend(["", "## 6. Key Conclusions", ""])
    if helping:
        t1 = helping[0]
        c1 = comp_by_id.get(t1["id"])
        lines.append(
            f"1. **`#{t1['block_number']} {t1['id']}` carries the primary gain:** `{ablation_results['base_mean_gap_pct']:.2f}%` -> `{t1['mean_gap_pct']:.2f}%` "
            f"(`{t1['wins_vs_base']}/{t1['n_instances']}` wins, SNR `{t1['snr']:.2f}`, rec `{(c1.review or {}).get('recommendation', 'n/a') if c1 else 'n/a'}`)."
        )
    if len(helping) >= 2:
        t2 = helping[1]
        lines.append(f"2. **`#{t2['block_number']} {t2['id']}` (`{t2['best_arm']}`) provides secondary gain:** `{t2['mean_gap_pct']:.2f}%` (`{t2['wins_vs_base']}/{t2['n_instances']}` wins).")
    if non_helping:
        nh_names = ", ".join(f"`{r['id']}`" for r in non_helping)
        c_names = ", ".join(f"`{n}`" for n in ctrl_names) or "none"
        lines.append(f"3. Remaining {len(non_helping)} block(s) ({nh_names}) showed no gain above `{ablation_results['noise_floor_pct']:.2f}%` noise. Controls ({c_names}): `{'PASS' if regression_results.get('passed') else 'FAIL'}`.")
    if plots:
        lines.extend(["", "## 7. Plots", ""] + [f"- `{p}`" for p in plots])
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verdict_for_arm(arm: str, row: dict[str, Any], base_std: float, comp: Component | None = None) -> str:
    mean_g = row.get("mean_gap_pct")
    if row.get("n_instances", 0) == 0 or mean_g is None or (isinstance(mean_g, float) and mean_g != mean_g):
        return "FAILED" if row.get("failed_runs", 0) > 0 else "NO_DATA"
    if arm in ("base", "all", "all_general"):
        return "BASELINE" if arm == "base" else "REFERENCE"
    if comp and comp.triage_status == "filter_rejected":
        return "REJECTED"
    gain = float(row.get("gain_vs_base_pts", 0.0))
    noise = max(0.5, base_std * 1.5)
    if "+" in arm:
        return "SYNERGY" if gain > noise else "DROP"
    ci_lo = float((row.get("ci95_pts") or [0.0, 0.0])[0])
    if gain > noise and ci_lo > -0.25:
        return "MERGE"
    return "HARMFUL" if gain < -noise else "DROP"


def generate_live_report(
    run_spec_path: Path,
    *,
    manifest_path: Path | None = None,
    component_map_path: Path | None = None,
) -> dict[str, Any]:
    """Step 5: Generate SUMMARY.md, ranking + heatmap plots, and handoff/winning_components.diff."""
    import numpy as np

    spec = yaml.safe_load(run_spec_path.read_text(encoding="utf-8"))
    work = run_spec_path.parent
    res_dir, plots_dir, handoff_dir = work / "results", work / "plots", work / "handoff"
    plots_dir.mkdir(parents=True, exist_ok=True)
    handoff_dir.mkdir(parents=True, exist_ok=True)

    from ablation_kit.decomposer import load_manifest

    comps = load_manifest(work, manifest_path=manifest_path, required=False)

    cmap_p = component_map_path or Path(__file__).resolve().parents[2] / "reference" / "cuopt_component_map.yaml"
    cmap = yaml.safe_load(cmap_p.read_text(encoding="utf-8")) if cmap_p.exists() else {"areas": []}
    code_sec = spec.get("code") or spec.get("source") or {}
    repo_raw = (spec.get("build") or {}).get("cuopt_repo") or spec.get("cuopt_repo")
    if comps:
        assign_code_owners(comps, cmap, cuopt_repo=Path(repo_raw) if repo_raw else None)
    comp_by_id = {c.id: c for c in comps}

    _j = lambda p, default: json.loads(p.read_text(encoding="utf-8")) if p.exists() else default
    s2, s1 = _j(res_dir / "stage2_summary.json", {}), _j(res_dir / "stage1_summary.json", {})
    s1b = _j(res_dir / "stage1b_loo_summary.json", {})
    ctrls, meta = _j(res_dir / "controls_summary.json", []), _j(res_dir / "execution_meta.json", {})
    arm_comps: dict[str, list[str]] = meta.get("arm_components", {})

    base_std = float(s2.get("base", {}).get("mean_repeat_std_pct", 0.0)) if s2 else 0.0
    ordered = sorted(
        s2.keys(),
        key=lambda a: v if (isinstance(v := s2[a].get("mean_gap_pct"), (int, float)) and v == v) else float("inf"),
    )
    verdicts: dict[str, str] = {}
    winning_ids: set[str] = set()
    for arm in ordered:
        cids = arm_comps.get(arm, [arm] if arm in comp_by_id else [])
        v = _verdict_for_arm(arm, s2[arm], base_std, comp_by_id.get(cids[0]) if len(cids) == 1 else None)
        verdicts[arm] = v
        if v == "MERGE":
            winning_ids.update(cids)

    patch_p = Path(code_sec.get("patch_path", work / "ablation-input/code/patch.diff"))
    winning_diff_path = handoff_dir / "winning_components.diff"
    win_uids = [uid for cid in sorted(winning_ids) if cid in comp_by_id for uid in comp_by_id[cid].line_uids]
    winning_diff_path.write_text(
        export_isolated_patch(patch_p.read_text(encoding="utf-8"), win_uids) if (patch_p.exists() and win_uids) else "",
        encoding="utf-8",
    )

    plots: list[str] = []
    if ordered:
        vcolor = {
            "MERGE": "#2ca02c", "SYNERGY": "#17becf", "REFERENCE": "#1f77b4",
            "BASELINE": "#7f7f7f", "HARMFUL": "#d62728", "REJECTED": "#9467bd", "DROP": "#bcbd22",
        }
        scoring = meta.get("scoring_mode", "gap_vs_base")
        if scoring == "gap_vs_reference":
            bar_vals = [float(s2[a]["mean_gap_pct"]) for a in ordered]
            bar_ann = [
                f"{float(s2[a]['mean_gap_pct']):.2f}%"
                if a == "base"
                else f"{float(s2[a]['mean_gap_pct']):.2f}% ({float(s2[a].get('gain_vs_base_pts', 0.0)):+.2f}pp)"
                for a in ordered
            ]
            base_anchor = float(s2.get("base", {}).get("mean_gap_pct", 0.0))
            xlabel = "Mean Primal Gap to Reference (%) — lower / shorter is better"
        else:
            bar_vals = [float(s2[a].get("gain_vs_base_pts", 0.0)) for a in ordered]
            bar_ann = [f"{v:+.2f}%" for v in bar_vals]
            base_anchor = 0.0
            xlabel = "Improvement vs Base (% objective reduction) — higher / right is better"
        plots.append(_plot_barh_ranking(
            [f"{a} [{verdicts[a]}]" for a in ordered],
            bar_vals,
            [vcolor.get(verdicts[a], "#888888") for a in ordered],
            base_anchor,
            xlabel,
            "Ablation Component Ranking (Stage 2)",
            plots_dir / "component_ranking.png",
            bar_annotations=bar_ann,
        ))
        base_insts = s2.get("base", {}).get("inst_means", {})
        insts, heat_arms = sorted(base_insts.keys()), [a for a in ordered if a != "base"]
        if insts and heat_arms:
            plt = _mpl_plt()
            mat = np.array([[base_insts[i] - s2[a].get("inst_means", {}).get(i, base_insts[i]) for i in insts] for a in heat_arms], dtype=float)
            vmax = max(1.0, float(np.nanmax(np.abs(mat))))
            fig, ax = plt.subplots(figsize=(max(7.5, 0.75 * len(insts) + 2.5), max(3.5, 0.48 * len(heat_arms) + 1.6)))
            im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(insts)))
            ax.set_xticklabels(insts, rotation=30, ha="right", fontsize=8.5)
            ax.set_yticks(range(len(heat_arms)))
            ax.set_yticklabels(heat_arms, fontsize=8.5)
            for r in range(len(heat_arms)):
                for c in range(len(insts)):
                    val = mat[r, c]
                    txt_color = "#ffffff" if abs(val) > 0.65 * vmax else "#111111"
                    ax.text(c, r, f"{val:+.1f}", ha="center", va="center", fontsize=7.5, color=txt_color, fontweight="bold" if abs(val) > 0.65 * vmax else "normal")
            cbar_lbl = (
                "Improvement vs base (% pts closer to ref, + = better)"
                if scoring == "gap_vs_reference"
                else "Improvement vs base (% objective reduction, + = better)"
            )
            fig.colorbar(im, ax=ax, label=cbar_lbl)
            ax.set_title("Per-Instance Improvement vs Base (green = better, red = worse)")
            fig.tight_layout()
            p2 = plots_dir / "instance_heatmap.png"
            fig.savefig(p2, dpi=150)
            plt.close(fig)
            plots.append(str(p2))

    lines = [
        f"# Ablation Summary — `{work.name}`", "",
        f"- **Mode:** `{spec.get('mode')}` | **Base commit:** `{code_sec.get('base_commit', 'n/a')}`",
        f"- **Scoring:** `{meta.get('scoring_mode', 'static')}` | **Stage 1 used:** `{meta.get('used_stage1', False)}`",
        f"- **Winning components (`MERGE`):** {', '.join(f'`{c}`' for c in sorted(winning_ids)) or 'None'}",
        "- **Isolated winning diff:** `handoff/winning_components.diff`", "",
    ]
    bad_arms = [a for a in ordered if verdicts[a] in ("FAILED", "NO_DATA")]
    if bad_arms:
        tot_fail = sum(int(s2[a].get("failed_runs", 0)) for a in bad_arms)
        lines.extend([
            f"> **WARNING:** `{len(bad_arms)}/{len(ordered)}` arm(s) produced no scorable objectives (`failed_runs={tot_fail}`). "
            "Inspect `results/raw/<arm>/.../solver.log` (check CLI flags or increase `--time-limit` past presolve).", "",
        ])
    if ordered:
        lines.extend([
            "## Ranked Leaderboard (Stage 2)", "",
            "| Arm | Mean (%) | Median (%) | Max (%) | Gain vs Base (pp) | 95% CI (pp) | W/T/L | % Total Gain | Repeat Std (%) | Verdict |",
            "|---|---:|---:|---:|---:|---|---|---:|---:|---|",
        ])
        for arm in ordered:
            r = s2[arm]
            ci, wtl = r.get("ci95_pts", [0.0, 0.0]), r.get("wins_ties_losses")
            wtl_s = f"{wtl[0]}/{wtl[1]}/{wtl[2]}" if isinstance(wtl, (list, tuple)) and len(wtl) == 3 else "—"
            lines.append(
                f"| `{arm}` | {r['mean_gap_pct']:.2f} | {r['median_gap_pct']:.2f} | {r['max_gap_pct']:.2f} | "
                f"{r.get('gain_vs_base_pts', 0.0):+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {wtl_s} | "
                f"{r.get('pct_of_total_gain', 0.0):.1f}% | {r.get('mean_repeat_std_pct', 0.0):.2f} | **{verdicts[arm]}** |"
            )
        lines.append("")
    if s1:
        s1_order = sorted(s1, key=lambda x: float(s1[x]["mean_gap_pct"]) if (isinstance(s1[x].get("mean_gap_pct"), (int, float)) and s1[x]["mean_gap_pct"] == s1[x]["mean_gap_pct"]) else float("inf"))
        lines.extend(["## Stage 1 Screen Summary", "", "| Arm | Mean (%) | Gain vs Base (pp) |", "|---|---:|---:|"] +
                     [f"| `{a}` | {s1[a]['mean_gap_pct']:.2f} | {s1[a].get('gain_vs_base_pts', 0.0):+.2f} |" for a in s1_order] + [""])
    if s1b:
        lines.extend(["## Stage 1b Synergy Screen (Leave-One-Out)", "", "| Dropped Component | LOO Mean (%) | Loss When Dropped (pp) |", "|---|---:|---:|"] +
                     [f"| `{s1b[a].get('dropped_component', a)}` | {s1b[a]['mean_gap_pct']:.2f} | {s1b[a].get('loo_loss_pts', 0.0):+.2f} |" for a in sorted(s1b, key=lambda x: float(s1b[x].get("loo_loss_pts", 0.0)), reverse=True)] + [""])
    if ctrls:
        lines.extend(["## Controls (Default Settings Mode)", "", "| Arm | Instance | Status | Objective | Time (s) |", "|---|---|---|---:|---:|"])
        for r in ctrls:
            obj_s = f"{r['objective']:.4f}" if r.get("objective") is not None else "n/a"
            t_s = f"{r['solve_time']:.2f}" if r.get("solve_time") is not None else "n/a"
            lines.append(f"| `{r['arm']}` | `{r['instance']}` | `{r.get('status')}` | {obj_s} | {t_s} |")
        lines.append("")
    if comps:
        lines.extend(["## Components, Risk Flags & Code Owners", "", "| # | Component | Triage | Lines | Risk Flags | Owner |", "|---:|---|---|---:|---|---|"] +
                     [f"| {c.block_number or '—'} | `{c.id}` | `{c.triage_status}` | +{c.lines_added}/-{c.lines_removed} | {', '.join((c.sources or {}).get('triage_flags', [])) or '—'} | `{c.owner}` |" for c in comps] + [""])
    lines.extend([
        "## Hardware Hygiene Audit", "",
        f"- **Configured GPUs:** `{spec.get('run_config', {}).get('gpus', [])}`",
        f"- **Retired GPUs mid-run:** `{meta.get('retired_gpus', [])}`",
        f"- **Threads per GPU:** `{spec.get('run_config', {}).get('threads_per_gpu')}`",
    ])
    if plots:
        lines.extend(["", "## Plots", ""] + [f"- `{p}`" for p in plots])

    summary_path = work / "SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "summary_path": str(summary_path),
        "plots": plots,
        "winning_components": sorted(winning_ids),
        "winning_diff_path": str(winning_diff_path),
        "verdicts": verdicts,
    }
