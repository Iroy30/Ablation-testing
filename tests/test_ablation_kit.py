"""Comprehensive unit and integration tests for ablation_kit."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from ablation_kit.ablation_runner import run_ablation_study
from ablation_kit.backends import ReplayBackend, SlurmBackend
from ablation_kit.classifier import classify_wins
from ablation_kit.cli import evaluate_handoff_claims, main as cli_main
from ablation_kit.decomposer import decompose_auto, decompose_with_rules, load_component_map
from ablation_kit.intake import extract_solver_config_from_solve_py, ingest_handoff, validate_input_directory
from ablation_kit.log_parser import load_handoff_run_records, parse_solver_log
from ablation_kit.metrics import (
    MetricRegistry,
    MetricSpec,
    paired_bootstrap_ci,
    racing_screen_candidates,
    shifted_geometric_mean,
    win_tie_loss,
)
from ablation_kit.models import RunRecord
from ablation_kit.patch_parser import export_isolated_patch, parse_diff_file
from ablation_kit.regression import run_regression_suite
from ablation_kit.review import assign_code_owners, generate_review_packages
from ablation_kit.toggle_builder import build_arm_env, generate_cpp_toggle_header

ROOT = Path(__file__).resolve().parents[1]
HANDOFF_DIR = ROOT / "handoff-pr8u6zm"
HANDOFF_TAR = ROOT / "handoff-pr8u6zm.tar.gz"
COMPONENT_MAP = ROOT / "toolkit" / "reference" / "cuopt_component_map.yaml"
RULES_PATH = ROOT / "configs" / "openai_scheduling" / "component_rules.yaml"
REPLAY_PATH = ROOT / "configs" / "openai_scheduling" / "replay_dataset.json"


class TestPatchAndDecomposition(unittest.TestCase):
    def test_parse_native_patch_exact_diffstat(self) -> None:
        hunks, lines = parse_diff_file(HANDOFF_DIR / "924d25d-vs-vanilla.patch")
        self.assertEqual(len(hunks), 90)
        adds = sum(1 for l in lines if l.kind == "+")
        dels = sum(1 for l in lines if l.kind == "-")
        self.assertEqual(adds, 1512)
        self.assertEqual(dels, 116)

    def test_rule_based_decomposition_100pct_exhaustive(self) -> None:
        cmap = load_component_map(COMPONENT_MAP)
        comps, cov = decompose_with_rules(
            HANDOFF_DIR / "924d25d-vs-vanilla.patch",
            cmap,
            RULES_PATH,
        )
        self.assertTrue(cov["exhaustive"])
        self.assertEqual(cov["uncovered_count"], 0)
        self.assertEqual(cov["overlapping_count"], 0)
        self.assertEqual(cov["covered_added"], 1512)
        self.assertEqual(cov["covered_removed"], 116)
        self.assertEqual(len(comps), 24)
        # Check exact line counts for key blocks against OpenAI Heuristic.txt
        by_id = {c.id: c for c in comps}
        self.assertEqual((by_id["pdlp_dual_bound"].lines_added, by_id["pdlp_dual_bound"].lines_removed), (472, 4))
        self.assertEqual((by_id["graph_lns"].lines_added, by_id["graph_lns"].lines_removed), (251, 16))
        self.assertEqual((by_id["guided_rins"].lines_added, by_id["guided_rins"].lines_removed), (85, 1))
        self.assertEqual((by_id["submip_prefilter"].lines_added, by_id["submip_prefilter"].lines_removed), (132, 3))
        self.assertEqual((by_id["cut_diagnostics_logging"].lines_added, by_id["cut_diagnostics_logging"].lines_removed), (181, 24))

    def test_auto_decomposition_100pct_exhaustive(self) -> None:
        cmap = load_component_map(COMPONENT_MAP)
        with tempfile.TemporaryDirectory() as tmp:
            scfg = Path(tmp) / "solver_config.yaml"
            import yaml

            scfg.write_text(
                yaml.safe_dump(extract_solver_config_from_solve_py(HANDOFF_DIR / "solve.py")),
                encoding="utf-8",
            )
            comps, cov = decompose_auto(HANDOFF_DIR / "924d25d-vs-vanilla.patch", cmap, scfg)
            self.assertTrue(cov["exhaustive"])
            self.assertEqual(cov["covered_added"], 1512)
            self.assertEqual(cov["covered_removed"], 116)
            native = [c for c in comps if c.layer == "native"]
            # Automated triage flags: driver_overridden (mip_cut_passes=400), dead_in_driver_run (dives=off), replace_risk, determinism_risk
            all_flags = {f for c in native for f in c.sources.get("triage_flags", [])}
            self.assertIn("driver_overridden", all_flags)
            self.assertIn("dead_in_driver_run", all_flags)
            self.assertIn("replace_risk", all_flags)
            self.assertIn("determinism_risk", all_flags)

            # Triage table generation + upstream check using explicit base_commit (branch-independent)
            from ablation_kit.decomposer import check_upstream_symbols, write_triage_table

            cuopt_clone = ROOT / "cuopt"
            if (cuopt_clone / ".git").exists():
                rule_comps, _ = decompose_with_rules(HANDOFF_DIR / "924d25d-vs-vanilla.patch", cmap, RULES_PATH, scfg)
                for rc in rule_comps:
                    rc.upstream_status = "not_in_upstream"
                check_upstream_symbols(
                    rule_comps,
                    cuopt_clone,
                    patch_path=HANDOFF_DIR / "924d25d-vs-vanilla.patch",
                    base_commit="7d4f913",
                )
                by_id = {c.id: c for c in rule_comps}
                self.assertEqual(by_id["pdlp_dual_bound"].upstream_status, "already_upstream")
                self.assertEqual(by_id["row_gcd"].upstream_status, "not_in_upstream")

            triage_md = Path(tmp) / "triage_table.md"
            write_triage_table(comps, cov, triage_md)
            txt = triage_md.read_text(encoding="utf-8")
            self.assertIn("Atomic Patch Triage Table", txt)
            self.assertIn("Automated Human-Triage Callouts", txt)

    def test_isolated_patch_export_roundtrip(self) -> None:
        cmap = load_component_map(COMPONENT_MAP)
        comps, _ = decompose_with_rules(HANDOFF_DIR / "924d25d-vs-vanilla.patch", cmap, RULES_PATH)
        diff_text = (HANDOFF_DIR / "924d25d-vs-vanilla.patch").read_text(encoding="utf-8")
        glns = next(c for c in comps if c.id == "graph_lns")
        iso = export_isolated_patch(diff_text, glns.line_uids)
        self.assertIn("graph_lns_initial_free", iso)
        self.assertNotIn("nested_submip_iteration_offset", iso)
        # Parse isolated patch and verify exact +/- counts match graph_lns (+251 / -16)
        from ablation_kit.patch_parser import parse_unified_diff

        _, iso_lines = parse_unified_diff(iso)
        self.assertEqual(sum(1 for l in iso_lines if l.kind == "+"), 251)
        self.assertEqual(sum(1 for l in iso_lines if l.kind == "-"), 16)

    def test_toggle_header_and_env(self) -> None:
        cmap = load_component_map(COMPONENT_MAP)
        comps, _ = decompose_with_rules(HANDOFF_DIR / "924d25d-vs-vanilla.patch", cmap, RULES_PATH)
        hdr = generate_cpp_toggle_header(comps)
        self.assertIn("CUOPT_ABL_GRAPH_LNS", hdr)
        self.assertIn("#define ABL_ON(COMPONENT)", hdr)
        self.assertIn("#define ABL_MODE(COMPONENT)", hdr)
        env = build_arm_env(comps, {"graph_lns"}, {"guided_rins": "add"})
        self.assertEqual(env["CUOPT_ABL_GRAPH_LNS"], "1")
        self.assertEqual(env["CUOPT_ABL_ROW_GCD"], "0")
        self.assertEqual(env["CUOPT_ABL_GUIDED_RINS_MODE"], "add")


class TestIntakeAndLogParser(unittest.TestCase):
    def test_extract_solve_py_config(self) -> None:
        cfg = extract_solver_config_from_solve_py(HANDOFF_DIR / "solve.py")
        self.assertEqual(cfg["settings"]["mip_cut_passes"], 400)
        self.assertEqual(cfg["settings"]["mip_mutation"], 1)
        self.assertEqual(cfg["settings"]["mip_probing"], False)

    def test_real_solver_log_parsing(self) -> None:
        log = HANDOFF_DIR / "results" / "solves" / "run-1" / "instance-01" / "solver.log"
        diag = parse_solver_log(log)
        self.assertEqual(diag["row_gcd_tightened"], 4701)
        self.assertEqual(diag["two_row_cliques_found"], 3)
        self.assertEqual(diag["cut_passes_run"], 6)
        self.assertEqual(diag["cut_stall_pass"], 6)
        self.assertEqual(diag["simplex_iterations"], 80705)
        self.assertEqual(diag["final_incumbent_source"], "submip")

    def test_handoff_claim_verification(self) -> None:
        summary = evaluate_handoff_claims(HANDOFF_DIR, MetricRegistry())
        self.assertEqual(summary["total_runs"], 20)
        self.assertEqual(summary["feasible_runs"], 20)
        # Matches README.md: 0.04991% above Gurobi vs 5.65815% for vanilla
        self.assertAlmostEqual(summary["patched_mean_gap_pct"], 0.04991, places=3)
        self.assertAlmostEqual(summary["vanilla_mean_gap_pct"], 5.65815, places=3)

    def test_ingest_handoff_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ablation-input"
            info = ingest_handoff(HANDOFF_DIR, out)
            self.assertTrue(info["validation"]["valid"])
            self.assertEqual(info["integrity"]["failed"], [])
            self.assertTrue(validate_input_directory(out)["valid"])


class TestMetricsAndStats(unittest.TestCase):
    def test_builtin_metrics_and_gates(self) -> None:
        reg = MetricRegistry()
        rec = RunRecord(
            arm="all",
            instance="instance-01",
            repeat=1,
            objective=105.0,
            dual_bound=95.0,
            reference_objective=100.0,
            time_limit=300.0,
            incumbents=[(10.0, 120.0, 90.0), (100.0, 105.0, 95.0)],
            max_rows_violation=1e-9,
            max_bounds_violation=0.0,
            max_integrality_violation=1e-9,
        )
        self.assertAlmostEqual(reg.evaluate("primal_gap_to_reference", rec), 0.05)
        self.assertEqual(reg.evaluate("feasibility", rec), 1.0)
        self.assertEqual(reg.evaluate("bound_validity", rec), 1.0)
        self.assertEqual(reg.evaluate("failure_rate", rec), 0.0)
        pi = reg.evaluate("primal_integral", rec)
        self.assertIsNotNone(pi)
        self.assertGreater(pi, 0.0)

        # Infeasible record fails gate
        bad = RunRecord(arm="bad", instance="i", repeat=1, objective=105.0, max_rows_violation=1e-2)
        self.assertEqual(reg.evaluate("feasibility", bad), 0.0)
        self.assertEqual(reg.evaluate("failure_rate", bad), 1.0)

    def test_custom_metric_plugin_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "my_metric.py"
            mod_path.write_text(
                "from ablation_kit.metrics import MetricSpec\n"
                "def register_metrics(reg):\n"
                "    reg.register_metric(MetricSpec('double_gap', 'custom', ('MILP',), 'minimize', 'mean', ('objective',), lambda r: 2.0 * (r.objective or 0.0)))\n",
                encoding="utf-8",
            )
            reg = MetricRegistry()
            loaded = reg.load_custom_metrics([mod_path])
            self.assertEqual(loaded, ["double_gap"])
            self.assertEqual(reg.evaluate("double_gap", RunRecord(arm="a", instance="i", repeat=1, objective=3.5)), 7.0)

    def test_bootstrap_ci_and_racing(self) -> None:
        mean_v, lo, hi = paired_bootstrap_ci([0.05, 0.06, 0.04, 0.055, 0.045])
        self.assertAlmostEqual(mean_v, 0.05, places=3)
        self.assertGreater(lo, 0.0)
        self.assertLess(hi, 0.07)

        dropped = racing_screen_candidates(
            {
                "best": [1.0, 1.1, 0.9, 1.0, 1.2, 1.0, 0.95],
                "mid": [1.2, 1.3, 1.1, 1.2, 1.3, 1.1, 1.05],
                "terrible": [10.0, 12.0, 9.5, 11.0, 13.0, 10.5, 11.5],
            },
            direction="minimize",
            min_instances=5,
        )
        self.assertIn("terrible", dropped)
        self.assertNotIn("best", dropped)

        w, t, l = win_tie_loss({"a": 1.0, "b": 2.0, "c": 3.0}, {"a": 2.0, "b": 2.0, "c": 1.0})
        self.assertEqual((w, t, l), (1, 1, 1))
        self.assertGreater(shifted_geometric_mean([10.0, 100.0]), 10.0)


class TestEndToEndPipeline(unittest.TestCase):
    def test_slurm_script_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmap = load_component_map(COMPONENT_MAP)
            comps, _ = decompose_with_rules(HANDOFF_DIR / "924d25d-vs-vanilla.patch", cmap, RULES_PATH)
            sb = SlurmBackend(HANDOFF_DIR / "solve.py", Path("/data/mps"), Path(tmp))
            script = sb.emit_slurm_script(
                "graph-lns", comps, {"graph_lns"}, [{"name": "instance-01"}, {"name": "instance-02"}], 300, 3
            )
            txt = script.read_text(encoding="utf-8")
            self.assertIn("export CUOPT_ABL_GRAPH_LNS=1", txt)
            self.assertIn("--array=1-6%4", txt)

    def test_full_cli_run_all_matches_guardrail_conclusions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_out"
            rc = cli_main(
                [
                    "run-all",
                    "--handoff",
                    str(HANDOFF_DIR),
                    "--output-dir",
                    str(out_dir),
                    "--rules",
                    str(RULES_PATH),
                    "--ablation-config",
                    str(ROOT / "configs" / "openai_scheduling" / "ablation_config.yaml"),
                    "--ablation-instances",
                    str(ROOT / "configs" / "openai_scheduling" / "ablation_instances.yaml"),
                    "--regression-config",
                    str(ROOT / "configs" / "openai_scheduling" / "regression_config.yaml"),
                    "--regression-instances",
                    str(ROOT / "configs" / "openai_scheduling" / "regression_instances.yaml"),
                    "--backend",
                    "replay",
                    "--replay-data",
                    str(REPLAY_PATH),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "ablation_report.md").exists())
            self.assertTrue((out_dir / "coverage_report.md").exists())
            self.assertTrue((out_dir / "component_manifest.yaml").exists())
            self.assertTrue((out_dir / "toggle_build" / "ablation_toggles.hpp").exists())
            self.assertTrue((out_dir / "plots" / "ablation_ranking.png").exists())

            abl = json.loads((out_dir / "ablation_results.json").read_text(encoding="utf-8"))
            ranked = abl["ranked_components"]
            # Top 2 components MUST be graph_lns (#5) and guided_rins (#7), matching OpenAI Heuristic.txt
            self.assertEqual(ranked[0]["id"], "graph_lns")
            self.assertEqual(ranked[0]["sign"], "helps")
            self.assertEqual(ranked[0]["wins_vs_base"], 10)
            self.assertEqual(ranked[1]["id"], "guided_rins")
            self.assertEqual(ranked[1]["sign"], "helps")
            # Remaining blocks should NOT be classified as helping beyond noise
            for r in ranked[2:]:
                self.assertNotEqual(r["sign"], "helps", f"Unexpected positive block: {r['id']}")

            # Top-2 combination recovers >95% of total gain
            combo = next(p for p in abl["cumulative_curve"] if p["k"] == 2)
            self.assertGreater(combo["pct_total_gain_recovered"], 95.0)

            # Control regression suite passes cleanly
            reg = json.loads((out_dir / "regression_results.json").read_text(encoding="utf-8"))
            self.assertTrue(reg["passed"])

            # Manifest records classifications & owner recommendations
            manifest = yaml.safe_load((out_dir / "component_manifest.yaml").read_text(encoding="utf-8"))
            m_by_id = {c["id"]: c for c in manifest["components"]}
            self.assertEqual(m_by_id["graph_lns"]["classification"]["win_class"], "structure_specific_win")
            self.assertFalse(m_by_id["graph_lns"]["classification"]["fragile"])
            self.assertEqual(m_by_id["guided_rins"]["classification"]["win_class"], "structure_specific_win")
            self.assertTrue(m_by_id["guided_rins"]["classification"]["fragile"])
            self.assertEqual(m_by_id["pdlp_dual_bound"]["review"]["recommendation"], "skip_already_upstream")
            self.assertEqual(m_by_id["cut_diagnostics_logging"]["review"]["recommendation"], "drop")

    def test_toggle_builder_reads_base_commit_file(self) -> None:
        from ablation_kit.toggle_builder import materialize_toggle_artifacts, parse_base_commit_file

        patch_path = HANDOFF_DIR / "924d25d-vs-vanilla.patch"
        cmap = load_component_map(COMPONENT_MAP)
        comps, _ = decompose_with_rules(patch_path, cmap, RULES_PATH)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            bc_file = tdir / "base_commit.txt"
            bc_file.write_text(
                "repo: https://github.com/NVIDIA/cuopt.git\n"
                "commit: deadbeef1234567890abcdef1234567890abcdef\n"
                "variant: abc9999 (synthetic test)\n",
                encoding="utf-8",
            )
            parsed = parse_base_commit_file(bc_file)
            self.assertEqual(parsed["commit"], "deadbeef1234567890abcdef1234567890abcdef")
            self.assertEqual(parsed["variant_id"], "abc9999")

            plan = materialize_toggle_artifacts(
                patch_path,
                comps,
                tdir / "toggle_build",
                base_commit_path=bc_file,
            )
            self.assertEqual(plan["base_commit"], "deadbeef1234567890abcdef1234567890abcdef")
            self.assertEqual(plan["variant"], "abc9999")
            self.assertEqual(plan["branch_name"], "ablation/abc9999")

            sh_text = (tdir / "toggle_build" / "build_toggle_branch.sh").read_text(encoding="utf-8")
            self.assertIn('BASE_COMMIT="${2:-deadbeef1234567890abcdef1234567890abcdef}"', sh_text)
            self.assertIn('git -C "$CUOPT_REPO" checkout -B "ablation/abc9999" "$BASE_COMMIT"', sh_text)
            self.assertNotIn("7d4f913586971b1d113e2050b8fb3ac273ba9bc5", sh_text)
            self.assertNotIn("924d25d", sh_text)

            arm_sh = (tdir / "toggle_build" / "build_arm_patch.sh").read_text(encoding="utf-8")
            self.assertIn('BASE_COMMIT="deadbeef1234567890abcdef1234567890abcdef"', arm_sh)
            self.assertIn('ablation/abc9999-${ARM_NAME}', arm_sh)
            self.assertTrue(Path(plan["arm_patch_script"]).exists())

    def test_review_report_is_fully_dynamic(self) -> None:
        from ablation_kit.models import Component
        from ablation_kit.review import generate_plots, write_final_ablation_report

        c1 = Component(
            id="my_custom_heur",
            title="Custom Heuristic",
            layer="native",
            group="mip_heuristics",
            type="heuristic",
            mechanism="custom search",
            files=["a.cu"],
            lines_added=25,
            lines_removed=2,
            toggle={"type": "env", "key": "CUOPT_ABL_MY_CUSTOM_HEUR"},
            block_number=1,
            area="mip_heuristics",
            triage_status="include",
            owner="alice",
            classification={"win_class": "general_win", "fragile": False},
            review={"recommendation": "merge", "recommendation_reason": "Strong general gain."},
        )
        c2 = Component(
            id="my_other_cut",
            title="Other Cut",
            layer="native",
            group="mip_cuts",
            type="cut",
            mechanism="custom cut",
            files=["b.cu"],
            lines_added=10,
            lines_removed=2,
            toggle={"type": "env", "key": "CUOPT_ABL_MY_OTHER_CUT"},
            block_number=2,
            area="mip_cuts",
            triage_status="include",
            owner="bob",
            classification={"win_class": "neutral", "fragile": False},
            review={"recommendation": "drop", "recommendation_reason": "No measurable gain."},
        )
        c3 = Component(
            id="my_diag_logs",
            title="Diagnostic Logs",
            layer="native",
            group="mip_logging",
            type="logging",
            mechanism="diagnostic logging",
            files=["c.cu"],
            lines_added=5,
            lines_removed=1,
            toggle={"type": "env", "key": "CUOPT_ABL_MY_DIAG_LOGS"},
            block_number=3,
            area="mip_logging",
            triage_status="filter_logging",
            owner="carol",
            classification={"win_class": "filtered_out", "fragile": False},
            review={"recommendation": "drop", "recommendation_reason": "Logging only."},
        )
        cov = {
            "total_added": 40,
            "total_removed": 5,
            "covered_added": 40,
            "covered_removed": 5,
            "coverage_pct": 100.0,
            "uncovered_count": 0,
            "overlapping_count": 0,
            "exhaustive": True,
        }
        handoff_summary = {
            "patched_mean_gap_pct": 0.4,
            "patched_dev_gap_pct": 0.3,
            "patched_held_out_gap_pct": 0.5,
            "vanilla_mean_gap_pct": 3.2,
            "vanilla_dev_gap_pct": 3.0,
            "vanilla_held_out_gap_pct": 3.4,
            "feasible_runs": 4,
            "total_runs": 4,
            "mean_primal_integral": 12.5,
            "mean_optimality_gap_pct": 1.1,
            "mean_cut_passes": 5.0,
            "mean_row_gcd": 0.0,
            "mean_two_row_cliques": 0.0,
            "final_incumbent_sources": {"LP": 4},
            "per_instance": {
                "inst_d1": {"split": "dev", "vanilla_gap_pct": 3.0, "patched_gap_pct": 0.3},
                "inst_h1": {"split": "held_out", "vanilla_gap_pct": 3.4, "patched_gap_pct": 0.5},
            },
        }
        ablation_results = {
            "primary_metric": "primal_gap_vs_ref",
            "direction": "minimize",
            "noise_floor_pct": 0.25,
            "aa_mean_diff_pct": 0.05,
            "base_mean_gap_pct": 3.2,
            "all_mean_gap_pct": 0.4,
            "total_gain_pct": 2.8,
            "total_gain_ci_pct": [2.2, 3.4],
            "single_arm_table": [
                {
                    "arm": "all",
                    "block_number": None,
                    "mean_gap_pct": 0.4,
                    "median_gap_pct": 0.4,
                    "max_gap_pct": 0.5,
                    "wins_vs_base": 2,
                    "n_instances": 2,
                    "mean_repeat_std_pct": 0.05,
                    "contribution": 0.028,
                    "ci_low": 0.022,
                    "ci_high": 0.034,
                },
                {
                    "arm": "my_custom_heur",
                    "block_number": 1,
                    "mean_gap_pct": 0.6,
                    "median_gap_pct": 0.6,
                    "max_gap_pct": 0.7,
                    "wins_vs_base": 2,
                    "n_instances": 2,
                    "mean_repeat_std_pct": 0.06,
                    "contribution": 0.026,
                    "ci_low": 0.020,
                    "ci_high": 0.032,
                },
                {
                    "arm": "base",
                    "block_number": None,
                    "mean_gap_pct": 3.2,
                    "median_gap_pct": 3.2,
                    "max_gap_pct": 3.4,
                    "wins_vs_base": 0,
                    "n_instances": 2,
                    "mean_repeat_std_pct": 0.1,
                    "contribution": 0.0,
                    "ci_low": 0.0,
                    "ci_high": 0.0,
                },
            ],
            "cumulative_curve": [
                {"k": 0, "label": "base", "mean_gap_pct": 3.2, "median_gap_pct": 3.2, "max_gap_pct": 3.4, "pct_total_gain_recovered": 0.0, "repeat_means_pct": [3.1, 3.3]},
                {"k": 1, "label": "my_custom_heur", "mean_gap_pct": 0.6, "median_gap_pct": 0.6, "max_gap_pct": 0.7, "pct_total_gain_recovered": 92.9, "repeat_means_pct": [0.55, 0.65]},
            ],
            "ranked_components": [
                {
                    "rank": 1,
                    "id": "my_custom_heur",
                    "block_number": 1,
                    "best_arm": "my_custom_heur",
                    "mean_gap_pct": 0.6,
                    "wins_vs_base": 2,
                    "n_instances": 2,
                    "mean_repeat_std_pct": 0.06,
                    "max_repeat_std_pct": 0.08,
                    "contribution": 0.026,
                    "snr": 10.4,
                    "contribution_per_100_lines": 0.065,
                    "sign": "helps",
                    "measured_individually": True,
                },
                {
                    "rank": 2,
                    "id": "my_other_cut",
                    "block_number": 2,
                    "best_arm": "my_other_cut",
                    "mean_gap_pct": 3.25,
                    "wins_vs_base": 0,
                    "n_instances": 2,
                    "mean_repeat_std_pct": 0.1,
                    "max_repeat_std_pct": 0.12,
                    "contribution": -0.0005,
                    "snr": 0.2,
                    "contribution_per_100_lines": -0.002,
                    "sign": "neutral",
                    "measured_individually": True,
                },
            ],
            "combination_confirmation": {},
        }
        regression_results = {
            "passed": True,
            "instance_sets": [
                {
                    "name": "ctrl_set",
                    "problem_type": "mip",
                    "passed": True,
                    "modes": {
                        "default": {
                            "passed": True,
                            "mean_loss_pct": 0.0,
                            "max_allowed_loss_pct": 1.0,
                            "gates": {"feasibility": True},
                            "per_instance": {
                                "ctrl_inst_99": {
                                    "base_gap_pct": 0.0,
                                    "all_gap_pct": 0.0,
                                    "delta_pct": 0.0,
                                    "mean_solve_time_s": 5.0,
                                    "statuses": ["OPTIMAL"],
                                }
                            },
                        }
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            plots = generate_plots(
                ablation_results, handoff_summary, tdir / "plots", variant_label="v2_exp42", repeats=2
            )
            self.assertEqual(len(plots), 3)
            report_path = tdir / "ablation_report.md"
            write_final_ablation_report(
                components=[c1, c2, c3],
                coverage=cov,
                handoff_summary=handoff_summary,
                ablation_results=ablation_results,
                regression_results=regression_results,
                plots=plots,
                output_path=report_path,
                backend_label="local",
                variant_name="v2_exp42",
                handoff_name="my-handoff-xyz",
                base_commit="1234abcd",
            )
            md = report_path.read_text(encoding="utf-8")
            self.assertIn("# Ablation Testing Report: `v2_exp42` (`my-handoff-xyz`)", md)
            self.assertIn("> **Base commit:** `1234abcd`", md)
            self.assertIn("`#1 my_custom_heur` carries the primary gain", md)
            self.assertIn("`my_other_cut`", md)
            self.assertIn("`ctrl_inst_99`", md)
            self.assertIn("1 logging (`#3 my_diag_logs`)", md)
            for forbidden in ("924d25d", "handoff-pr8u6zm", "graph_lns", "mir_int_pivot", "germanrr", "Gurobi"):
                self.assertNotIn(forbidden, md)

    def test_bypass_and_user_override_risk_detection(self) -> None:
        patch_path = HANDOFF_DIR / "924d25d-vs-vanilla.patch"
        cmap = load_component_map(COMPONENT_MAP)
        comps, cov = decompose_with_rules(patch_path, cmap, RULES_PATH)
        self.assertTrue(cov["exhaustive"])
        by_id = {c.id: c for c in comps}
        # Early-return short-circuit bypass in mutation() (#5 graph_lns)
        self.assertIn("bypass_risk", by_id["graph_lns"].sources.get("triage_flags", []))
        self.assertIn("replace_risk", by_id["graph_lns"].sources.get("triage_flags", []))
        # Loop guard-flag bypass in recursive_submip() (#7 guided_rins)
        self.assertIn("bypass_risk", by_id["guided_rins"].sources.get("triage_flags", []))
        self.assertIn("replace_risk", by_id["guided_rins"].sources.get("triage_flags", []))
        # User-setting overwrite (#4 force_pdlp_root_lp)
        self.assertIn("user_override_risk", by_id["force_pdlp_root_lp"].sources.get("triage_flags", []))

        # Auto-mode preserves 100% disjoint coverage
        auto_comps, auto_cov = decompose_auto(patch_path, cmap)
        self.assertTrue(auto_cov["exhaustive"])
        self.assertEqual(auto_cov["covered_added"], 1512)
        self.assertEqual(auto_cov["covered_removed"], 116)


class TestStep1MinimalIntake(unittest.TestCase):
    def test_detect_patch_layers(self) -> None:
        from ablation_kit.intake import detect_patch_layers

        py_diff = (
            "--- a/python/cuopt/cuopt/linear_programming/solver.py\n"
            "+++ b/python/cuopt/cuopt/linear_programming/solver.py\n"
            "@@ -1 +1 @@\n-x = 1\n+x = 2\n"
        )
        res_py = detect_patch_layers(py_diff)
        self.assertEqual(res_py["layers"], ["python"])
        self.assertFalse(res_py["requires_cpp_build"])

        mixed_diff = (
            "--- a/cpp/src/mip/heuristics/lns.cu\n"
            "+++ b/cpp/src/mip/heuristics/lns.cu\n"
            "@@ -1 +1 @@\n-a\n+b\n"
            "--- a/python/cuopt_server/cuopt_server/routes.py\n"
            "+++ b/python/cuopt_server/cuopt_server/routes.py\n"
            "@@ -1 +1 @@\n-a\n+b\n"
        )
        res_mix = detect_patch_layers(mixed_diff)
        self.assertTrue(res_mix["requires_cpp_build"])
        self.assertIn("cpp_cuda", res_mix["layers"])
        self.assertIn("server", res_mix["layers"])

    def test_init_static_from_raw_patch_only(self) -> None:
        from ablation_kit.intake import init_run_spec

        cuopt_repo = ROOT / "cuopt"
        if not (cuopt_repo / ".git").exists():
            self.skipTest("Local cuopt repo not present")

        patch_path = HANDOFF_DIR / "924d25d-vs-vanilla.patch"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_static"
            info = init_run_spec(
                output_dir=out_dir,
                patch_file=patch_path,
                cuopt_repo=cuopt_repo,
                explicit_base="7d4f913",
                mode="auto",
            )
            self.assertEqual(info["mode"], "static")
            self.assertTrue(info["ready"], f"Unexpected blockers: {info['missing_tier_c']}")
            self.assertTrue(info["validation"]["valid"])
            self.assertEqual(info["validation"]["mode"], "static")
            self.assertTrue((out_dir / "run_spec.yaml").exists())
            spec = yaml.safe_load((out_dir / "run_spec.yaml").read_text(encoding="utf-8"))
            self.assertTrue(spec["code"]["base_verified"])
            self.assertTrue(spec["code"]["requires_cpp_build"])
            self.assertEqual(spec["build"]["strategy"], "none_static_only")
            # Auto-mode validate_input_directory picks static without requiring results.json
            self.assertTrue(validate_input_directory(out_dir / "ablation-input", mode="auto")["valid"])

    def test_init_live_with_plain_mps_folder_and_optional_refs(self) -> None:
        from unittest.mock import patch as mock_patch
        from ablation_kit.intake import init_run_spec

        cuopt_repo = ROOT / "cuopt"
        if not (cuopt_repo / ".git").exists():
            self.skipTest("Local cuopt repo not present")

        patch_path = HANDOFF_DIR / "924d25d-vs-vanilla.patch"
        fake_env = {
            "cuopt_repo": str(cuopt_repo),
            "detected_builds": [],
            "cpu_count": 32,
            "recommended_threads_per_gpu": 16,
            "gpus": {
                "nvidia_smi_available": True,
                "gpus": [{"index": 0, "idle_exclusive": True}],
                "idle_exclusive_gpu_ids": [0, 1],
                "busy_gpu_ids": [],
            },
            "tools": {"git": True, "gh": False, "cmake": True, "ninja": True, "taskset": True},
        }
        with tempfile.TemporaryDirectory() as tmp:
            inst_dir = Path(tmp) / "mps_folder"
            inst_dir.mkdir()
            (inst_dir / "prob_a.mps").write_text("NAME prob_a\nENDATA\n", encoding="utf-8")
            (inst_dir / "prob_b.mps.gz").write_bytes(b"fake-gz")

            # Case 1: no references -> falls back to primal_gap_to_base
            out_no_ref = Path(tmp) / "run_live_no_ref"
            with mock_patch("ablation_kit.intake.detect_environment", return_value=fake_env):
                info = init_run_spec(
                    output_dir=out_no_ref,
                    patch_file=patch_path,
                    cuopt_repo=cuopt_repo,
                    explicit_base="7d4f913",
                    instances_source=inst_dir,
                )
            self.assertEqual(info["mode"], "live")
            self.assertTrue(info["ready"], f"Unexpected blockers: {info['missing_tier_c']}")
            self.assertEqual(info["proposed_defaults"]["metric"], "primal_gap_to_base")
            self.assertEqual(info["proposed_defaults"]["instances_count"], 2)
            self.assertTrue(validate_input_directory(out_no_ref / "ablation-input", mode="live")["valid"])
            # Strict handoff validation still fails because results.json is absent
            self.assertFalse(validate_input_directory(out_no_ref / "ablation-input", mode="handoff")["valid"])

            # Case 2: with CSV reference scores -> picks primal_gap_to_reference
            ref_csv = Path(tmp) / "refs.csv"
            ref_csv.write_text("instance,objective\nprob_a,123.45\nprob_b,678.90\n", encoding="utf-8")
            out_ref = Path(tmp) / "run_live_with_ref"
            with mock_patch("ablation_kit.intake.detect_environment", return_value=fake_env):
                info_ref = init_run_spec(
                    output_dir=out_ref,
                    patch_file=patch_path,
                    cuopt_repo=cuopt_repo,
                    explicit_base="7d4f913",
                    instances_source=inst_dir,
                    references_path=ref_csv,
                )
            self.assertTrue(info_ref["ready"])
            self.assertEqual(info_ref["proposed_defaults"]["metric"], "primal_gap_to_reference")
            links = yaml.safe_load(
                (out_ref / "ablation-input" / "instances" / "instance_links.yaml").read_text(encoding="utf-8")
            )
            by_name = {i["name"]: i for i in links["instances"]}
            self.assertAlmostEqual(by_name["prob_a"]["reference_objective"], 123.45)
            self.assertAlmostEqual(by_name["prob_b"]["reference_objective"], 678.90)

    def test_cli_doctor_and_init(self) -> None:
        cuopt_repo = ROOT / "cuopt"
        if not (cuopt_repo / ".git").exists():
            self.skipTest("Local cuopt repo not present")
        self.assertEqual(cli_main(["doctor", "--cuopt-repo", str(cuopt_repo)]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(
                [
                    "init",
                    "--patch",
                    str(HANDOFF_DIR / "924d25d-vs-vanilla.patch"),
                    "--cuopt-repo",
                    str(cuopt_repo),
                    "--base-commit",
                    "7d4f913",
                    "--output-dir",
                    tmp,
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp) / "run_spec.yaml").exists())


class TestStep3BuildAndSmoke(unittest.TestCase):
    def test_ld_library_path_orders_rmm_before_conda(self) -> None:
        from ablation_kit.toggle_builder import build_runtime_ld_library_path

        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "build"
            rmm = bdir / "_deps" / "rmm-build"
            rmm.mkdir(parents=True)
            ld = build_runtime_ld_library_path(bdir)
            parts = ld.split(":")
            self.assertEqual(parts[0], str(bdir.resolve()))
            self.assertEqual(parts[1], str(rmm.resolve()))

    def test_compile_skips_cpp_for_python_only_and_dry_run_uses_build_sh(self) -> None:
        from ablation_kit.toggle_builder import compile_toggle_build

        with tempfile.TemporaryDirectory() as tmp:
            spec_py = Path(tmp) / "py_spec.yaml"
            spec_py.write_text(yaml.safe_dump({
                "code": {"variant_id": "pyfix", "requires_cpp_build": False},
                "build": {"cuopt_repo": tmp},
            }), encoding="utf-8")
            r_py = compile_toggle_build(spec_py)
            self.assertTrue(r_py["skipped_cpp_build"])

            spec_cpp = Path(tmp) / "cpp_spec.yaml"
            spec_cpp.write_text(yaml.safe_dump({
                "code": {"variant_id": "cppfix", "requires_cpp_build": True},
                "build": {"cuopt_repo": tmp, "worktree_dir": tmp},
            }), encoding="utf-8")
            r_cpp = compile_toggle_build(spec_cpp, dry_run=True)
            self.assertTrue(r_cpp["dry_run"])
            self.assertIn("./build.sh libcuopt", r_cpp["command"])

    def test_gate_b_smoke_runner(self) -> None:
        from ablation_kit.toggle_builder import run_gate_b_smoke

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            mock_cli = t / "cuopt_cli"
            mock_cli.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"${CUOPT_ABL_ALL_OFF:-0}\" == \"1\" ]]; then\n"
                "  echo 'Status: Optimal'\n  echo 'Best objective 100.0, best bound 90.0, gap 10.0%'\n"
                "else\n"
                "  echo 'Status: Optimal'\n  echo 'Best objective 95.0, best bound 90.0, gap 5.26%'\n"
                "fi\n",
                encoding="utf-8",
            )
            mock_cli.chmod(0o755)
            inst = t / "tiny.mps"
            inst.write_text("NAME tiny\nENDATA\n", encoding="utf-8")
            spec = t / "run_spec.yaml"
            spec.write_text(yaml.safe_dump({
                "build": {"cuopt_cli": str(mock_cli)},
                "run_config": {"gpus": [0]},
            }), encoding="utf-8")
            rep = run_gate_b_smoke(spec, inst)
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["deterministic_base"])
            self.assertTrue(rep["all_on_differs_from_base"])
            self.assertTrue((t / "gate_b_report.json").exists())


class TestStep4LiveExecution(unittest.TestCase):
    def test_auto_retire_busy_gpu_and_resume_cache(self) -> None:
        from unittest.mock import patch as mock_patch
        from ablation_kit.backends import LocalCuOptBackend
        from ablation_kit.models import Component

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            mock_cli = t / "cuopt_cli"
            mock_cli.write_text(
                "#!/usr/bin/env bash\n"
                "echo 'Status: Optimal'\n"
                "echo 'Best objective 90.0, best bound 90.0, gap 0.0%'\n",
                encoding="utf-8",
            )
            mock_cli.chmod(0o755)
            inst = t / "p1.mps"
            inst.write_text("NAME p1\nENDATA\n", encoding="utf-8")

            # GPU 0 is busy (foreign PID), GPU 1 is clean -> backend must retire GPU 0 and finish on GPU 1
            fake_gpu = {"nvidia_smi_available": True, "idle_exclusive_gpu_ids": [1], "busy_gpu_ids": [0]}
            backend = LocalCuOptBackend(
                driver_script=None, instances_dir=None, output_root=t / "out",
                num_cpu_threads=4, gpus=[0, 1], cuopt_cli_path=mock_cli, enforce_exclusive_gpu=True,
            )
            comp = Component(
                id="c1", block_number=1, title="c1", group="g", layer="native", area="a",
                type="algorithmic", mechanism="m", files=["x.cu"], lines_added=10, lines_removed=0,
                toggle="CUOPT_ABL_C1",
            )
            with mock_patch("ablation_kit.backends.detect_gpus", return_value=fake_gpu):
                recs = backend.run_arm("base", [comp], set(), [{"name": "p1", "path": str(inst)}], 10, 1)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].objective, 90.0)
            self.assertIn(0, backend.retired_gpus)
            self.assertEqual(recs[0].diagnostics["gpu_id"], 1)
            self.assertTrue((t / "out/base/claimed/run-1/p1/result.json").exists())

    def test_two_stage_adaptive_skip_all_general_and_gap_vs_base(self) -> None:
        from ablation_kit.ablation_runner import run_live_two_stage
        from ablation_kit.backends import ExecutionBackend
        from ablation_kit.models import Component, RunRecord

        class _FakeBackend(ExecutionBackend):
            def __init__(self) -> None:
                self.arms_run: list[str] = []

            def run_arm(self, arm_name, components, enabled_ids, instances, time_limit, repeats, settings_mode="claimed", mode_overrides=None, extra_env=None, split_map=None, instance_class="default"):
                self.arms_run.append(arm_name)
                obj_val = 100.0 if arm_name == "base" else (90.0 if "c1" in enabled_ids else 98.0)
                return [
                    RunRecord(
                        arm=arm_name, instance=i["name"], repeat=r, problem_type="MILP",
                        instance_split="dev", instance_class=instance_class, settings_mode=settings_mode,
                        status="FeasibleFound", sense="minimize", objective=obj_val, dual_bound=85.0,
                        reference_objective=i.get("reference_objective"), solve_time=1.0, total_time=1.0,
                        time_limit=time_limit,
                    )
                    for r in range(1, repeats + 1) for i in instances
                ]

        comps = [
            Component(id="c1", block_number=1, title="c1", group="g", layer="native", area="a", type="algorithmic", mechanism="m", files=["a.cu"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C1", triage_status="include"),
            Component(id="c2", block_number=2, title="c2", group="g", layer="native", area="a", type="algorithmic", mechanism="m", files=["b.cu"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C2", triage_status="include"),
            Component(id="bad", block_number=3, title="bad", group="g", layer="native", area="a", type="algorithmic", mechanism="m", files=["c.cu"], lines_added=2, lines_removed=2, toggle="CUOPT_ABL_BAD", triage_status="filter_rejected"),
        ]
        insts = [{"name": f"inst-{i}"} for i in range(1, 5)]  # 4 instances -> skips Stage 1, no refs -> gap_vs_base
        with tempfile.TemporaryDirectory() as tmp:
            fb = _FakeBackend()
            res = run_live_two_stage(comps, fb, insts, output_dir=Path(tmp), time_limit=10, repeats=2)
            self.assertFalse(res["used_stage1"])
            self.assertTrue(res["has_all_general"])
            self.assertEqual(res["scoring_mode"], "gap_vs_base")
            self.assertIn("all_general", fb.arms_run)
            self.assertAlmostEqual(res["stage2_summary"]["c1"]["gain_vs_base_pts"], 10.0, places=3)
            self.assertEqual(res["stage2_summary"]["c1"]["wins_ties_losses"], (4, 0, 0))


class TestStep5ReportAndHandoff(unittest.TestCase):
    def test_generate_live_report_and_winning_diff(self) -> None:
        from ablation_kit.ablation_runner import run_live_two_stage
        from ablation_kit.backends import ExecutionBackend
        from ablation_kit.cli import main as cli_main
        from ablation_kit.decomposer import write_manifest
        from ablation_kit.models import Component, RunRecord
        from ablation_kit.patch_parser import parse_unified_diff

        patch_text = (
            "diff --git a/cpp/src/mip/a.cu b/cpp/src/mip/a.cu\n"
            "--- a/cpp/src/mip/a.cu\n+++ b/cpp/src/mip/a.cu\n@@ -1 +1,2 @@\n int x = 1;\n+int win_feat = 42;\n"
            "diff --git a/cpp/src/mip/b.cu b/cpp/src/mip/b.cu\n"
            "--- a/cpp/src/mip/b.cu\n+++ b/cpp/src/mip/b.cu\n@@ -1 +1,2 @@\n int y = 1;\n+int noop_feat = 0;\n"
        )

        class _FakeBackend(ExecutionBackend):
            retired_gpus = {3}

            def run_arm(self, arm_name, components, enabled_ids, instances, time_limit, repeats, settings_mode="claimed", mode_overrides=None, extra_env=None, split_map=None, instance_class="default"):
                obj = 90.0 if "c1" in enabled_ids else 100.0
                return [
                    RunRecord(
                        arm=arm_name, instance=i["name"], repeat=r, problem_type="MILP",
                        instance_split="dev", instance_class=instance_class, settings_mode=settings_mode,
                        status="FeasibleFound", sense="minimize", objective=obj, dual_bound=85.0,
                        reference_objective=None, solve_time=1.0, total_time=1.0, time_limit=time_limit,
                    )
                    for r in range(1, repeats + 1) for i in instances
                ]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            patch_p = work / "ablation-input/code/patch.diff"
            patch_p.parent.mkdir(parents=True, exist_ok=True)
            patch_p.write_text(patch_text, encoding="utf-8")
            _, all_lines = parse_unified_diff(patch_text)
            c1_uids = [cl.uid for cl in all_lines if cl.file_path == "cpp/src/mip/a.cu"]
            c2_uids = [cl.uid for cl in all_lines if cl.file_path == "cpp/src/mip/b.cu"]

            comps = [
                Component(id="c1", block_number=1, title="win", group="g", layer="native", area="mip_heuristics", type="algorithmic", mechanism="m", files=["cpp/src/mip/a.cu"], lines_added=1, lines_removed=0, toggle="CUOPT_ABL_C1", triage_status="include", line_uids=c1_uids),
                Component(id="c2", block_number=2, title="noop", group="g", layer="native", area="mip_heuristics", type="algorithmic", mechanism="m", files=["cpp/src/mip/b.cu"], lines_added=1, lines_removed=0, toggle="CUOPT_ABL_C2", triage_status="include", line_uids=c2_uids),
            ]
            write_manifest(comps, work / "component_manifest.yaml")
            spec_p = work / "run_spec.yaml"
            spec_p.write_text(yaml.safe_dump({
                "mode": "live",
                "code": {"base_commit": "deadbeef", "patch_path": str(patch_p)},
                "run_config": {"gpus": [0, 3], "threads_per_gpu": 8},
                "build": {"cuopt_repo": None},
            }), encoding="utf-8")

            insts = [{"name": f"inst-{i}"} for i in range(1, 5)]
            run_live_two_stage(comps, _FakeBackend(), insts, output_dir=work / "results", time_limit=10, repeats=2)

            rc = cli_main(["report", "--run-spec", str(spec_p)])
            self.assertEqual(rc, 0)
            summary = (work / "SUMMARY.md").read_text(encoding="utf-8")
            self.assertIn("**MERGE**", summary)
            self.assertIn("Retired GPUs mid-run", summary)
            self.assertIn("[3]", summary)
            self.assertTrue((work / "plots/component_ranking.png").exists())
            self.assertTrue((work / "plots/instance_heatmap.png").exists())
            win_diff = (work / "handoff/winning_components.diff").read_text(encoding="utf-8")
            self.assertIn("win_feat", win_diff)
            self.assertNotIn("noop_feat", win_diff)


class TestTask2PRSplitterAndBugAudit(unittest.TestCase):
    def test_multi_layer_pr_split_bug_audit_and_stacked_branches(self) -> None:
        import subprocess
        from ablation_kit.cli import main as cli_main
        from ablation_kit.decomposer import write_manifest
        from ablation_kit.models import Component
        from ablation_kit.patch_parser import parse_unified_diff
        from ablation_kit.pr_splitter import audit_patch_diff

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            repo = t / "fake_cuopt"
            repo.mkdir()
            # Create a tiny real git repo to test isolated worktree + stacked branches end-to-end
            for rel, body in (
                ("cpp/src/mip/heur.cu", "int heur() { return 0; }\n"),
                ("cpp/src/mip/solver_settings.cu", "int cut_passes = 10;\n"),
                ("python/cuopt/linear_programming/solver.py", "def solve(): return 1\n"),
                ("python/cuopt/tests/test_solver.py", "def test_ok(): assert True\n"),
            ):
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            git = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True)
            git("init")
            git("config", "user.name", "tester")
            git("config", "user.email", "tester@local")
            git("add", "-A")
            git("commit", "-m", "base")
            base_sha = git("rev-parse", "HEAD").stdout.strip()

            # Modify files across 3 layers + introduce a settings default mismatch bug (.cu without .hpp)
            (repo / "cpp/src/mip/heur.cu").write_text("int heur() { return 42; }\n", encoding="utf-8")
            (repo / "cpp/src/mip/solver_settings.cu").write_text("int cut_passes = 4;\n", encoding="utf-8")
            (repo / "python/cuopt/linear_programming/solver.py").write_text("def solve(): return 42\n", encoding="utf-8")
            (repo / "python/cuopt/tests/test_solver.py").write_text("def test_ok(): assert 42 == 42\n", encoding="utf-8")
            diff_text = git("diff").stdout
            git("checkout", "--", ".")

            work = t / "run_split"
            patch_p = work / "ablation-input/code/patch.diff"
            patch_p.parent.mkdir(parents=True, exist_ok=True)
            patch_p.write_text(diff_text, encoding="utf-8")

            _, all_lines = parse_unified_diff(diff_text)
            by_file = lambda fp: [cl.uid for cl in all_lines if cl.file_path == fp]
            comps = [
                Component(
                    id="heur_feat", block_number=1, title="New LNS heuristic", group="g", layer="native",
                    area="mip_heuristics", type="algorithmic", mechanism="m",
                    files=["cpp/src/mip/heur.cu", "python/cuopt/linear_programming/solver.py", "python/cuopt/tests/test_solver.py"],
                    lines_added=3, lines_removed=3, toggle="CUOPT_ABL_HEUR", triage_status="include", owner="alice",
                    line_uids=by_file("cpp/src/mip/heur.cu") + by_file("python/cuopt/linear_programming/solver.py") + by_file("python/cuopt/tests/test_solver.py"),
                ),
                Component(
                    id="settings_bug", block_number=2, title="Change default cut passes", group="g", layer="native",
                    area="mip_settings", type="default_change", mechanism="m",
                    files=["cpp/src/mip/solver_settings.cu"], lines_added=1, lines_removed=1,
                    toggle="CUOPT_ABL_SET", triage_status="include", owner="bob",
                    line_uids=by_file("cpp/src/mip/solver_settings.cu"),
                ),
            ]
            write_manifest(comps, work / "component_manifest.yaml")
            spec_p = work / "run_spec.yaml"
            spec_p.write_text(yaml.safe_dump({
                "mode": "static",
                "code": {"base_commit": base_sha, "patch_path": str(patch_p)},
                "build": {"cuopt_repo": str(repo)},
            }), encoding="utf-8")

            # Verify bug audit catches .cu settings default mismatch without matching .hpp
            findings = audit_patch_diff(diff_text, comps)
            self.assertTrue(any(f["kind"] == "default_mismatch_bug" for f in findings))

            # Run CLI split-prs (Option A: patch folders + stacked local branches in isolated worktree)
            rc = cli_main(["split-prs", "--run-spec", str(spec_p)])
            self.assertEqual(rc, 0)

            plan = json.loads((work / "prs/pr_plan.json").read_text(encoding="utf-8"))
            # Must split into 4 layer-separated PRs: 2 C++ features + 1 Python bindings + 1 Tests
            self.assertEqual(plan["pr_count"], 4)
            layers = [p["layer"] for p in plan["prs"]]
            self.assertEqual(layers, ["cpp_solver", "cpp_solver", "python_bindings", "tests"])
            self.assertEqual(plan["prs"][2]["depends_on_prs"], ["pr-01-heur-feat"])
            self.assertEqual(plan["prs"][3]["depends_on_prs"], ["pr-01-heur-feat"])
            for p in plan["prs"]:
                self.assertTrue(p["applies_cleanly"], f"PR failed to apply cleanly: {p}")
                self.assertTrue((Path(p["dir"]) / "patch.diff").exists())
                self.assertTrue((Path(p["dir"]) / "PR.md").exists())
                self.assertTrue((Path(p["dir"]) / "audit.md").exists())
                self.assertIsNotNone(p["branch"])

            # Main repo working tree must remain completely untouched
            self.assertEqual(git("status", "--porcelain").stdout.strip(), "")


class TestSmokeRegressionFixes(unittest.TestCase):
    def test_log_parser_handles_inf_bound_and_cpufj_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "solver.log"
            log.write_text(
                "New solution from early primal heuristics (CPUFJ). Objective +5.504195e+08. Time 57.372\n"
                "Time limit reached after presolve\n"
                "Best objective 5.504195e+08, best bound -inf, gap inf%.\n",
                encoding="utf-8",
            )
            diag = parse_solver_log(log)
            self.assertAlmostEqual(diag["logged_best_objective"], 5.504195e8, places=1)
            self.assertIsNone(diag["logged_best_bound"])
            self.assertIsNone(diag["logged_gap_pct"])
            self.assertEqual(diag["final_incumbent_source"], "cpufj")

    def test_gate_b_fails_when_no_objective_or_bound_produced(self) -> None:
        from ablation_kit.toggle_builder import run_gate_b_smoke

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            mock_cli = t / "cuopt_cli"
            mock_cli.write_text("#!/usr/bin/env bash\necho 'Time limit reached before main solve'\n", encoding="utf-8")
            mock_cli.chmod(0o755)
            inst = t / "p.mps"
            inst.write_text("NAME p\nENDATA\n", encoding="utf-8")
            spec_p = t / "run_spec.yaml"
            spec_p.write_text(yaml.safe_dump({"build": {}, "run_config": {"gpus": [0], "threads_per_gpu": 8}}), encoding="utf-8")
            rep = run_gate_b_smoke(spec_p, inst, cuopt_cli=mock_cli, time_limit=5)
            self.assertFalse(rep["passed"])
            self.assertFalse(rep["has_signal"])
            self.assertIsNotNone(rep["warning"])

    def test_no_data_verdict_and_cuopt_settings_table_mismatch_and_area_match(self) -> None:
        from ablation_kit.decomposer import _short_fn_name, match_area
        from ablation_kit.pr_splitter import audit_patch_diff
        from ablation_kit.review import _verdict_for_arm

        # NaN / 0-instance arm must be NO_DATA or FAILED, never BUG
        self.assertEqual(_verdict_for_arm("graph_lns", {"n_instances": 0, "mean_gap_pct": float("nan"), "failed_runs": 2}, 0.0), "FAILED")
        self.assertEqual(_verdict_for_arm("graph_lns", {"n_instances": 0, "mean_gap_pct": float("nan"), "failed_runs": 0}, 0.0), "NO_DATA")

        # Clean C++ method extraction & component_map area matching via `paths`
        self.assertEqual(_short_fn_name("void branch_and_bound_t<i_t, f_t>::mutation(diving_t& d)", "fallback"), "mutation")
        cmap = load_component_map(COMPONENT_MAP)
        self.assertEqual(match_area("cpp/src/cuts/cuts.cpp", "generate_cuts", cmap)["id"], "cuts")

        # cuOpt settings table entry mismatch (`&mip_settings.max_cut_passes`)
        diff = (
            "diff --git a/cpp/src/math_optimization/solver_settings.cu b/cpp/src/math_optimization/solver_settings.cu\n"
            "--- a/cpp/src/math_optimization/solver_settings.cu\n+++ b/cpp/src/math_optimization/solver_settings.cu\n"
            "@@ -1 +1 @@\n-{CUOPT_MIP_CUT_PASSES, &mip_settings.max_cut_passes, -1, 100, 10},\n"
            "+{CUOPT_MIP_CUT_PASSES, &mip_settings.max_cut_passes, -1, 100, 4},\n"
        )
        findings = audit_patch_diff(diff, [])
        self.assertTrue(any(f["kind"] == "default_mismatch_bug" and "max_cut_passes" in f["message"] for f in findings))

    def test_fawcett_hoos_greedy_3way_synergy_and_drop_one(self) -> None:
        from ablation_kit.ablation_runner import run_live_two_stage
        from ablation_kit.backends import ExecutionBackend
        from ablation_kit.models import Component, RunRecord

        class _Synergy3Backend(ExecutionBackend):
            def run_arm(self, arm_name, components, enabled_ids, instances, time_limit, repeats, settings_mode="claimed", mode_overrides=None, extra_env=None, split_map=None, instance_class="default"):
                # 3-way chain: c_main alone=12%, +c_syn1=7%, +c_syn1+c_syn2=4% (matches all=4%).
                # Both c_syn1 and c_syn2 look weak alone on base (32% / 33% vs base=35%).
                m, s1, s2, mid = ("c_main" in enabled_ids), ("c_syn1" in enabled_ids), ("c_syn2" in enabled_ids), ("c_mid" in enabled_ids)
                if m and s1 and s2:
                    obj = 104.0
                elif m and s1:
                    obj = 107.0
                elif m:
                    obj = 112.0
                elif mid:
                    obj = 122.0
                elif s1:
                    obj = 132.0
                elif s2:
                    obj = 133.0
                else:
                    obj = 135.0
                return [
                    RunRecord(arm=arm_name, instance=inst["name"], repeat=r, settings_mode=settings_mode, status="Optimal", objective=obj, reference_objective=100.0)
                    for r in range(1, repeats + 1)
                    for inst in instances
                ]

        comps = [
            Component(id="c_main", block_number=1, title="Main anchor", group="g", layer="native", area="a", type="algorithmic", mechanism="", files=["a.cpp"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C_MAIN", triage_status="include"),
            Component(id="c_mid", block_number=2, title="Moderate solo", group="g", layer="native", area="a", type="algorithmic", mechanism="", files=["b.cpp"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C_MID", triage_status="include"),
            Component(id="c_syn1", block_number=3, title="Synergy 1", group="g", layer="native", area="a", type="algorithmic", mechanism="", files=["c.cpp"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C_SYN1", triage_status="include"),
            Component(id="c_syn2", block_number=4, title="Synergy 2", group="g", layer="native", area="a", type="algorithmic", mechanism="", files=["d.cpp"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C_SYN2", triage_status="include"),
            Component(id="c_noise", block_number=5, title="Noise", group="g", layer="native", area="a", type="algorithmic", mechanism="", files=["e.cpp"], lines_added=10, lines_removed=0, toggle="CUOPT_ABL_C_NOISE", triage_status="include"),
        ]
        insts = [{"name": f"inst-{i}", "path": f"/tmp/inst-{i}.mps", "reference_objective": 100.0} for i in range(10)]
        backend = _Synergy3Backend()

        with tempfile.TemporaryDirectory() as tmp:
            res_g = run_live_two_stage(comps, backend, insts, output_dir=Path(tmp) / "greedy", time_limit=10, repeats=2, stage1_instances=5, top_k=2, strategy="greedy", max_rounds=4)
            self.assertEqual(res_g["strategy"], "greedy")
            # Must discover c_main -> c_main+c_syn1 -> c_main+c_syn1+c_syn2 and early-stop at round 3 (100% >= 95%)
            self.assertEqual([r["added_component"] for r in res_g["greedy_path"]], ["c_main", "c_syn1", "c_syn2"])
            self.assertIn("c_main+c_syn1", res_g["stage2_summary"])
            self.assertIn("c_main+c_syn1+c_syn2", res_g["stage2_summary"])
            self.assertAlmostEqual(res_g["stage2_summary"]["c_main+c_syn1+c_syn2"]["mean_gap_pct"], 4.0, places=2)
            self.assertTrue((Path(tmp) / "greedy/greedy_path.json").exists())

            # drop_one still works cleanly
            res_d = run_live_two_stage(comps, backend, insts, output_dir=Path(tmp) / "drop", time_limit=10, repeats=2, stage1_instances=5, top_k=2, strategy="drop_one")
            self.assertIn("c_main", res_d["selected_top"])


if __name__ == "__main__":
    unittest.main()
