"""Parsers for cuOpt solver logs, incumbents.csv, metrics.json, and handoff results."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any

from ablation_kit.models import RunRecord

RE_EXPLORED = re.compile(
    r"Explored\s+(\d+)\s+nodes\s+\((\d+)\s+simplex iterations\)\s+in\s+([0-9.]+)s"
)
_NUM_OR_INF = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?|inf|nan)"
RE_BEST = re.compile(
    rf"Best objective\s+({_NUM_OR_INF}),\s+best bound\s+({_NUM_OR_INF}),\s+gap\s+({_NUM_OR_INF})%",
    re.IGNORECASE,
)
RE_LP_STATUS = re.compile(
    rf"Status:\s+\S+\s+Objective:\s+({_NUM_OR_INF})(?:.*?Time:\s+([0-9.]+)s)?",
    re.IGNORECASE,
)
RE_CUTPASS = re.compile(
    r"CutPass\s+(\d+):.*added\s+(\d+)\s+\(([^)]+)\).*obj\s+([+-]?[0-9.eE+-]+)"
)
RE_MIR = re.compile(
    r"MIR:\s+rows\s+(\d+)\s+single\s+(\d+)\s+aggr\s+(\d+)\s+cg\s+(\d+).*exit\s+(\S+)\s+time\s+([0-9.]+)s"
)
RE_PDLP_BOUND = re.compile(r"PDLP dual bound:\s+([+-]?[0-9.eE+-]+)\.\s+Time\s+([0-9.]+)")
RE_ROW_GCD = re.compile(r"Integer row side rounding:\s+(\d+)\s+rows tightened")
RE_TWO_ROW_CLIQUES = re.compile(r"Found\s+(\d+)\s+two-row cliques")
RE_CUT_STALL = re.compile(r"Root cut loop stopped after pass\s+(\d+):")
RE_EARLY_CPUFJ = re.compile(
    r"New solution from early primal heuristics \(CPUFJ\)\.\s+Objective\s+([+-]?[0-9.eE+-]+)\.\s+Time\s+([0-9.]+)"
)
RE_TABLE_ROW = re.compile(
    r"^([HSFRG\*])\s+.*?([+-]\d+\.\d+e[+-]\d+)\s+([+-]\d+\.\d+e[+-]\d+)\s+.*?([0-9.]+)%\s+([0-9.]+)\s*$"
)

SOURCE_LABELS = {
    "H": "heuristic",
    "S": "submip",
    "F": "feasibility_jump",
    "R": "rins",
    "G": "graph_lns",
    "*": "branch_and_bound",
}


def parse_solver_log(log_path: Path) -> dict[str, Any]:
    """Extract structured solver diagnostics and incumbent attribution from a cuOpt solver.log."""
    diag: dict[str, Any] = {
        "nodes_explored": 0,
        "simplex_iterations": 0,
        "logged_solve_seconds": None,
        "logged_best_objective": None,
        "logged_best_bound": None,
        "logged_gap_pct": None,
        "cut_passes_run": 0,
        "total_cuts_added": 0,
        "cut_stall_pass": None,
        "pdlp_dual_bounds": [],
        "row_gcd_tightened": 0,
        "two_row_cliques_found": 0,
        "mir_passes": 0,
        "mir_single_cuts": 0,
        "mir_aggregated_cuts": 0,
        "early_cpufj_incumbents": 0,
        "table_incumbents_by_source": {},
        "final_incumbent_source": None,
        "time_to_first_feasible_log": None,
    }
    if not log_path.exists():
        return diag

    last_source: str | None = None
    first_feas_time: float | None = None
    last_logged_obj: float | None = None

    for raw in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue

        m = RE_EARLY_CPUFJ.match(line)
        if m:
            diag["early_cpufj_incumbents"] += 1
            try:
                val = float(m.group(1))
                if math.isfinite(val):
                    last_logged_obj = val
            except ValueError:
                pass
            t = float(m.group(2))
            if first_feas_time is None:
                first_feas_time = t
            last_source = "cpufj"
            continue

        m = RE_TABLE_ROW.match(raw)
        if m:
            code = m.group(1)
            src = SOURCE_LABELS.get(code, code)
            try:
                val = float(m.group(2))
                if math.isfinite(val):
                    last_logged_obj = val
            except ValueError:
                pass
            t = float(m.group(5))
            if first_feas_time is None:
                first_feas_time = t
            diag["table_incumbents_by_source"][src] = (
                diag["table_incumbents_by_source"].get(src, 0) + 1
            )
            last_source = src
            continue

        m = RE_CUTPASS.search(line)
        if m:
            diag["cut_passes_run"] += 1
            diag["total_cuts_added"] += int(m.group(2))
            continue

        m = RE_MIR.search(line)
        if m:
            diag["mir_passes"] += 1
            diag["mir_single_cuts"] += int(m.group(2))
            diag["mir_aggregated_cuts"] += int(m.group(3))
            continue

        m = RE_PDLP_BOUND.search(line)
        if m:
            diag["pdlp_dual_bounds"].append(
                {"bound": float(m.group(1)), "time": float(m.group(2))}
            )
            continue

        m = RE_ROW_GCD.search(line)
        if m:
            diag["row_gcd_tightened"] += int(m.group(1))
            continue

        m = RE_TWO_ROW_CLIQUES.search(line)
        if m:
            diag["two_row_cliques_found"] += int(m.group(1))
            continue

        m = RE_CUT_STALL.search(line)
        if m:
            diag["cut_stall_pass"] = int(m.group(1))
            continue

        m = RE_EXPLORED.search(line)
        if m:
            diag["nodes_explored"] = int(m.group(1))
            diag["simplex_iterations"] = int(m.group(2))
            diag["logged_solve_seconds"] = float(m.group(3))
            continue

        m = RE_BEST.search(line)
        if m:
            obj_v, bnd_v, gap_v = float(m.group(1)), float(m.group(2)), float(m.group(3))
            if math.isfinite(obj_v):
                diag["logged_best_objective"] = obj_v
            if math.isfinite(bnd_v):
                diag["logged_best_bound"] = bnd_v
            if math.isfinite(gap_v):
                diag["logged_gap_pct"] = gap_v
            continue

        m = RE_LP_STATUS.search(line)
        if m:
            obj_v = float(m.group(1))
            if math.isfinite(obj_v):
                diag["logged_best_objective"] = obj_v
                diag["logged_best_bound"] = obj_v
                diag["logged_gap_pct"] = 0.0
            if m.group(2) and diag["logged_solve_seconds"] is None:
                diag["logged_solve_seconds"] = float(m.group(2))
            continue

    if diag["logged_best_objective"] is None and last_logged_obj is not None:
        diag["logged_best_objective"] = last_logged_obj
    diag["final_incumbent_source"] = last_source
    diag["time_to_first_feasible_log"] = first_feas_time
    return diag


def parse_incumbents_csv(csv_path: Path) -> list[tuple[float, float, float]]:
    """Read incumbents.csv -> list of (time_seconds, objective_value, dual_bound)."""
    if not csv_path.exists():
        return []
    entries: list[tuple[float, float, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row["time"])
                obj = float(row["objective_value"])
                bnd = float(row["dual_bound"])
                entries.append((t, obj, bnd))
            except (KeyError, ValueError):
                continue
    return entries


def load_handoff_run_records(
    handoff_dir: Path,
    dev_instances: set[str] | None = None,
) -> tuple[list[RunRecord], list[RunRecord]]:
    """Load all real RunRecords from handoff results/results.json + solves/.

    Returns:
      (patched_records, vanilla_reference_records)
    """
    results_path = handoff_dir / "results" / "results.json"
    data = json.loads(results_path.read_text(encoding="utf-8"))
    time_limit = float(data.get("time_limit_seconds", 600.0))
    dev_set = dev_instances or {"instance-01", "instance-02", "instance-03"}

    patched_records: list[RunRecord] = []
    vanilla_records: list[RunRecord] = []

    references = data.get("references", {})
    solves_root = handoff_dir / "results" / "solves"

    for inst_name, repeats in sorted(data.get("results", {}).items()):
        split = "dev" if inst_name in dev_set else "held_out"
        ref_obj = references.get(inst_name, {}).get("objective")

        for rep_str, rec in sorted(repeats.items(), key=lambda kv: int(kv[0])):
            rep = int(rep_str)
            case_dir = solves_root / f"run-{rep}" / inst_name
            metrics_path = case_dir / "metrics.json"
            inc_path = case_dir / "incumbents.csv"
            log_path = case_dir / "solver.log"

            mdata = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
            incumbents = parse_incumbents_csv(inc_path)
            diag = parse_solver_log(log_path)

            t_first = incumbents[0][0] if incumbents else diag.get("time_to_first_feasible_log")
            patched_records.append(
                RunRecord(
                    arm="all",
                    instance=inst_name,
                    repeat=rep,
                    problem_type="MILP",
                    instance_split=split,
                    instance_class=data.get("instance_class", "target"),
                    settings_mode="claimed",
                    status=rec.get("status", mdata.get("status", "Unknown")),
                    sense=mdata.get("sense", "minimize"),
                    objective=rec.get("objective", mdata.get("objective_value")),
                    dual_bound=mdata.get("dual_bound", diag.get("logged_best_bound")),
                    reference_objective=rec.get("reference_objective", ref_obj),
                    solve_time=mdata.get("solving_time", rec.get("driver_seconds")),
                    total_time=mdata.get("total_time", rec.get("driver_seconds")),
                    time_limit=float(mdata.get("time_limit", time_limit)),
                    time_to_first_feasible=t_first,
                    time_to_best=mdata.get("time_to_best"),
                    max_rows_violation=float(rec.get("max_rows_violation", 0.0)),
                    max_bounds_violation=float(rec.get("max_bounds_violation", 0.0)),
                    max_integrality_violation=float(rec.get("max_integrality_violation", 0.0)),
                    objective_error=float(rec.get("objective_error", 0.0)),
                    incumbents=incumbents,
                    incumbent_source=diag.get("final_incumbent_source"),
                    diagnostics=diag,
                    seed=rep,
                )
            )

        mean_van = data.get("mean_vanilla_objectives", {}).get(inst_name)
        if mean_van is not None:
            vanilla_records.append(
                RunRecord(
                    arm="base_vanilla_600s",
                    instance=inst_name,
                    repeat=1,
                    problem_type="MILP",
                    instance_split=split,
                    instance_class=data.get("instance_class", "target"),
                    settings_mode="claimed",
                    status="FeasibleFound",
                    sense="minimize",
                    objective=float(mean_van),
                    reference_objective=ref_obj,
                    solve_time=time_limit,
                    total_time=time_limit,
                    time_limit=time_limit,
                    seed=1,
                )
            )

    return patched_records, vanilla_records
