"""Step 2: Modular metrics, gates, aggregators, statistical tests, and custom metric loader."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from scipy import stats

from ablation_kit.models import RunRecord

MIP_ABS_TOL = 1e-5
MIP_INT_TOL = 1e-5
WORST_GAP = 10.0  # cap for missing/infeasible runs when aggregating


@dataclass
class MetricSpec:
    name: str
    category: str
    problem_types: tuple[str, ...]
    direction: str  # "minimize" | "maximize" | "gate"
    default_aggregator: str
    required_fields: tuple[str, ...]
    fn: Callable[[RunRecord], Optional[float]]


def _primal_gap_to_reference(r: RunRecord) -> Optional[float]:
    if r.objective is None or r.reference_objective is None:
        return None
    ref = r.reference_objective
    if not math.isfinite(r.objective) or not math.isfinite(ref):
        return None
    denom = max(abs(ref), 1e-9)
    if r.sense == "maximize":
        return (ref - r.objective) / denom
    return (r.objective - ref) / denom


def _signed_objective_delta(r: RunRecord) -> Optional[float]:
    return _primal_gap_to_reference(r)


def _primal_gap_to_virtual_best(r: RunRecord) -> Optional[float]:
    vbest = r.virtual_best_objective if r.virtual_best_objective is not None else r.reference_objective
    if r.objective is None or vbest is None:
        return None
    denom = max(abs(vbest), 1e-9)
    if r.sense == "maximize":
        return (vbest - r.objective) / denom
    return (r.objective - vbest) / denom


def _final_optimality_gap(r: RunRecord) -> Optional[float]:
    if r.objective is None or r.dual_bound is None:
        return None
    if not (math.isfinite(r.objective) and math.isfinite(r.dual_bound)):
        return None
    denom = abs(r.objective) + abs(r.dual_bound)
    if denom <= 1e-6:
        return 0.0
    return abs(r.objective - r.dual_bound) / denom


def _dual_gap_to_reference(r: RunRecord) -> Optional[float]:
    if r.dual_bound is None or r.reference_objective is None:
        return None
    denom = max(abs(r.reference_objective), 1e-9)
    if r.sense == "maximize":
        return (r.dual_bound - r.reference_objective) / denom
    return (r.reference_objective - r.dual_bound) / denom


def _primal_integral(r: RunRecord) -> Optional[float]:
    """Normalized primal integral over [0, time_limit] using incumbents trajectory."""
    ref = r.virtual_best_objective if r.virtual_best_objective is not None else r.reference_objective
    if ref is None or r.time_limit <= 0:
        return None
    if not r.incumbents:
        gap = _primal_gap_to_reference(r)
        return min(max(gap, 0.0), 1.0) * r.time_limit if gap is not None else r.time_limit

    pts = sorted(r.incumbents, key=lambda x: x[0])
    integral = 0.0
    prev_t = 0.0
    prev_gap = 1.0  # gamma(t) = 1 before first feasible incumbent
    denom = max(abs(ref), 1e-9)

    for t, obj, _ in pts:
        t_clamped = min(max(t, prev_t), r.time_limit)
        integral += prev_gap * (t_clamped - prev_t)
        raw_gap = (ref - obj) / denom if r.sense == "maximize" else (obj - ref) / denom
        prev_gap = min(max(raw_gap, 0.0), 1.0)
        prev_t = t_clamped
    if prev_t < r.time_limit:
        integral += prev_gap * (r.time_limit - prev_t)
    return integral


def _feasibility_gate(r: RunRecord) -> float:
    if r.objective is None or not math.isfinite(r.objective):
        return 0.0
    ok = (
        r.max_rows_violation <= MIP_ABS_TOL
        and r.max_bounds_violation <= MIP_INT_TOL
        and r.max_integrality_violation <= MIP_INT_TOL
    )
    return 1.0 if ok else 0.0


def _bound_validity_gate(r: RunRecord) -> float:
    if r.dual_bound is None or not math.isfinite(r.dual_bound):
        return 1.0  # no bound claimed
    tol = 1e-4 * max(1.0, abs(r.dual_bound))
    if r.objective is not None and math.isfinite(r.objective):
        if r.sense == "minimize" and r.dual_bound > r.objective + tol:
            return 0.0
        if r.sense == "maximize" and r.dual_bound < r.objective - tol:
            return 0.0
    if r.reference_objective is not None and math.isfinite(r.reference_objective):
        if r.sense == "minimize" and r.dual_bound > r.reference_objective + tol:
            return 0.0
        if r.sense == "maximize" and r.dual_bound < r.reference_objective - tol:
            return 0.0
    return 1.0


def _status_agreement_gate(r: RunRecord) -> float:
    valid_statuses = {"Optimal", "FeasibleFound", "TimeLimit", "WorkLimit"}
    if r.status not in valid_statuses:
        return 0.0
    if r.status in {"Optimal", "FeasibleFound"} and (r.objective is None or not math.isfinite(r.objective)):
        return 0.0
    return 1.0


def _failure_rate(r: RunRecord) -> float:
    if r.status not in {"Optimal", "FeasibleFound"} or r.objective is None:
        return 1.0
    if _feasibility_gate(r) < 1.0:
        return 1.0
    return 0.0


class MetricRegistry:
    """Registry holding built-in and user-supplied custom metrics and aggregators."""

    def __init__(self) -> None:
        self._metrics: dict[str, MetricSpec] = {}
        self._aggregators: dict[str, Callable[[list[float]], float]] = {}
        self._register_builtins()

    def register_metric(self, spec: MetricSpec) -> None:
        self._metrics[spec.name] = spec

    def register_aggregator(self, name: str, fn: Callable[[list[float]], float]) -> None:
        self._aggregators[name] = fn

    def get_metric(self, name: str) -> MetricSpec:
        if name not in self._metrics:
            raise KeyError(f"Unknown metric '{name}'. Available: {sorted(self._metrics)}")
        return self._metrics[name]

    def get_aggregator(self, name: str) -> Callable[[list[float]], float]:
        if name not in self._aggregators:
            raise KeyError(f"Unknown aggregator '{name}'. Available: {sorted(self._aggregators)}")
        return self._aggregators[name]

    def list_metrics(self) -> list[str]:
        return sorted(self._metrics)

    def load_custom_metrics(self, paths: list[str | Path]) -> list[str]:
        """Load user-written custom metric modules declaring register_metrics(registry)."""
        loaded: list[str] = []
        for p in paths:
            path = Path(p)
            spec = importlib.util.spec_from_file_location(f"custom_metric_{path.stem}", path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load custom metric file: {path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            before = set(self._metrics)
            if hasattr(mod, "register_metrics"):
                mod.register_metrics(self)
            elif hasattr(mod, "METRICS"):
                for m in mod.METRICS:
                    self.register_metric(m)
            loaded.extend(sorted(set(self._metrics) - before))
        return loaded

    def evaluate(self, metric_name: str, record: RunRecord) -> Optional[float]:
        return self.get_metric(metric_name).fn(record)

    def aggregate(self, aggregator_name: str, values: list[float]) -> float:
        clean = [v for v in values if v is not None and math.isfinite(v)]
        if not clean:
            return float("nan")
        return float(self.get_aggregator(aggregator_name)(clean))

    def _register_builtins(self) -> None:
        builtins = [
            MetricSpec("primal_gap_to_reference", "solution_quality", ("LP", "MILP", "QP", "SOCP"), "minimize", "mean", ("objective", "reference_objective"), _primal_gap_to_reference),
            MetricSpec("signed_objective_delta", "solution_quality", ("LP", "MILP", "QP", "SOCP"), "minimize", "mean", ("objective", "reference_objective"), _signed_objective_delta),
            MetricSpec("primal_gap_to_virtual_best", "solution_quality", ("LP", "MILP", "QP", "SOCP"), "minimize", "mean", ("objective", "virtual_best_objective"), _primal_gap_to_virtual_best),
            MetricSpec("objective_error", "solution_quality", ("LP", "MILP", "QP", "SOCP"), "minimize", "max", ("objective_error",), lambda r: r.objective_error),
            MetricSpec("final_optimality_gap", "bound_quality", ("MILP",), "minimize", "mean", ("objective", "dual_bound"), _final_optimality_gap),
            MetricSpec("dual_gap_to_reference", "bound_quality", ("MILP",), "minimize", "mean", ("dual_bound", "reference_objective"), _dual_gap_to_reference),
            MetricSpec("bound_validity", "bound_quality", ("MILP",), "gate", "min", ("dual_bound",), _bound_validity_gate),
            MetricSpec("time_to_first_feasible", "speed_and_anytime", ("MILP",), "minimize", "shifted_geometric_mean", ("time_to_first_feasible",), lambda r: r.time_to_first_feasible),
            MetricSpec("time_to_best", "speed_and_anytime", ("MILP",), "minimize", "shifted_geometric_mean", ("time_to_best",), lambda r: r.time_to_best),
            MetricSpec("primal_integral", "speed_and_anytime", ("MILP",), "minimize", "mean", ("incumbents", "time_limit"), _primal_integral),
            MetricSpec("solve_time", "speed_and_anytime", ("LP", "MILP", "QP", "SOCP"), "minimize", "shifted_geometric_mean", ("solve_time",), lambda r: r.solve_time),
            MetricSpec("instances_solved", "speed_and_anytime", ("LP", "MILP", "QP", "SOCP"), "maximize", "sum", ("status",), lambda r: 1.0 if r.status == "Optimal" else 0.0),
            MetricSpec("feasibility", "feasibility_gates", ("MILP",), "gate", "min", ("max_rows_violation", "max_bounds_violation", "max_integrality_violation"), _feasibility_gate),
            MetricSpec("status_agreement", "robustness", ("LP", "MILP", "QP", "SOCP"), "gate", "min", ("status",), _status_agreement_gate),
            MetricSpec("failure_rate", "robustness", ("LP", "MILP", "QP", "SOCP"), "minimize", "mean", ("status",), _failure_rate),
            MetricSpec("run_to_run_variation", "robustness", ("LP", "MILP", "QP", "SOCP"), "minimize", "std", ("objective",), _primal_gap_to_reference),
        ]
        for spec in builtins:
            self.register_metric(spec)

        self.register_aggregator("mean", lambda xs: float(np.mean(xs)))
        self.register_aggregator("median", lambda xs: float(np.median(xs)))
        self.register_aggregator("max", lambda xs: float(np.max(xs)))
        self.register_aggregator("min", lambda xs: float(np.min(xs)))
        self.register_aggregator("std", lambda xs: float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)
        self.register_aggregator("sum", lambda xs: float(np.sum(xs)))
        self.register_aggregator("count", lambda xs: float(len(xs)))
        self.register_aggregator("shifted_geometric_mean", lambda xs: shifted_geometric_mean(xs, shift=10.0))


def shifted_geometric_mean(values: list[float], shift: float = 10.0) -> float:
    arr = np.asarray([max(v, 0.0) for v in values], dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def paired_bootstrap_ci(
    deltas: list[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and percentile bootstrap confidence interval for paired differences."""
    arr = np.asarray([d for d in deltas if math.isfinite(d)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, lo, hi


def win_tie_loss(
    arm_by_inst: dict[str, float],
    base_by_inst: dict[str, float],
    tol: float = 1e-6,
    direction: str = "minimize",
) -> tuple[int, int, int]:
    """Count paired instance wins, ties, and losses of arm vs base."""
    wins = ties = losses = 0
    for inst in sorted(set(arm_by_inst) & set(base_by_inst)):
        a, b = arm_by_inst[inst], base_by_inst[inst]
        diff = (b - a) if direction == "minimize" else (a - b)
        if diff > tol:
            wins += 1
        elif diff < -tol:
            losses += 1
        else:
            ties += 1
    return wins, ties, losses


def racing_screen_candidates(
    candidate_scores: dict[str, list[float]],
    direction: str = "minimize",
    min_instances: int = 5,
    alpha: float = 0.05,
) -> list[str]:
    """Step 3b racing filter: Friedman test followed by paired Wilcoxon against the best candidate.

    Returns list of candidate names that are statistically significantly worse and can be dropped.
    """
    names = list(candidate_scores.keys())
    if len(names) < 2:
        return []
    n_inst = min(len(v) for v in candidate_scores.values())
    if n_inst < min_instances:
        return []

    aligned = {k: np.asarray(v[:n_inst], dtype=np.float64) for k, v in candidate_scores.items()}
    best_name = (
        min(names, key=lambda k: float(np.mean(aligned[k])))
        if direction == "minimize"
        else max(names, key=lambda k: float(np.mean(aligned[k])))
    )

    # Friedman omnibus check when >= 3 candidates
    if len(names) >= 3:
        # Guard against all-equal rows (zero variance across candidates causes 0/0 in SciPy)
        mat = np.vstack([aligned[k] for k in names])  # shape (k, n_inst)
        if np.all(np.ptp(mat, axis=0) < 1e-12):
            return []
        try:
            _, p_friedman = stats.friedmanchisquare(*[aligned[k] for k in names])
            if math.isnan(p_friedman) or p_friedman >= alpha:
                return []
        except ValueError:
            return []

    dropped: list[str] = []
    best_arr = aligned[best_name]
    for name in names:
        if name == best_name:
            continue
        diff = (aligned[name] - best_arr) if direction == "minimize" else (best_arr - aligned[name])
        if np.all(np.abs(diff) < 1e-12):
            continue
        try:
            _, p_wil = stats.wilcoxon(diff, alternative="greater")
        except ValueError:
            continue
        if not math.isnan(p_wil) and p_wil < alpha:
            dropped.append(name)
    return dropped


def summarize_records_by_instance(
    records: list[RunRecord],
    registry: MetricRegistry,
    metric_name: str,
) -> dict[str, Any]:
    """Compute per-instance means, repeat standard deviations, and overall arm summary."""
    by_inst: dict[str, list[float]] = {}
    by_inst_repeat: dict[tuple[str, int], float] = {}
    sources: dict[str, int] = {}

    for r in records:
        val = registry.evaluate(metric_name, r)
        if val is not None and math.isfinite(val):
            by_inst.setdefault(r.instance, []).append(val)
            by_inst_repeat[(r.instance, r.repeat)] = val
        if r.incumbent_source:
            sources[r.incumbent_source] = sources.get(r.incumbent_source, 0) + 1

    inst_means = {inst: float(np.mean(vals)) for inst, vals in sorted(by_inst.items())}
    inst_stds = {
        inst: (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        for inst, vals in sorted(by_inst.items())
    }
    mean_vals = list(inst_means.values())
    return {
        "n_instances": len(inst_means),
        "n_runs": len(records),
        "inst_means": inst_means,
        "inst_stds": inst_stds,
        "by_inst_repeat": by_inst_repeat,
        "mean": float(np.mean(mean_vals)) if mean_vals else float("nan"),
        "median": float(np.median(mean_vals)) if mean_vals else float("nan"),
        "max": float(np.max(mean_vals)) if mean_vals else float("nan"),
        "mean_repeat_std": float(np.mean(list(inst_stds.values()))) if inst_stds else 0.0,
        "max_repeat_std": float(np.max(list(inst_stds.values()))) if inst_stds else 0.0,
        "incumbent_sources": sources,
    }
