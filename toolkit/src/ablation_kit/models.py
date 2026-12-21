"""Core data models for the ablation testing toolkit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional


@dataclass
class ChangedLine:
    """One added or removed line in a unified diff."""

    file_path: str
    hunk_index: int
    patch_line: int
    kind: str  # '+' or '-'
    old_line: Optional[int]
    new_line: Optional[int]
    function_context: str
    content: str

    @property
    def uid(self) -> str:
        return f"{self.file_path}:L{self.patch_line}:{self.kind}"


@dataclass
class DiffHunk:
    """A parsed unified diff hunk."""

    file_path: str
    hunk_index: int
    patch_start_line: int
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    function_context: str
    raw_lines: list[str]
    changed_lines: list[ChangedLine] = field(default_factory=list)

    @property
    def lines_added(self) -> int:
        return sum(1 for c in self.changed_lines if c.kind == "+")

    @property
    def lines_removed(self) -> int:
        return sum(1 for c in self.changed_lines if c.kind == "-")


@dataclass
class Component:
    """One atomic component in component_manifest.yaml."""

    id: str
    block_number: Optional[int]
    title: str
    group: str
    layer: str  # native | config | reformulation
    area: str
    type: str  # no_effect | plumbing | default_change | speedup | fix | algorithmic
    mechanism: str
    files: list[str]
    lines_added: int
    lines_removed: int
    toggle: str
    scope: str = "default"
    impact_run: str = "unknown"
    impact_default: str = "unknown"
    risk: str = "medium"
    depends_on: list[str] = field(default_factory=list)
    sources: dict[str, Any] = field(default_factory=dict)
    # Triage fields (inspired by manual triage steps 1-4)
    upstream_status: str = "not_in_upstream"  # already_upstream | not_in_upstream | unknown
    triage_status: str = "include"  # include | already_upstream | filter_logging | filter_default_change | filter_rejected | defer
    triage_notes: str = ""
    variants: list[dict[str, str]] = field(default_factory=list)  # e.g., replace vs add
    tuned_constants: list[dict[str, Any]] = field(default_factory=list)
    # Line-level mapping for 100% coverage verification
    line_uids: list[str] = field(default_factory=list)
    # Step 3 results
    ablation: Optional[dict[str, Any]] = None
    # Step 4 results
    regression: Optional[dict[str, Any]] = None
    # Step 5 results
    classification: Optional[dict[str, Any]] = None
    # Final step review fields
    owner: Optional[str] = None
    reviewers: list[str] = field(default_factory=list)
    review: Optional[dict[str, Any]] = None

    def to_manifest_dict(self, include_line_uids: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_line_uids:
            d.pop("line_uids", None)
        return d


@dataclass
class RunRecord:
    """Standardized per-run input record consumed by Step 2 metrics."""

    arm: str
    instance: str
    repeat: int
    problem_type: str = "MILP"  # LP | MILP | QP | SOCP
    instance_split: str = "dev"  # dev | held_out | locked_test | regression
    instance_class: str = "default"
    settings_mode: str = "claimed"  # claimed | default
    status: str = "FeasibleFound"
    sense: str = "minimize"
    objective: Optional[float] = None
    dual_bound: Optional[float] = None
    reference_objective: Optional[float] = None
    virtual_best_objective: Optional[float] = None
    solve_time: Optional[float] = None
    total_time: Optional[float] = None
    time_limit: float = 300.0
    time_to_first_feasible: Optional[float] = None
    time_to_best: Optional[float] = None
    max_rows_violation: float = 0.0
    max_bounds_violation: float = 0.0
    max_integrality_violation: float = 0.0
    objective_error: float = 0.0
    incumbents: list[tuple[float, float, float]] = field(default_factory=list)  # (time, obj, bound)
    incumbent_source: Optional[str] = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
