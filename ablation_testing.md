# Ablation testing toolkit for mathematical optimization solvers

A step-by-step workflow for ablating solver changes on LP, MILP, QP and SOCP
problems. The goal is to find out which parts of a change actually improve
results, whether the change causes regressions on other problem sets, and
whether it is overfitted to the data it was tuned on.

The toolkit is solver-agnostic; examples in this document use cuOpt.

## Workflow steps

| Step | Name | Status |
|---|---|---|
| 1 | Intake and decomposition into components | Defined |
| 2 | Choose the ablation metrics | Defined |
| 3 | Ablation runs | Defined |
| 4 | Regression runs | Defined |
| 5 | Classify each win | Defined |
| … | _Intermediate steps to be defined_ | — |
| Final | Assign each component to a cuOpt code owner for review | Defined |

Steps are added to this table as they are agreed on. The final step stays last
as new steps are inserted.

---

## Inputs

The user provides one input directory with five subdirectories:

```
ablation-input/
├── code/
│   ├── patch.diff
│   ├── base_commit.txt
│   ├── solver_config.yaml
│   └── change_history.md
├── results/
│   ├── results.json
│   ├── claims.yaml
│   └── run_environment.yaml
├── instances/
│   ├── instance_links.yaml
│   └── instance_details.md
├── ablation_config/
│   ├── ablation_config.yaml
│   └── ablation_instances.yaml
└── regression_config/
    ├── regression_config.yaml
    └── regression_instances.yaml
```

### `code/`: the change being ablated

| File | Need | Contents |
|---|---|---|
| `patch.diff` | Required | The change as a diff against the base commit |
| `base_commit.txt` | Required | The upstream commit the patch applies to, and the repository URL |
| `solver_config.yaml` | Required | Solver settings the claimed results were run with |
| `change_history.md` | Recommended | The sequence of changes that produced the patch, with the agent's rationale for each |

```yaml
# solver_config.yaml
solver: cuopt
settings:
  <setting_name>: <value>
  # ...one entry per setting the change relies on
```

### `results/`: claimed results and how they were produced

| File | Need | Contents |
|---|---|---|
| `results.json` | Required | One record per run: configuration, instance, repeat, status, objective, times, and a path to its incumbent log if any |
| `claims.yaml` | Required | The claimed scope and each claim as a checkable statement |
| `run_environment.yaml` | Required | Hardware, drivers, software versions, threads and time limit the results were produced with |

```yaml
# claims.yaml
scope: "<problem family the claims apply to>"
claims:
  - id: C1
    statement: "<checkable statement, e.g. mean primal gap to a reference solver at a time limit>"
    evidence: results.json
```

```yaml
# run_environment.yaml
gpu: <model>
gpu_driver: <version>
cuda: <version>
cpu_threads: <n>
os: <name and version>
time_limit_seconds: <n>
repeats: <n>
build: "<container image digest or build recipe>"
```

### `instances/`: the problem instances

| File | Need | Contents |
|---|---|---|
| `instance_links.yaml` | Required | Download link and checksum for each instance |
| `instance_details.md` | Recommended | Anything else about the instances: family, problem type, sizes, which were used for tuning, how they were generated, known quirks |

```yaml
# instance_links.yaml
instances:
  - name: <instance name>
    url: <download link>
    sha256: <checksum>
    format: mps
  # ...one entry per instance
```

### `ablation_config/`: what the ablation optimizes for

| File | Need | Contents |
|---|---|---|
| `ablation_config.yaml` | Required | Goal, metrics and their goals, time limit, repeats, noise threshold and compute budget |
| `ablation_instances.yaml` | Required | Which instances the ablation runs, grouped by role. Names refer to entries in `instances/instance_links.yaml`. |

```yaml
# ablation_config.yaml
goal: upstream                 # upstream | customer | both
primary_metric:
  name: primal_gap_to_virtual_best
  aggregator: mean
  direction: minimize
secondary_metrics:
  - primal_integral
  - time_to_target_gap
  - failure_rate
  - run_to_run_variation
custom_metrics: []             # paths to user-written metric files
time_limit_seconds: 600
repeats: 5
noise_threshold: auto          # measured with an A/A test
compute_budget_gpu_hours: 200
classification:                # Step 5 thresholds
  min_generalization_ratio: 0.7
  min_gain_retained_perturbed: 0.7
  fragile_if_gain_drop_over: 0.5
  extra_conditions:            # for the fragility check
    time_limit_seconds: 120
    cpu_threads: 8
```

```yaml
# ablation_instances.yaml
dev:                           # instances the change was tuned on
  - <instance name>
held_out:                      # same family, not used for tuning
  - <instance name>
locked_test: []                # same family, never seen during tuning; run once at the end
```

### `regression_config/`: what must not get worse

| File | Need | Contents |
|---|---|---|
| `regression_config.yaml` | Recommended | Regression goals (tolerances and gates), metrics, time limit and repeats |
| `regression_instances.yaml` | Recommended | Which instance sets the regression runs, with download links and checksums. These are usually different problem families from the ones in `instances/`. |

```yaml
# regression_config.yaml
compare_against: base_commit
metrics:
  - primal_gap_to_virtual_best
  - solve_time
  - failure_rate
goals:
  max_loss_per_instance_class: 0.02   # no class worse than 2%
  max_failure_rate_increase: 0.0
  gates: [feasibility, status_agreement]
time_limit_seconds: 300
repeats: 3
```

```yaml
# regression_instances.yaml
instance_sets:
  - name: miplib2017_benchmark
    problem_type: MILP
    instances:
      - name: <instance name>
        url: <download link>
        sha256: <checksum>
      # ...one entry per instance
  - name: lp_regression
    problem_type: LP
    instances:
      - name: <instance name>
        url: <download link>
        sha256: <checksum>
```

### Minimum needed to start

- `code/patch.diff`, `code/base_commit.txt`, `code/solver_config.yaml`
- `results/results.json`, `results/claims.yaml`, `results/run_environment.yaml`
- `instances/instance_links.yaml`
- `ablation_config/ablation_config.yaml`, `ablation_config/ablation_instances.yaml`

---

## Step 1: Intake and decomposition into components

The first thing to do with a large AI-generated change is not to run
benchmarks. It is to freeze exactly what was delivered and break it into
pieces that can be switched on and off independently. Every later step
measures these pieces, so mistakes here propagate through the whole
ablation.

### 1a. Freeze and verify the delivery

- Check that the input directory (see Inputs) has every required file.
- Apply the patch to the base commit, build it, and run smoke tests.

### 1b. Decompose using the change history, agent notes and component map

The goal is a toggle build that is both **decomposed** (every component can be
switched on and off on its own) and **exhaustive** (every changed line sits
behind exactly one toggle).

#### The three sources

| Source | Where it lives | What it contributes |
|---|---|---|
| Change history | `code/change_history.md` (per delivery) | Component boundaries. Each accepted step usually introduces or tunes one thing. Replaying the history shows which step produced each changed line. |
| Agent notes | `code/change_history.md`, plus code comments | The reason for each change. This gives each component its claimed mechanism and links later tuning steps to the component they tune. |
| cuOpt component map | `toolkit/reference/cuopt_component_map.yaml` (kept with the toolkit, reused across deliveries) | Which part of cuOpt each changed line belongs to, by path and function. It also says how to recognize defaults and logging, and who owns each area for the final review step. |

Example component map describes cuOpt itself:

```yaml
# toolkit/reference/cuopt_component_map.yaml
solver: cuopt
areas:
  - id: root_heuristics
    paths: [cpp/src/mip_heuristics/root_heuristics.hpp]
    functions:
      - branch_and_bound_t::launch_root_heuristics
      - branch_and_bound_t::mutation
      - branch_and_bound_t::recursive_submip
      - branch_and_bound_t::solve_submip
    owner: <reviewer>
  - id: cut_loop
    functions: [branch_and_bound_t::solve]     # root cut loop
  - id: cuts
    paths: [cpp/src/cuts/]
  - id: presolve
    paths: [cpp/src/presolve/]
  - id: pdlp
    paths: [cpp/src/pdlp/]
  - id: defaults
    kind: defaults                             # changes here are always "default change"
    paths:
      - cpp/src/math_optimization/solver_settings.cu
      - cpp/src/mip_heuristics/mip_constants.hpp
      - cpp/include/cuopt/mathematical_optimization/
logging_patterns:                              # lines matching these are "no effect"
  - "settings.log.printf"
  - "settings.log.debug"
  - "CUOPT_LOG_"
```

#### How the sources combine

1. **Split** `patch.diff` into blocks of changed lines; each setting in
   `solver_config.yaml` is also a block.
2. **Tag** each block with its cuOpt area from the component map.
3. **Trace** which history step created or modified each block.
4. **Group** blocks into components: one step with one rationale is one
   component, and later steps that tune it merge into it.
5. **Classify** each component (no effect, plumbing, default change, speedup,
   fix, algorithmic) and record its dependencies on other components and
   settings.
6. **Review:** a person confirms the grouping.

Without a change history, steps 3 and 4 rely on code comments and the
component map alone.

#### The toggle build

The toggle build is a branch on the base commit that contains both the old and
the new behavior for every component, selected at runtime:

- New code is wrapped: `if (ABL_ON(NEW_HEURISTIC)) { ...new code... }`
- Changed values pick between old and new: `ABL_ON(SOME_DEFAULT) ? new_value : old_value`
- Removed code is kept for the off case: `if (!ABL_ON(REMOVED_STEP)) { ...old code... }`
- Settings components need no code. Turning one off removes that setting from
  the run.
- Toggles are read once at startup from environment variables and default to on.

#### Checking exhaustiveness

1. **Coverage:** every changed line in `patch.diff` maps to exactly one
   component.
2. **Behavior check:** in deterministic mode on small instances, all toggles off
   produces the same output as the base build, and all on produces the same
   output as the patched build.

#### Outputs

- `ablation/<variant>` branch: the toggle build
- `coverage_report.md`: line coverage and the behavior check
- `component_manifest.yaml`: one entry per component, used by every later
  step:

```yaml
- id: new_heuristic
  group: root_heuristics
  layer: native            # native | config
  area: root_heuristics    # from the cuOpt component map
  type: algorithmic        # no_effect | plumbing | default_change | speedup | fix | algorithmic
  mechanism: "<what the component does, in one sentence>"
  sources:
    history_steps: []      # change-history steps that created or tuned it
    rationale: "From agent notes or code comments"
  files:
    - <changed file>
  lines_added: <n>
  depends_on: []           # other components or settings it needs
  toggle: CUOPT_ABL_NEW_HEURISTIC
  owner: null              # filled in by the final step
```

---

## Step 2: Choose the ablation metrics

The user picks which metrics the ablation optimizes for and reports on. They
can either select from a catalog of predefined metrics or write their own.
Metrics are defined in the toolkit. The ones to run are selected by name in
`ablation_config/ablation_config.yaml` and
`regression_config/regression_config.yaml`.

### Design

- **Metrics are modular functions.** Each metric takes the result of one run
  (one configuration, one instance, one repeat) and returns a single number.
- **Aggregators are separate.** An aggregator combines a metric's values across
  repeats and instances into one score per configuration. Any metric can be
  paired with any compatible aggregator.
- **Custom metrics use the same interface** as built-in ones, so the rest of the
  pipeline treats them identically.
- **Each metric declares:** a name, the problem types it applies to, whether
  lower or higher is better, the run data it needs, and a default aggregator.
- **Gates are pass/fail metrics.** A run that fails a gate (for example, an
  infeasible solution) is flagged as a failure regardless of its other metrics.

The exact per-run input record that metrics receive is still to be defined. It
is the natural next step, since built-in and custom metrics both depend on it.

### Metric catalog

| Category | Metrics | Applies to |
|---|---|---|
| Solution quality | Primal gap to reference, signed objective delta, gap to virtual best, primal gap at checkpoints, objective error | All |
| Bound quality | Final optimality gap, dual gap to reference, root gap closed, bound validity (gate) | MILP |
| Speed and anytime | Time to first feasible, time to target gap, time to best, primal integral, primal-dual integral, solve time, PAR-k, instances solved | All (anytime metrics: MILP) |
| Continuous accuracy | Primal residual, dual residual, duality gap, KKT error, complementarity, cone violation (SOCP) | LP, QP, SOCP |
| Feasibility gates | Max row, bound and integrality violation | MILP |
| Robustness | Failure rate, status agreement (gate), run-to-run variation, worst-case gap, win/tie/loss | All |
| Work and resources (diagnostic) | Iterations, branch-and-bound nodes, cuts, heuristic successes, presolve reductions, phase times, peak memory, CPU time | All |
| Ablation meta-metrics | Component contribution, signal-to-noise ratio, contribution per 100 lines, generalization ratio | All |

Lower is better for all metrics except root gap closed, instances solved and
wins. Gates are pass/fail.

### Aggregators

Mean for gaps, median across repeats, shifted geometric mean for times and node
counts, counts for solved, failed and wins, performance profiles for visual
comparison, and bootstrap confidence intervals for uncertainty.

---

## Step 3: Ablation runs

Rank every component by how much it contributes. Step 3 does not remove
anything; keep or drop decisions belong to the code owners in the final step.

Every configuration is a set of toggle environment variables on the Step 1
toggle build, so nothing is rebuilt. Runs use the instances in
`ablation_instances.yaml` and the metrics chosen in Step 2.

All comparisons are paired by instance and seed and come with a confidence
interval. Groups and components are ranked with the ablation path of
[Fawcett and Hoos (2016)](https://link.springer.com/article/10.1007/s10732-014-9275-9),
applied to code toggles instead of parameters.

### 3a. Measure the noise floor and the total gain

- **Noise floor:** run all-off twice (an A/A test). Differences smaller than
  this are reported as indistinguishable from zero.
- **Total gain:** all-off minus all-on. Steps 3b and 3c divide this among the
  groups and components.

### 3b. Rank the groups: ablation path

1. Start with all toggles off.
2. Try turning on each remaining group, one at a time (the manifest's `group`
   field). A group can only be turned on once its `depends_on` entries are on.
3. Keep the group that improves the primary metric most. Its gain at this
   point is its **contribution**.
4. Repeat until all groups are on. The order is the group ranking.

**Racing:** within each round, run the candidates instance by instance. After
a minimum number of instances (e.g. 5), drop the candidates that are
significantly worse than the best (Friedman test, then a paired Wilcoxon test
against the best).

### 3c. Rank the components inside the top groups: leave one out

A full path over all components costs n(n+1)/2 configurations (378 for 27
components), so components are ranked more cheaply:

1. Start with all toggles on.
2. Turn off one component at a time, starting with the highest-ranked group.
   Its **contribution** is how much the primary metric worsens.
3. Also test pairs that only work together, from `depends_on` and known
   interactions (e.g. a heuristic that only runs when a setting enables it).

If the compute budget runs out, components in the remaining groups are ranked
by their group's contribution and marked as not individually measured.

### 3d. Build the overall ranking

Combine the results into one ranked list of components. For each component,
report:

| Field | Meaning |
|---|---|
| Rank | Position by contribution |
| Contribution and confidence interval | Its measured effect on the primary metric |
| Signal-to-noise ratio | Contribution divided by the noise floor |
| Contribution per 100 lines | Effect relative to code size |
| Sign | Helps, indistinguishable from zero, or hurts |
| Measured individually | Yes, or only through its group |

Also report the **cumulative curve**: how much of the total gain (all-on versus
all-off) the top 1, 2, 3, … components recover together, confirmed with a run
of the top components only. This shows how concentrated the gain is, for
example "the top 4 components recover 95% of it".

### Outputs

- The ranked list, with each component's fields written into its manifest
  entry
- The cumulative curve
- The configurations run and their raw results

---

## Step 4: Regression runs

Check whether components hurt results outside the target instances, using
`regression_config/`. Like Step 3, this step reports; it does not remove
anything.

### 4a. Check the whole patch

Run all-off against all-on on every set in `regression_instances.yaml`, with
the metrics, time limit and repeats from `regression_config.yaml`. Compare each
instance set (and class, if labeled) against the regression goals: allowed
loss, failure rate, and gates such as feasibility, status agreement and bound
validity. If nothing regresses, Step 4 ends here.

### 4b. Run under two settings modes

- **Claimed settings:** with `solver_config.yaml`, as the results were produced.
- **Default settings:** without it, as most users run the solver. This is the
  only way to measure default changes that the claimed settings override.

### 4c. Attribute regressions to components

Where all-on regresses, find the cause with the Step 3 method: an ablation
path over groups, then leave one out inside the responsible groups. Only
regressing instance sets are rerun.

### Outputs

- Pass/fail per instance set and class against the regression goals
- A regression contribution per component, written into its manifest entry
  next to its Step 3 contribution

---

## Step 5: Classify each win

Turn the measurements into a label per component that tells the code owner
what kind of win it is.

**Which components:** those whose Step 3 contribution is positive beyond the
noise floor and that cause no regression in Step 4.

### Checks

- **Generalization ratio:** held-out contribution divided by dev contribution.
- **Perturbed copies:** share of the gain kept on shuffled, rescaled or fresh instances.
- **Constant sensitivity:** gain lost with each tuned constant at half or double its value.
- **Other conditions:** gain kept at a second time limit and thread count.

### Classes

| Class | Rule | What it suggests to the owner |
|---|---|---|
| General win | Positive contribution on regression sets as well as the target | Candidate to enable by default |
| Structure-specific win | Gain on the target family only, and it survives held-out and perturbed instances | Keep, enabled when the structure is detected or behind a setting |
| Instance-specific win | Gain shrinks on held-out or perturbed instances below the thresholds | Rework or remove |
| Unclear | Too little evidence: few held-out instances, measured only through its group, or wide confidence intervals | Gather more data before deciding |

**Fragile flag:** added to any class when a constant at half or double its value
loses more than the threshold share of the gain, or the gain collapses under
the other time limit or thread count. It suggests making the constant adaptive,
exposing it as a setting, or testing more conditions before making it a
default.

Thresholds are set in the `classification` block of `ablation_config.yaml`.

### Outputs

Per component, written into its manifest entry: class, fragile flag with the
reason, and the evidence (generalization ratio, gain retained under
perturbation, constant sensitivity, where it runs).

---

## Final step: Assign each component to a cuOpt code owner for review

The ablation produces evidence and a recommendation for each component. It
does not decide what merges. Each component, with its rank and measured
contribution, goes to the person who owns that area of cuOpt.

### Finding the owner

cuOpt's [CODEOWNERS](https://github.com/NVIDIA/cuopt/blob/main/.github/CODEOWNERS)
maps paths to teams, but coarsely:

| Path | Team |
|---|---|
| `cpp/`, `benchmarks/` | `@nvidia/cuopt-solver-codeowners` |
| `python/`, `docs/`, `notebooks/` | `@nvidia/cuopt-infra-codeowners` |
| `**/CMakeLists.txt`, `**/cmake/` | `@nvidia/cuopt-infra-codeowners`, `@nvidia/cuopt-ci-codeowners` |
| Everything else | `@nvidia/cuopt-infra-codeowners` |

Every native change in a solver patch lands on the same solver team. To find
the right individual reviewer within it, use the history of the files each
component touches:

```bash
git log --since=1.year --format='%an' -- cpp/src/cuts/ | sort | uniq -c | sort -rn
```

Then record a mapping from solver area to individual owner, and keep it with
the toolkit so it is reused across ablations. Areas to cover include:

- branch and bound
- root heuristics and sub-MIPs
- cuts
- presolve (Papilo, clique table)
- PDLP
- MIP heuristics
- solver settings and defaults

A component spanning several areas gets one primary owner (the area holding
most of its logic) plus the other areas' owners as reviewers.

### What the owner receives

One review package per component:

- The manifest entry: mechanism, files, lines, dependencies, toggle.
- The isolated diff for the component, applied on the base commit.
- Ablation results: contribution on the chosen metrics, with confidence
  intervals and signal-to-noise ratio.
- Regression and robustness results on the problem sets outside the tuning data.
- Overfitting signals: generalization ratio, sensitivity to its constants.
- A recommendation (keep, keep behind a setting, or drop) with the reason.
- Known risks, for example a change to defaults that affects every user.

### What the owner decides

| Decision | Next action |
|---|---|
| Accept | Becomes its own upstream PR, with tests |
| Accept with changes | Owner's requested changes, then re-measure that component |
| Keep behind a setting, off by default | Upstream as opt-in |
| Reject | Dropped from the patch; reason recorded in the manifest |

The decision and reviewer are recorded in the component's `owner` and a
`review` field in the manifest, so the manifest ends up as a complete record of
what was delivered, what was measured, and what was accepted.
