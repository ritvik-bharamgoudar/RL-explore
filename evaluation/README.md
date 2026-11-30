# Evaluation

This folder holds the baselines, the shared rollout runner, the held-out test scenarios,
the metrics, and the figures and tables for the report. The RL policies (the PPO
checkpoints in `models/selected/`) and the two classical baselines run through the same
loop, on the same environment and the same maps. The only thing that differs is how the
robot chooses the next frontier.

| File           | Contents                                                                                       |
|----------------|------------------------------------------------------------------------------------------------|
| `baselines.py` | `ClosestFrontierBaseline`, `GainDistanceBaseline`                                              |
| `rollout.py`   | `make_env()` (built as in training), `load_rl_policy()`, `rollout()` for one episode           |
| `scenarios.py` | The 180 held-out test scenarios: map size × layout × map seed                                  |
| `metrics.py`   | Distance to 95% coverage, success within the budget, coverage AUC, revisit/redundancy          |
| `evaluate.py`  | Runs every policy on every scenario and writes `episodes.csv` and `records.csv`                |
| `summary.py`   | Per-condition summaries with variability estimates, failure reasons and failure cases          |
| `plots.py`     | Figures                                                                                        |
| `report.py`    | All tables, figures and `report.md`, rebuilt from the CSVs                                     |
| `paper.py`     | LaTeX tables, print-sized figures and number macros for `report/RL_explore_report.tex`         |

## Commands

```bash
# Full evaluation: 17 policies x 180 scenarios on 2 cores (several hours).
# Re-running the same command resumes an interrupted run.
uv run python -m evaluation.evaluate --out results/test --workers 2

# Tables, figures and report.md, rebuilt from results/test/*.csv only
uv run python -m evaluation.report results/test

# LaTeX tables, figures and numbers for the written report (report/)
uv run python -m evaluation.paper results/test report
```

`evaluate` has a few options:

- `--budget-per-cell` sets the distance budget. The default is 0.3.
- `--seeds-per-condition` sets how many map seeds each condition gets. The default is 20.
- `--methods closest area` runs only the named methods.

Each run writes `run_config.json` (git commit, arguments, policies) and `scenarios.csv`
(the exact maps used) next to the results.

## Definitions (cite these in the report)

**Coverage denominator.** Coverage is the number of known-free cells divided by the number
of free cells in the ground-truth map. This is `info["coverage"]` from `IndoorEnv`. The
task asks for coverage of the free space the robot can reach. On every test map, every free
cell is 4-connected to the start cell. 4-connected is exactly what the shared A* can
traverse, since it doesn't cut corners. So the denominator is the number of reachable free
cells. `metrics.all_free_reachable(grid, start)` checks this for any map.

**AUC distance horizon.** The coverage-distance AUC is the area under the coverage curve
from 0 to **the distance budget of the condition**, divided by that budget, so it lies
between 0 and 1. The distance budget is **0.3 × map rows × map cols** cells:

| Map size | Budget = AUC horizon |
|----------|----------------------|
| 100×100  | 3,000 cells          |
| 150×150  | 6,750 cells          |
| 200×200  | 12,000 cells         |

The budget grows with area because the distance needed to explore a map grows with its
area. On 100×100 maps, the baselines need about 1,400–1,750 cells to reach 95% coverage
and the selected PPO policies about 5,600–9,200.

**Other definitions:**

- **Coverage curve.** One point per decision (cumulative distance, coverage), plus the
  start. Between points, coverage is a step function. Coverage gained along an A* path is
  counted when that decision ends. This is slightly pessimistic, but it's the same for
  every method. After an episode ends, its final coverage is held until the horizon.
- **Distance to 95% coverage.** The cumulative distance at the first decision with
  coverage of at least 95%. Episodes run to the end rather than stopping at the budget, so
  this is known even when it's over budget. It's averaged over the episodes that reached
  95%.
- **Success.** Reaching 95% coverage within the distance budget.
- **Redundancy.** The distance traveled through cells the robot had already visited,
  divided by the total distance traveled.
- **Distances.** Counted in cells: 1 per straight step and √2 per diagonal step.
- **Variability.**
  - Maps are the unit of repetition, with 20 map seeds per condition.
  - For each RL reward, results are first averaged over its 5 training seeds on each map.
  - The mean and the 95% confidence interval (t-distribution) are taken over maps.
  - The between-seed std is the spread across training seeds.
  - Success rates use 95% Wilson intervals.
- **Held-out conditions.**
  - Training used 100×100 "mixed" maps. The test set adds 150×150 and 200×200 maps and
    the "doors" and "corridors" layouts.
  - Test seeds start at 1,000,000. They never overlap with the training seeds (42, 123,
    456, 789, 2026) or the checkpoint-selection seeds (10,000–10,019).
