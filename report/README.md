# Report

`RL_explore_report.tex` holds only the evaluation part of the team report: the title, the
**Experimental Setup** and **Results and Discussion** sections, and the references. Compile it
with `tectonic RL_explore_report.tex`, or upload this folder to Overleaf.

| Path                              | Contents                                                          |
|-----------------------------------|-------------------------------------------------------------------|
| `RL_explore_report.tex`           | The report                                                        |
| `references.bib`                  | The team's references (the baseline papers are cited from here) |
| `references_eval.bib`             | References cited only in the new sections (PPO, masking, SB3, reward shaping) |
| `tables/results_by_size.tex`      | Table I: every metric per method and map size                     |
| `tables/seed_variability.tex`     | Table II: spread of the AUC across RL training seeds               |
| `tables/numbers.tex`              | `\res{method}{size}{metric}` (all three arguments are required) macros for the numbers quoted in the text, and `\evalstatus` |
| `figures/eval_coverage_curves.pdf`| Coverage vs distance, mixed layout, all map sizes                 |
| `figures/eval_generalization.pdf` | Coverage AUC vs map size, per layout                              |
| `figures/eval_trajectories.pdf`   | Frontiers chosen by closest frontier and RL: area on one map      |

## Updating the results

Every table, figure and number in the new sections is generated from the evaluation run:

```bash
uv run python -m evaluation.paper results/test report
```

While the run is still going, only the finished conditions are used, and `\evalstatus` prints
a red note in the PDF that names the missing ones. Once every condition is done the note is
empty. The qualitative sentences (layout ranking, where failures happen) are not generated:
re-check them if the evaluation is ever re-run with different settings.

In the text, `\res{ad}{200}{auc}` is the AUC of RL: area − distance on 200×200 maps.

- Method keys: `cf` (closest frontier), `gd` (gain vs distance), `area`, `ad` (area − distance), `pot` (potential).
- Metric keys: `auc`, `auclow`, `auchigh`, `succ`, `dnf` (distance to 95%), `red` (redundancy), `seedstd`.
- Two keys compare against gain vs distance: `dnfratio` (distance to 95% as a multiple of it) and `aucgap` (AUC shortfall in %).
- An undefined key prints a bold **??**.
