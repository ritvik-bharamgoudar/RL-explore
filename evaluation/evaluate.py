"""Run every policy on every held-out scenario (repeated map seeds) and collect metrics.

    from evaluation.evaluate import all_policies, area_scaled_budget, evaluate
    from evaluation.scenarios import make_test_scenarios

    episodes = evaluate(all_policies(), make_test_scenarios(), area_scaled_budget(0.3),
                        workers=8, out_dir="results/test")

Every (policy, scenario) pair is one episode, run with rollout.rollout(), so baselines and
RL policies use exactly the same environment and maps. Episodes run to the end (they are not
cut at the budget), so distance_to_95 is known even when it exceeds the budget.

Outputs in out_dir (if given):
    episodes.csv  one row per episode with all metrics       (summary.py reads this)
    records.csv   one row per decision of every episode       (raw data; metrics can be
                                                                recomputed from it)
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from .baselines import ClosestFrontierBaseline, GainDistanceBaseline
from .metrics import COVERAGE_THRESHOLD, episode_metrics
from .rollout import load_rl_policy, rollout
from .scenarios import Scenario

BASELINES = {
    "closest": ClosestFrontierBaseline,
    "gain_distance": GainDistanceBaseline,
}
MODELS_DIR = Path("models/selected")
_MODEL_NAME = re.compile(r"^(?P<reward>.+)_seed(?P<seed>\d+)\.zip$")  # e.g. area_distance_seed42.zip


@dataclass(frozen=True)
class PolicySpec:
    """What to run, in a form that can be sent to worker processes.

    method:      "closest", "gain_distance", or the reward name of an RL model ("area", ...)
    train_seed:  RL training seed; None for baselines
    model_path:  RL checkpoint; None for baselines
    """

    method: str
    train_seed: int | None = None
    model_path: str | None = None

    def load(self):
        if self.model_path is not None:
            return load_rl_policy(self.model_path)
        return BASELINES[self.method]()


def baseline_policies() -> list[PolicySpec]:
    return [PolicySpec(name) for name in BASELINES]


def rl_policies(models_dir: str | Path = MODELS_DIR) -> list[PolicySpec]:
    """One PolicySpec per checkpoint named <reward>_seed<train_seed>.zip in models_dir."""
    specs = []
    for path in sorted(Path(models_dir).glob("*.zip")):
        match = _MODEL_NAME.match(path.name)
        if match:
            specs.append(PolicySpec(match["reward"], int(match["seed"]), str(path)))
    if not specs:
        raise FileNotFoundError(f"no <reward>_seed<n>.zip checkpoints in {models_dir}")
    return specs


def all_policies(models_dir: str | Path = MODELS_DIR) -> list[PolicySpec]:
    return baseline_policies() + rl_policies(models_dir)


def area_scaled_budget(per_cell: float) -> Callable[[Scenario], float]:
    """Distance budget proportional to map area: per_cell * rows * cols.

    Exploration distance grows with the area to explore, so one fixed number cannot be a
    fair budget for 100x100 and 200x200 maps at the same time.
    """
    return lambda scenario: per_cell * scenario.map_size[0] * scenario.map_size[1]


def evaluate(
    policies: list[PolicySpec],
    scenarios: list[Scenario],
    distance_budget: float | Callable[[Scenario], float],
    *,
    threshold: float = COVERAGE_THRESHOLD,
    workers: int = 1,
    out_dir: str | Path | None = None,
    progress: bool = True,
) -> pd.DataFrame:
    """Run every policy on every scenario; return one row of metrics per episode.

    Args:
        policies: from baseline_policies(), rl_policies() or all_policies().
        scenarios: e.g. scenarios.make_test_scenarios().
        distance_budget: a number, or a function of the scenario (see area_scaled_budget).
        threshold: coverage that counts as explored.
        workers: number of processes. Episodes are independent, so results do not depend on it.
        out_dir: if given, each finished episode is appended to episodes.csv and records.csv
            there straight away. Running again with the same out_dir skips episodes that are
            already in episodes.csv, so an interrupted run can be resumed.
    """
    budget = distance_budget if callable(distance_budget) else (lambda _s, b=float(distance_budget): b)
    # Scenario-major order: every policy runs on a map before the next map starts, so a
    # partial run still compares all policies on the same maps.
    tasks = [(spec, scenario, float(budget(scenario)), threshold) for scenario in scenarios for spec in policies]

    out = Path(out_dir) if out_dir is not None else None
    done = _load_done(out) if out is not None else set()
    tasks = [t for t in tasks if _key(t[0].method, t[0].train_seed, t[1].seed) not in done]
    if progress and done:
        print(f"resuming: {len(done)} episodes already in {out / 'episodes.csv'}, {len(tasks)} to run", flush=True)

    rows = []
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) if workers > 1 else None
    results = pool.map(_run_task, tasks, chunksize=1) if pool is not None else map(_run_task, tasks)
    try:
        for i, (task, (row, records)) in enumerate(zip(tasks, results), 1):
            rows.append(row)
            if out is not None:
                _append_csv(out / "records.csv", records)  # records first: episodes.csv marks "done"
                _append_csv(out / "episodes.csv", [row])
            _report(progress, i, len(tasks), task)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    if out is not None:
        return pd.read_csv(out / "episodes.csv")
    return pd.DataFrame(rows)


def _key(method, train_seed, seed) -> tuple:
    return (str(method), -1 if train_seed is None or pd.isna(train_seed) else int(train_seed), int(seed))


def _load_done(out: Path) -> set:
    """Episodes already finished in out/episodes.csv. Drops records of unfinished episodes."""
    episodes_path, records_path = out / "episodes.csv", out / "records.csv"
    if not episodes_path.exists():
        records_path.unlink(missing_ok=True)
        return set()
    episodes = pd.read_csv(episodes_path)
    done = {_key(m, t, s) for m, t, s in zip(episodes["method"], episodes["train_seed"], episodes["seed"])}
    if records_path.exists():  # an episode may have been cut off between its two writes
        records = pd.read_csv(records_path)
        keep = [_key(m, t, s) in done for m, t, s in zip(records["method"], records["train_seed"], records["seed"])]
        records[keep].to_csv(records_path, index=False)
    return done


def _append_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


# --------------------------------------------------------------------------- workers

_POLICY_CACHE: dict[PolicySpec, object] = {}
_ENV_CACHE: dict[tuple, object] = {}


def _init_worker():
    try:  # one torch thread per process, so parallel workers do not compete for cores
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _run_task(task):
    spec, scenario, budget, threshold = task
    if spec not in _POLICY_CACHE:
        _POLICY_CACHE[spec] = spec.load()
    if scenario.map_size not in _ENV_CACHE:
        _ENV_CACHE[scenario.map_size] = scenario.make_env()
    env = _ENV_CACHE[scenario.map_size]

    episode = rollout(_POLICY_CACHE[spec], env, scenario.seed, scenario.reset_options())

    labels = {
        "method": spec.method,
        "train_seed": spec.train_seed,
        "map_rows": scenario.map_size[0],
        "map_cols": scenario.map_size[1],
        "layout": scenario.layout,
        "condition": scenario.condition,
    }
    row = {**labels, "distance_budget": budget, **episode_metrics(episode, budget, threshold)}
    records = [
        {**labels, "seed": scenario.seed, "end_reason": episode.end_reason, **record}
        for record in episode.records
    ]
    return row, records


def _report(progress: bool, i: int, n: int, task) -> None:
    if progress and (i == n or i % max(1, n // 50) == 0):
        spec, scenario = task[0], task[1]
        print(f"[{i}/{n}] {spec.method} seed={spec.train_seed} {scenario.condition} map={scenario.seed}",
              flush=True)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


# --------------------------------------------------------------------------- command line


def main(argv=None):
    """Reproducible evaluation command:

        uv run python -m evaluation.evaluate --out results/test --workers 2

    Writes run_config.json and scenarios.csv next to episodes.csv / records.csv. Re-running the
    same command resumes an interrupted run.
    """
    import argparse
    import json
    import subprocess
    from datetime import datetime, timezone

    from .scenarios import TEST_SEEDS_PER_CONDITION, make_test_scenarios, save_scenarios

    parser = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="results/test")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--budget-per-cell", type=float, default=0.3,
                        help="distance budget = this * map rows * map cols (default 0.3)")
    parser.add_argument("--seeds-per-condition", type=int, default=TEST_SEEDS_PER_CONDITION)
    parser.add_argument("--methods", nargs="*", help="only these methods, e.g. closest area")
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    args = parser.parse_args(argv)

    policies = all_policies(args.models_dir)
    if args.methods:
        policies = [p for p in policies if p.method in args.methods]
    scenarios = make_test_scenarios(seeds_per_condition=args.seeds_per_condition)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "args": vars(args),
        "distance_budget": f"{args.budget_per_cell} * map_rows * map_cols",
        "coverage_threshold": COVERAGE_THRESHOLD,
        "auc_horizon": "distance_budget",
        "policies": [vars(p) for p in policies],
        "scenarios": len(scenarios),
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2))
    save_scenarios(scenarios, out / "scenarios.csv")

    print(f"{len(policies)} policies x {len(scenarios)} scenarios -> {out}", flush=True)
    evaluate(policies, scenarios, area_scaled_budget(args.budget_per_cell), workers=args.workers, out_dir=out)
    print("done", flush=True)


if __name__ == "__main__":
    main()
