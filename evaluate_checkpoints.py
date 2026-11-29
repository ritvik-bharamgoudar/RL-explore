"""Validate final-training PPO checkpoints on fixed maps and select one per run.

Run from the RL-explore root directory:
    python evaluate_checkpoints.py --limit 1 --seeds 3 --output evaluation/checkpoints_smoke
    python evaluate_checkpoints.py --seeds 20

Uses evaluate.py's cellwise_v2 sensor-level coverage measurement. Saves after
EACH checkpoint, and resumes without repeating matching completed evaluations.
Does not use final test maps and does not train or modify policies.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from evaluate import (
    EVALUATION_PROTOCOL,
    evaluate_episode,
    make_evaluation_env,
    save_csv,
    summary,
)
from rewards import RewardConfig


EXPECTED_STEPS = tuple(range(10_240, 102_401, 10_240))
EXPECTED_SEEDS = (42, 123, 456, 789, 2026)
REWARDS = ("area", "area_distance", "potential")


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def list_jobs(models_dir, requested_rewards, requested_seeds):
    jobs = []
    for reward in requested_rewards:
        for seed in requested_seeds:
            run_name = f"final_{reward}_H2_seed{seed}"
            folder = models_dir / run_name
            manifest_path = folder / "config.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing training config: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            reward_config = RewardConfig(**manifest["reward"])
            if reward_config.reward_type != reward:
                raise ValueError(f"Reward mismatch for {run_name}")
            if int(manifest.get("seed", -1)) != seed:
                raise ValueError(f"Training seed mismatch for {run_name}")
            for steps in EXPECTED_STEPS:
                checkpoint = folder / "checkpoints" / f"checkpoint_{steps:06d}_steps.zip"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
                jobs.append((run_name, reward, seed, steps, checkpoint, reward_config))
    return jobs


def auc_from_curves(curve_rows, curve_max_distance):
    """Mean normalized trapezoidal AUC, with one equal-weight contribution per map."""
    grouped = defaultdict(list)
    for row in curve_rows:
        grouped[int(row["seed"])].append((float(row["distance_budget"]), float(row["coverage"])))
    auc_values = []
    for samples in grouped.values():
        samples.sort()
        x = np.asarray([p[0] for p in samples], dtype=float)
        y = np.asarray([p[1] for p in samples], dtype=float)
        if abs(x[0]) > 1e-8 or abs(x[-1] - curve_max_distance) > 1e-8:
            raise ValueError("Coverage curve does not cover the full AUC interval")
        auc_values.append(float(np.trapezoid(y, x) / curve_max_distance)
                          if hasattr(np, "trapezoid") else float(np.trapz(y, x) / curve_max_distance))
    return float(np.mean(auc_values))


def matches_report(report, args, checkpoint, map_seeds):
    return (
        report.get("evaluation_protocol") == EVALUATION_PROTOCOL
        and Path(report.get("checkpoint", "")).resolve() == checkpoint.resolve()
        and report.get("map_seeds") == map_seeds
        and report.get("map_size") == list(args.size)
        and report.get("max_steps") == args.max_steps
        and report.get("distance_budget") == args.distance_budget
        and report.get("curve_step") == args.curve_step
        and report.get("curve_max_distance") == args.curve_max_distance
        and "auc_coverage" in report
        and (args.output / report.get("output_subdir", "") / "episodes.csv").is_file()
    )


def evaluate_checkpoint(checkpoint, reward_config, args, map_seeds):
    model = MaskablePPO.load(str(checkpoint), device="cpu")
    env = make_evaluation_env(reward_config, args.size, args.max_steps)
    rows, curves = [], []
    try:
        if model.observation_space.shape != env.observation_space.shape:
            raise ValueError(
                f"Observation mismatch for {checkpoint}: "
                f"model={model.observation_space.shape}, env={env.observation_space.shape}"
            )
        for map_seed in map_seeds:
            row, curve = evaluate_episode(
                env, map_seed, "ppo", model=model,
                budget=args.distance_budget,
                threshold=0.95,
                curve_step=args.curve_step,
                curve_max_distance=args.curve_max_distance,
            )
            rows.append(row)
            curves.extend(curve)
    finally:
        env.close()
    return rows, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/final_checkpoints_H2"))
    parser.add_argument("--seeds", type=int, default=20, help="Number of validation maps per checkpoint")
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--size", nargs=2, type=int, default=[100, 100], metavar=("H", "W"))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--distance-budget", type=float, default=500.0)
    parser.add_argument("--curve-step", type=float, default=100.0)
    parser.add_argument("--curve-max-distance", type=float, default=2000.0)
    parser.add_argument("--rewards", nargs="+", choices=REWARDS, default=list(REWARDS))
    parser.add_argument("--train-seeds", nargs="+", type=int, default=list(EXPECTED_SEEDS))
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N checkpoints, for testing")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if (args.seeds <= 0 or args.max_steps <= 0 or min(args.size) <= 0 or
            args.curve_step <= 0 or args.curve_max_distance <= 0 or
            args.distance_budget <= 0 or (args.limit is not None and args.limit <= 0)):
        parser.error("Counts, dimensions, distances, and --limit must be positive")
    if len(set(args.train_seeds)) != len(args.train_seeds):
        parser.error("Training seeds must be unique")
    # Endpoints of the curve grid must include D_max for an exact common AUC interval.
    divisions = args.curve_max_distance / args.curve_step
    if not np.isclose(divisions, round(divisions), atol=1e-9):
        parser.error("--curve-max-distance must be a multiple of --curve-step")

    jobs = list_jobs(args.models_dir, args.rewards, args.train_seeds)
    expected_count = len(jobs)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    map_seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    args.output.mkdir(parents=True, exist_ok=True)
    comparison = []
    print(f"Checkpoints: {len(jobs)} of {expected_count}; validation maps per checkpoint: {len(map_seeds)}", flush=True)
    print(f"Total episodes this command: {len(jobs) * len(map_seeds)} (cached checkpoints are skipped)", flush=True)

    for i, (run_name, reward, train_seed, steps, checkpoint, reward_cfg) in enumerate(jobs, 1):
        subdir = f"{run_name}/checkpoint_{steps:06d}"
        result_dir = args.output / subdir
        summary_path = result_dir / "summary.json"
        report = None
        if summary_path.is_file() and not args.overwrite:
            try:
                old = json.loads(summary_path.read_text(encoding="utf-8"))
                if matches_report(old, args, checkpoint, map_seeds):
                    report = old
            except (OSError, ValueError):
                pass
        if report is None:
            print(f"[{i}/{len(jobs)}] EVAL {run_name} @ {steps:,}", flush=True)
            rows, curves = evaluate_checkpoint(checkpoint, reward_cfg, args, map_seeds)
            stats = summary(rows)
            auc = auc_from_curves(curves, args.curve_max_distance)
            result_dir.mkdir(parents=True, exist_ok=True)
            save_csv(result_dir / "episodes.csv", rows)
            save_csv(result_dir / "coverage_curve.csv", curves)
            report = {
                "evaluation_protocol": EVALUATION_PROTOCOL,
                "checkpoint": str(checkpoint.resolve()),
                "output_subdir": subdir,
                "run_name": run_name,
                "reward": reward,
                "train_seed": train_seed,
                "train_timesteps": steps,
                "map_size": list(args.size),
                "map_seeds": map_seeds,
                "max_steps": args.max_steps,
                "distance_budget": args.distance_budget,
                "curve_step": args.curve_step,
                "curve_max_distance": args.curve_max_distance,
                "auc_coverage": auc,
                "results": {"ppo": stats},
            }
            summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        else:
            print(f"[{i}/{len(jobs)}] SKIP {run_name} @ {steps:,} (cached)", flush=True)

        stats = report["results"]["ppo"]
        comparison.append({
            "run_name": run_name, "reward": reward, "train_seed": train_seed,
            "train_timesteps": steps, "checkpoint": str(checkpoint),
            "auc_coverage": report["auc_coverage"],
            "coverage_at_500": stats["mean_coverage_at_budget"],
            "success_rate": stats["success_rate"],
            "distance_to_95_success_only": stats["mean_distance_to_95_success_only"],
        })
        write_csv(args.output / "checkpoint_comparison.csv", comparison)
        print(f"    AUC={report['auc_coverage']:.4f}, coverage@{args.distance_budget:g}="
              f"{stats['mean_coverage_at_budget']:.3f}, success={stats['success_rate']:.0%}", flush=True)

    # Select one checkpoint for each completed run only. No selection from a
    # partially evaluated run, preventing --limit/interrupt bias.
    grouped = defaultdict(list)
    for row in comparison:
        grouped[row["run_name"]].append(row)
    selected = []
    for name, group in sorted(grouped.items()):
        if {r["train_timesteps"] for r in group} != set(EXPECTED_STEPS):
            continue
        # Primary: largest coverage AUC. Tie-break: earlier checkpoint.
        best = max(group, key=lambda r: (r["auc_coverage"], -r["train_timesteps"]))
        selected.append(best)
    write_csv(args.output / "selected_checkpoints.csv", selected)

    # Curves show mean and SD ACROSS training seeds, at each checkpoint step.
    aggregated = defaultdict(list)
    for row in comparison:
        aggregated[(row["reward"], row["train_timesteps"])].append(row["auc_coverage"])
    learning_curve = []
    for (reward, steps), values in sorted(aggregated.items()):
        learning_curve.append({
            "reward": reward, "train_timesteps": steps, "train_seeds_evaluated": len(values),
            "mean_auc": float(np.mean(values)),
            "std_auc": float(np.std(values, ddof=1)) if len(values) > 1 else "",
        })
    write_csv(args.output / "learning_curves.csv", learning_curve)
    print(f"\nSaved results in: {args.output}")
    print(f"Completed checkpoint selections: {len(selected)}/{len(args.rewards) * len(args.train_seeds)}")
    print("Files: checkpoint_comparison.csv, selected_checkpoints.csv (when complete), learning_curves.csv")
    if len(selected) == len(args.rewards) * len(args.train_seeds):
        print("All selected checkpoints ready for held-out generalization tests.")
    else:
        print("Some runs incomplete: selected_checkpoints.csv includes only fully evaluated runs.")


if __name__ == "__main__":
    main()
