"""Evaluate PPO hyperparameter experiments on identical held-out maps.

From the RL-explore project root:
    python evaluate_ppo_experiments.py
    python evaluate_ppo_experiments.py --seeds 3  # quick functionality test
    python evaluate_ppo_experiments.py --overwrite

Reads experiments/ppo_screen_seed42.csv created by run_ppo_experiments.py.
Runs the existing evaluate.py once per model and aggregates its summary.json files.
By default only PPO is evaluated: the Random/Nearest baselines were already
measured on the same seeds and can be added with --with-baselines.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EVALUATION_PROTOCOL = "cellwise_v2"


def load_index(index_path):
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Experiment index not found: {index_path}\n"
            "Run run_ppo_experiments.py first, or pass --index to its CSV file."
        )
    with index_path.open(newline="", encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    required = {"run_name", "reward_id", "ppo_id", "learning_rate", "n_steps", "model_path"}
    if not records or not required.issubset(records[0]):
        raise ValueError(f"Invalid experiment index: {index_path}")
    return records


def matching_report(report, args, model_path):
    """Skip only if an existing report matches this particular evaluation."""
    return (
        report.get("evaluation_protocol") == EVALUATION_PROTOCOL
        and report.get("curve_step") == args.curve_step
        and report.get("curve_max_distance") == args.curve_max_distance
        and (ROOT / Path(report.get("model", ""))).resolve()
        == (ROOT / model_path).resolve()
        and report.get("map_size") == [args.size[0], args.size[1]]
        and report.get("map_seeds") == list(range(args.seed_start, args.seed_start + args.seeds))
        and report.get("distance_budget") == args.distance_budget
        and report.get("max_steps") == args.max_steps
        and "ppo" in report.get("results", {})
        and (not args.with_baselines or {"random", "nearest"}.issubset(report.get("results", {})))
    )


def write_combined(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "comparison.csv"
    if not rows:
        return path
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("experiments/ppo_screen_seed42.csv"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/ppo_screen_seed42"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--size", nargs=2, type=int, default=[100, 100], metavar=("H", "W"))
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--distance-budget", type=float, default=500.0)
    parser.add_argument("--curve-step", type=float, default=100.0)
    parser.add_argument("--curve-max-distance", type=float, default=2000.0)
    parser.add_argument("--with-baselines", action="store_true", help="Also evaluate Random and Nearest per model (slower).")
    parser.add_argument("--overwrite", action="store_true", help="Re-evaluate even if a matching summary.json exists.")
    args = parser.parse_args()
    if args.seeds <= 0 or args.distance_budget <= 0 or args.curve_step <= 0 or args.curve_max_distance <= 0 or args.max_steps <= 0 or min(args.size) <= 0:
        parser.error("seeds, map dimensions, max-steps and distance-budget must be positive")

    index_path = args.index if args.index.is_absolute() else ROOT / args.index
    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    records = load_index(index_path)
    results = []
    print(f"Evaluating {len(records)} models on {args.seeds} maps (seeds {args.seed_start}–{args.seed_start + args.seeds - 1})", flush=True)

    for i, record in enumerate(records, start=1):
        run_name = record["run_name"]
        model_path = Path(record["model_path"])
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        # evaluate.py gets a consistent relative path when the model is in the repo.
        model_arg = str(model_path.relative_to(ROOT)) if model_path.is_relative_to(ROOT) else str(model_path)
        model_path = Path(model_arg)
        eval_dir = output_dir / run_name
        summary_path = eval_dir / "summary.json"
        print(f"\n[{i}/{len(records)}] {run_name}", flush=True)
        absolute_model = model_path if model_path.is_absolute() else ROOT / model_path
        if not absolute_model.is_file():
            raise FileNotFoundError(f"Missing model for {run_name}: {absolute_model}")

        report = None
        if summary_path.is_file() and not args.overwrite:
            try:
                previous = json.loads(summary_path.read_text(encoding="utf-8"))
                if matching_report(previous, args, model_path):
                    report = previous
                    print("  SKIP: matching evaluation already exists", flush=True)
            except (ValueError, OSError):
                pass

        if report is None:
            cmd = [
                sys.executable, str(ROOT / "evaluate.py"),
                "--model", str(model_arg),
                "--seeds", str(args.seeds),
                "--seed-start", str(args.seed_start),
                "--size", *map(str, args.size),
                "--max-steps", str(args.max_steps),
                "--distance-budget", str(args.distance_budget),
                "--curve-step", str(args.curve_step),
                "--curve-max-distance", str(args.curve_max_distance),
                "--output", str(eval_dir),
            ]
            if not args.with_baselines:
                cmd.append("--no-baselines")
            subprocess.run(cmd, cwd=ROOT, check=True)
            report = json.loads(summary_path.read_text(encoding="utf-8"))

        ppo = report["results"]["ppo"]
        results.append({
            "run_name": run_name,
            "reward_id": record["reward_id"],
            "ppo_id": record["ppo_id"],
            "learning_rate": record["learning_rate"],
            "n_steps": record["n_steps"],
            "train_seed": record.get("seed", ""),
            "train_timesteps": record.get("timesteps_requested", ""),
            "episodes": ppo["episodes"],
            "success_rate": ppo["success_rate"],
            "coverage_at_budget": ppo["mean_coverage_at_budget"],
            "distance_to_95": ppo["mean_distance_to_95_success_only"],
            "mean_total_distance": ppo["mean_total_distance"],
            "frontier_decisions": ppo["mean_frontier_decisions"],
        })
        print(
            f"  PPO: success={ppo['success_rate']:.1%}, "
            f"coverage@{args.distance_budget:g}={ppo['mean_coverage_at_budget']:.3f}, "
            f"distance_to_95={ppo['mean_distance_to_95_success_only']}",
            flush=True,
        )
        write_combined(results, output_dir)

    print("\nRANKING (coverage at budget; higher is better)")
    for rank, row in enumerate(sorted(results, key=lambda x: x["coverage_at_budget"], reverse=True), start=1):
        print(
            f"{rank:2d}. {row['run_name']:<24} "
            f"coverage={row['coverage_at_budget']:.3f} "
            f"distance_to_95={row['distance_to_95']}",
        )
    print(f"\nSaved: {output_dir / 'comparison.csv'}")
    print("Per-model episodes.csv and summary.json are in subfolders.")


if __name__ == "__main__":
    main()
