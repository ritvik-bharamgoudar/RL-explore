"""Evaluate a saved MaskablePPO frontier policy against masked baselines.

Coverage is sampled after every sensor update (one robot cell movement), even
though a PPO action executes an entire A* path. This is evaluation-only
instrumentation: the training environment and agent behavior are unchanged.

Examples:
    python evaluate.py --model models/ppo_D3_H2_seed42/final_model.zip --seeds 3
    python evaluate.py --model models/ppo_D3_H2_seed42/final_model.zip --seeds 20 --no-baselines
"""

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from sb3_contrib import MaskablePPO

from indoor_env.env_updated import IndoorEnv
from rewards import RewardConfig, compute_reward

EVALUATION_PROTOCOL = "cellwise_v2"
FREE = 0


def reward_config_for_model(model_path: Path) -> RewardConfig:
    manifest_path = model_path.parent / "config.json"
    if not manifest_path.exists():
        print("Warning: config.json not found; using RewardConfig defaults for evaluation.")
        return RewardConfig()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    accepted = {field.name for field in fields(RewardConfig)}
    params = {k: v for k, v in manifest.get("reward", {}).items() if k in accepted}
    return RewardConfig(**params)


def make_evaluation_env(reward_cfg, size, max_steps):
    return IndoorEnv(
        size=tuple(size), default_connection="mixed", max_steps=max_steps,
        reward_cfg=reward_cfg, reward_fn=compute_reward,
    )


def evaluate_episode(env, seed, strategy, model=None, budget=500.0,
                     threshold=0.95, curve_step=100.0,
                     curve_max_distance=2000.0):
    """Evaluate one episode, recording coverage after each sensor update.

    Coverage at a distance x is the most recently observed coverage at a
    robot position reached with traveled distance <= x. This is a staircase
    curve, appropriate for sensing at discrete grid-cell positions.
    """
    obs, info = env.reset(seed=int(seed))
    start_pos = tuple(env.agent)
    action_rng = np.random.default_rng(int(seed) + 1_000_003)
    total_free = int(np.count_nonzero(env.grid == FREE))
    if total_free <= 0:
        raise RuntimeError("Evaluation map has no free cells")

    initial_coverage = float(info["coverage"])
    coverage_at_budget = initial_coverage
    distance_to_threshold = 0.0 if initial_coverage >= threshold else None
    total_reward = 0.0
    terminated = truncated = False
    reason = "initial_success" if distance_to_threshold is not None else ""

    # Grid-cell steps are of length 1 or sqrt(2), not necessarily integers.
    # Keep the most recent sensor observation at or below each target distance.
    targets = np.arange(
        0, int(np.floor(curve_max_distance / curve_step)) + 1,
        dtype=float,
    ) * curve_step
    curve_values = [initial_coverage] * len(targets)
    next_target = 1
    latest_coverage = initial_coverage
    latest_distance = 0.0
    epsilon = 1e-9

    # _update_sensor() is invoked at every traveled cell by IndoorEnv.step().
    # Wrap it on this instance only; restore in finally. The wrapper does not
    # modify the observation, policy or reward computation.
    original_update_sensor = env._update_sensor

    def monitored_update_sensor():
        nonlocal coverage_at_budget, distance_to_threshold
        nonlocal next_target, latest_coverage, latest_distance
        original_update_sensor()
        distance = float(env.distance_traveled)
        cov = float(np.count_nonzero(env.discovered_map == FREE)) / total_free
        if distance + epsilon < latest_distance:
            raise RuntimeError("Robot distance unexpectedly decreased")

        # A target crossed during this move gets the previous cell's coverage.
        while next_target < len(targets) and targets[next_target] < distance - epsilon:
            curve_values[next_target] = latest_coverage
            next_target += 1
        if distance <= budget + epsilon:
            coverage_at_budget = cov
        if distance_to_threshold is None and cov >= threshold:
            distance_to_threshold = distance
        while next_target < len(targets) and targets[next_target] <= distance + epsilon:
            curve_values[next_target] = cov
            next_target += 1
        latest_coverage = cov
        latest_distance = distance

    env._update_sensor = monitored_update_sensor
    try:
        while not (terminated or truncated or distance_to_threshold is not None):
            mask = env.action_masks()
            valid_actions = np.flatnonzero(mask)
            if len(valid_actions) == 0:
                reason = "no_candidates"
                break

            if strategy == "ppo":
                action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                action = int(action)
            elif strategy == "random":
                action = int(action_rng.choice(valid_actions))
            elif strategy == "nearest":
                action = int(valid_actions[0])
            else:
                raise ValueError(f"Unknown strategy: {strategy}")
            if not mask[action]:
                raise RuntimeError(f"Policy selected invalid action {action}")

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if terminated:
                reason = "coverage_target" if distance_to_threshold is not None else "no_candidates"
            elif truncated:
                reason = "max_steps"
    finally:
        env._update_sensor = original_update_sensor

    # Once an episode ends, coverage stays fixed for all larger budgets.
    while next_target < len(targets):
        curve_values[next_target] = latest_coverage
        next_target += 1

    success = distance_to_threshold is not None
    row = {
        "strategy": strategy,
        "seed": int(seed),
        "height": int(env.grid.shape[0]),
        "width": int(env.grid.shape[1]),
        "start_row": int(start_pos[0]),
        "start_col": int(start_pos[1]),
        "success": int(success),
        "coverage_final": float(info["coverage"]),
        "coverage_at_budget": float(coverage_at_budget),
        "distance_traveled": float(info["distance_traveled"]),
        "distance_to_95": distance_to_threshold,
        "frontier_decisions": int(info["steps"]),
        "revisit_distance": float(info["revisit_distance"]),
        "total_reward": total_reward,
        "end_reason": reason,
    }
    curve_rows = [
        {"strategy": strategy, "seed": int(seed),
         "distance_budget": float(target), "coverage": float(cov)}
        for target, cov in zip(targets, curve_values)
    ]
    return row, curve_rows


def summary(rows):
    success_rows = [r for r in rows if r["success"]]
    return {
        "episodes": len(rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "mean_final_coverage": float(np.mean([r["coverage_final"] for r in rows])),
        "mean_coverage_at_budget": float(np.mean([r["coverage_at_budget"] for r in rows])),
        "mean_total_distance": float(np.mean([r["distance_traveled"] for r in rows])),
        "mean_distance_to_95_success_only": (
            float(np.mean([r["distance_to_95"] for r in success_rows]))
            if success_rows else None
        ),
        "mean_frontier_decisions": float(np.mean([r["frontier_decisions"] for r in rows])),
    }


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--size", nargs=2, type=int, default=[100, 100], metavar=("H", "W"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--distance-budget", type=float, default=500.0)
    parser.add_argument("--curve-step", type=float, default=100.0)
    parser.add_argument("--curve-max-distance", type=float, default=2000.0)
    parser.add_argument("--output", type=Path, default=Path("evaluation"))
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()
    if (args.seeds <= 0 or args.max_steps <= 0 or args.distance_budget <= 0
            or min(args.size) <= 0 or args.curve_step <= 0 or args.curve_max_distance <= 0):
        parser.error("All counts, distances, and map dimensions must be positive")
    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    model = MaskablePPO.load(str(args.model), device="cpu")
    reward_cfg = reward_config_for_model(args.model)
    env = make_evaluation_env(reward_cfg, args.size, args.max_steps)
    strategies = ["ppo"] if args.no_baselines else ["ppo", "random", "nearest"]
    rows, curves = [], []
    try:
        if env.observation_space.shape != model.observation_space.shape:
            raise ValueError(
                f"Observation mismatch: model expects {model.observation_space.shape}, "
                f"env has {env.observation_space.shape}"
            )
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            for strategy in strategies:
                row, curve_rows = evaluate_episode(
                    env, seed, strategy, model=model,
                    budget=args.distance_budget,
                    curve_step=args.curve_step,
                    curve_max_distance=args.curve_max_distance,
                )
                rows.append(row)
                curves.extend(curve_rows)
                print(
                    f"seed={seed} {strategy:7s} success={row['success']} "
                    f"coverage={row['coverage_final']:.3f} "
                    f"distance={row['distance_traveled']:.1f} "
                    f"distance_to_95={row['distance_to_95']} "
                    f"budget_coverage={row['coverage_at_budget']:.3f}",
                    flush=True,
                )
    finally:
        env.close()

    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "episodes.csv", rows)
    save_csv(args.output / "coverage_curve.csv", curves)
    results = {name: summary([r for r in rows if r["strategy"] == name]) for name in strategies}
    report = {
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "model": str(args.model),
        "map_size": args.size,
        "map_seeds": list(range(args.seed_start, args.seed_start + args.seeds)),
        "distance_budget": args.distance_budget,
        "curve_step": args.curve_step,
        "curve_max_distance": args.curve_max_distance,
        "max_steps": args.max_steps,
        "reward_config": vars(reward_cfg),
        "note": "Coverage is measured after every sensor update along A* paths. "
                "For a budget between robot positions, use coverage at the last reached cell. "
                "Distance to 95% is measured at first crossing, not at frontier arrival.",
        "results": results,
    }
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSUMMARY")
    for name, stats in results.items():
        print(
            f"{name}: success={stats['success_rate']:.1%}, "
            f"coverage@budget={stats['mean_coverage_at_budget']:.3f}, "
            f"mean_distance_to_95(success only)={stats['mean_distance_to_95_success_only']}"
        )
    print(f"\nSaved {args.output / 'episodes.csv'}, {args.output / 'coverage_curve.csv'} and {summary_path}")


if __name__ == "__main__":
    main()
