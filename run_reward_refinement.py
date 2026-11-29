"""Refine reward parameters with PPO H2 fixed across all three reward families.

From the RL-explore project root:
    python run_reward_refinement.py --smoke
    python run_reward_refinement.py --seeds 42 123
    python run_reward_refinement.py --seeds 42 123 --timesteps 20480

Uses the existing train.py interface with training_cfg= and run_name=.
This is a *validation* experiment, not final training or test evaluation.

IMPORTANT: gamma here is PPO's discount and the potential-shaping discount;
keep both at 0.99. The coefficient being tuned for potential is eta.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from rewards import RewardConfig
from run_training import make_env
from train import train
from training_config import TrainingConfig


ALPHA = 0.02
GAMMA = 0.99
BETA_VALUES = (0.005, 0.01, 0.02, 0.03)
ETA_VALUES = (0.5, 1.0, 2.0, 4.0)


def reward_variants():
    variants = [("A1", RewardConfig(reward_type="area", alpha=ALPHA, beta=0.0))]
    for beta in BETA_VALUES:
        label = f"D_b{beta:g}"
        variants.append((label, RewardConfig(reward_type="area_distance", alpha=ALPHA, beta=beta)))
    for eta in ETA_VALUES:
        label = f"P_eta{eta:g}"
        variants.append((label, RewardConfig(reward_type="potential", alpha=ALPHA, beta=0.0, eta=eta, gamma=GAMMA)))
    return variants


def write_index(rows, index_path):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name", "reward_id", "reward_type", "alpha", "beta", "eta", "gamma",
        "ppo_id", "learning_rate", "n_steps", "timesteps_requested", "seed", "model_path", "status"
    ]
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=20_480)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--smoke", action="store_true", help="Train one D variant for 1 H2 rollout (512 steps)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing final_model.zip files")
    args = parser.parse_args()
    if args.timesteps <= 0 or not args.seeds or any(seed < 0 for seed in args.seeds):
        parser.error("--timesteps must be positive and --seeds must contain nonnegative integers")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must not contain duplicates")

    # Lock H2 *for every reward configuration*.
    base_cfg = TrainingConfig()
    h2 = replace(base_cfg, learning_rate=3e-4, n_steps=512, gamma=GAMMA)
    variants = reward_variants()
    seeds = args.seeds
    timesteps = args.timesteps
    if args.smoke:
        variants = [next((name, rc) for name, rc in variants if name == "D_b0.01")]
        seeds = [args.seeds[0]]
        timesteps = 512

    if h2.gamma != GAMMA:
        raise ValueError("PPO gamma and shaping gamma must be equal")
    rows = []
    total = len(variants) * len(seeds)
    try:
        for i, (reward_id, reward_cfg) in enumerate(variants):
            for j, seed in enumerate(seeds):
                training_cfg = replace(h2, seed=seed)
                if reward_cfg.reward_type == "potential" and reward_cfg.gamma != training_cfg.gamma:
                    raise ValueError("Potential shaping gamma must equal PPO gamma")
                suffix = "_SMOKE" if args.smoke else ""
                run_name = f"refine_{reward_id}_H2_seed{seed}{suffix}"
                model_path = Path(training_cfg.model_dir) / run_name / "final_model.zip"
                print(
                    f"\n[{i * len(seeds) + j + 1}/{total}] {run_name} | "
                    f"reward={reward_cfg} | lr={training_cfg.learning_rate:g} "
                    f"n_steps={training_cfg.n_steps} timesteps={timesteps}",
                    flush=True,
                )
                if model_path.exists() and not args.overwrite:
                    status = "skipped_existing"
                    print(f"SKIP: {model_path} exists", flush=True)
                else:
                    trained_path = train(
                        env_factory=make_env,
                        reward_cfg=reward_cfg,
                        seed=seed,
                        timesteps=timesteps,
                        training_cfg=training_cfg,
                        run_name=run_name,
                    )
                    print(f"Saved: {trained_path}", flush=True)
                    status = "trained"

                rows.append({
                    "run_name": run_name,
                    "reward_id": reward_id,
                    "reward_type": reward_cfg.reward_type,
                    "alpha": reward_cfg.alpha,
                    "beta": reward_cfg.beta,
                    "eta": getattr(reward_cfg, "eta", 0.0),
                    "gamma": getattr(reward_cfg, "gamma", GAMMA),
                    "ppo_id": "H2",
                    "learning_rate": training_cfg.learning_rate,
                    "n_steps": training_cfg.n_steps,
                    "timesteps_requested": timesteps,
                    "seed": seed,
                    "model_path": str(model_path),
                    "status": status,
                })
                # Persist index even if a subsequent model fails/interrupted.
                index_path = Path("experiments") / (
                    "reward_refinement_H2_smoke.csv" if args.smoke else "reward_refinement_H2.csv"
                )
                write_index(rows, index_path)
    finally:
        if rows:
            print(f"\nIndex saved: {index_path}", flush=True)

    print(f"Completed {len(rows)} configurations.")


if __name__ == "__main__":
    main()
