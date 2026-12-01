"""Train PPO hyperparameter screening for three frontier-exploration rewards.

From the RL-explore repository root:
    python run_ppo_experiments.py --smoke
    python run_ppo_experiments.py
    python run_ppo_experiments.py --rewards D3 --timesteps 20480

Requires train.py to accept training_cfg= and run_name= (see project setup).
Existing model directories are skipped by default to avoid overwriting results.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from rewards import RewardConfig
from run_training import make_env
from train import train
from training_config import TrainingConfig


# Representative reward functions selected from the reward screening.
REWARDS = {
    "A1": RewardConfig(reward_type="area", alpha=0.02, beta=0.0),
    "D3": RewardConfig(reward_type="area_distance", alpha=0.02, beta=0.01),
    "P3": RewardConfig(reward_type="potential", alpha=0.02, beta=0.0, eta=2.0, gamma=0.99),
}

# H5 is the original PPO baseline.
PPO_CONFIGS = {
    "H1": (1e-4, 512),
    "H2": (3e-4, 512),
    "H3": (1e-3, 512),
    "H4": (1e-4, 1024),
    "H5": (3e-4, 1024),
    "H6": (1e-3, 1024),
}


def main():
    parser = argparse.ArgumentParser(description="Run the PPO hyperparameter screening.")
    parser.add_argument("--timesteps", type=int, default=20_480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rewards", nargs="+", choices=list(REWARDS), default=list(REWARDS))
    parser.add_argument("--configs", nargs="+", choices=list(PPO_CONFIGS), default=list(PPO_CONFIGS))
    parser.add_argument("--smoke", action="store_true", help="Train only H1/D3 for one rollout, under a test-only name.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing final_model.zip files.")
    args = parser.parse_args()

    if args.timesteps <= 0:
        parser.error("--timesteps must be positive")

    rewards = ["D3"] if args.smoke else args.rewards
    configs = ["H1"] if args.smoke else args.configs
    budget = 512 if args.smoke else args.timesteps
    base_cfg = TrainingConfig()
    rows = []
    total = len(rewards) * len(configs)

    for i, reward_id in enumerate(rewards):
        reward_cfg = REWARDS[reward_id]
        for j, h_id in enumerate(configs):
            lr, n_steps = PPO_CONFIGS[h_id]
            training_cfg = replace(base_cfg, learning_rate=lr, n_steps=n_steps, seed=args.seed)
            # PPO and potential shaping should use the same discount factor.
            if reward_cfg.reward_type == "potential" and reward_cfg.gamma != training_cfg.gamma:
                raise ValueError("Potential reward gamma must equal PPO gamma")

            suffix = "_SMOKE" if args.smoke else ""
            run_name = f"ppo_{reward_id}_{h_id}_seed{args.seed}{suffix}"
            model_path = Path(training_cfg.model_dir) / run_name / "final_model.zip"
            number = i * len(configs) + j + 1
            print(f"\n[{number}/{total}] {run_name} | lr={lr:g}, n_steps={n_steps}, timesteps={budget}", flush=True)

            if model_path.exists() and not args.overwrite:
                print(f"SKIP: model already exists at {model_path}", flush=True)
                status = "skipped_existing"
            else:
                returned = train(
                    env_factory=make_env,
                    reward_cfg=reward_cfg,
                    seed=args.seed,
                    timesteps=budget,
                    training_cfg=training_cfg,
                    run_name=run_name,
                )
                print(f"Saved: {returned}", flush=True)
                status = "trained"

            rows.append({
                "run_name": run_name,
                "reward_id": reward_id,
                "ppo_id": h_id,
                "learning_rate": lr,
                "n_steps": n_steps,
                "timesteps_requested": budget,
                "seed": args.seed,
                "model_path": str(model_path),
                "status": status,
            })

    out_dir = Path("experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_path = out_dir / f"ppo_screen_seed{args.seed}{suffix}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nCompleted {len(rows)} configurations. Experiment index: {out_path}")


if __name__ == "__main__":
    main()
