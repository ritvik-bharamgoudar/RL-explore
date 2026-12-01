"""Train 5 independent MaskablePPO policies for each of 3 reward functions.

Run from RL-explore root:
    python run_final_training.py --smoke
    python run_final_training.py
    python run_final_training.py --resume  # continue interrupted models from checkpoint

No changes to train.py required. Uses the project's run_training.make_env.
"""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch.nn as nn
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from rewards import RewardConfig
from run_training import make_env
from training_config import TrainingConfig

SEEDS = (42, 123, 456, 789, 2026)
BUDGET = 102_400            # Exactly 200 PPO-H2 rollouts
CHECKPOINT_INTERVAL = 10_240  # Exactly 20 PPO-H2 rollouts


def reward_variants():
    return {
        "area": RewardConfig(reward_type="area", alpha=0.02, beta=0.0),
        "area_distance": RewardConfig(reward_type="area_distance", alpha=0.02, beta=0.03),
        "potential": RewardConfig(reward_type="potential", alpha=0.02, beta=0.0, eta=2.0, gamma=0.99),
    }


class PeriodicCheckpoint(BaseCallback):
    """Save the model on fixed GLOBAL timestep milestones."""

    def __init__(self, folder, interval, verbose=0):
        super().__init__(verbose)
        self.folder = Path(folder)
        self.interval = interval

    def _on_step(self):
        step = self.num_timesteps
        if step > 0 and step % self.interval == 0:
            target = self.folder / f"checkpoint_{step:06d}_steps.zip"
            self.model.save(str(target))
            print(f"  CHECKPOINT: {target}", flush=True)
        return True


def write_index(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["run_name", "reward_id", "reward_type", "alpha", "beta", "eta", "gamma",
               "ppo_id", "learning_rate", "n_steps", "timesteps_requested", "seed",
               "model_path", "status"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One 512-step test model in a separate folder")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted model from its last checkpoint")
    parser.add_argument("--timesteps", type=int, default=BUDGET)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--rewards", nargs="+", choices=list(reward_variants()), default=list(reward_variants()))
    args = parser.parse_args()
    if args.timesteps <= 0 or any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Invalid timesteps or duplicate/negative seeds")
    if args.smoke and args.resume:
        parser.error("--smoke and --resume cannot be combined")

    cfg = replace(TrainingConfig(), learning_rate=3e-4, n_steps=512, batch_size=64,
                  n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
                  ent_coef=0.01, net_arch=(64, 64))
    budget = 512 if args.smoke else args.timesteps
    if budget % cfg.n_steps != 0:
        parser.error("--timesteps must be divisible by 512 (PPO rollout length)")
    variants = reward_variants()
    jobs = [(rid, seed) for rid in args.rewards for seed in args.seeds]
    if args.smoke:
        jobs = [("area_distance", 42)]

    index_path = Path("experiments/final_training_H2_smoke.csv" if args.smoke
                      else "experiments/final_training_H2.csv")
    rows = []
    for rid, seed in jobs:
        reward = variants[rid]
        name = f"final_{rid}_H2_seed{seed}" + ("_SMOKE" if args.smoke else "")
        rows.append(dict(run_name=name, reward_id=rid, reward_type=reward.reward_type,
                         alpha=reward.alpha, beta=reward.beta,
                         eta=getattr(reward, "eta", 0.0), gamma=getattr(reward, "gamma", 0.99),
                         ppo_id="H2", learning_rate=cfg.learning_rate, n_steps=cfg.n_steps,
                         timesteps_requested=budget, seed=seed,
                         model_path=str(Path(cfg.model_dir) / name / "final_model.zip"), status="pending"))
    write_index(rows, index_path)

    for i, row in enumerate(rows, 1):
        name, rid, seed = row["run_name"], row["reward_id"], row["seed"]
        reward = variants[rid]
        model_dir = Path(cfg.model_dir) / name
        log_dir = Path(cfg.log_dir) / name
        checkpoint_dir = model_dir / "checkpoints"
        model_path = model_dir / "final_model.zip"
        manifest_path = model_dir / "config.json"
        print(f"\n[{i}/{len(rows)}] {name} ({budget} timesteps)", flush=True)

        if model_path.is_file():
            if not manifest_path.is_file():
                raise RuntimeError(f"Model exists but config.json missing: {model_dir}")
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved.get("requested_timesteps") != budget or saved.get("reward") != asdict(reward):
                raise RuntimeError(f"Existing model has different settings: {model_dir}")
            row["status"] = "skipped_existing"
            write_index(rows, index_path)
            print("SKIP: completed model exists", flush=True)
            continue

        previous = sorted(checkpoint_dir.glob("checkpoint_*_steps.zip")) if checkpoint_dir.exists() else []
        resume_from = previous[-1] if args.resume and previous else None
        if previous and not args.resume:
            raise RuntimeError(f"Partial run exists in {checkpoint_dir}. Use --resume to continue it.")
        if args.resume and not previous and model_dir.exists() and manifest_path.exists():
            raise RuntimeError(f"No checkpoint to resume in {model_dir}; inspect before restarting.")
        if manifest_path.is_file():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved.get("requested_timesteps") != budget or saved.get("reward") != asdict(reward):
                raise RuntimeError(f"Cannot resume with changed settings: {name}")

        model_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"reward": asdict(reward), "training": asdict(replace(cfg, seed=seed)),
                    "seed": seed, "requested_timesteps": budget,
                    "checkpoint_interval": CHECKPOINT_INTERVAL,
                    "note": "On resume, model weights/optimizer are restored; environment and RNG stream restart, so not bit-identical."}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        row["status"] = "running"
        write_index(rows, index_path)
        env = Monitor(make_env(reward, seed), filename=str(log_dir / "monitor.csv"))
        try:
            if resume_from is not None:
                model = MaskablePPO.load(str(resume_from), env=env, device="cpu", tensorboard_log=str(log_dir))
                remaining = budget - model.num_timesteps
                print(f"RESUME from {model.num_timesteps}, remaining {remaining}", flush=True)
            else:
                model = MaskablePPO(
                    policy="MlpPolicy", env=env,
                    learning_rate=cfg.learning_rate, n_steps=cfg.n_steps,
                    batch_size=cfg.batch_size, n_epochs=cfg.n_epochs,
                    gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
                    clip_range=cfg.clip_range, ent_coef=cfg.ent_coef,
                    vf_coef=cfg.vf_coef, max_grad_norm=cfg.max_grad_norm,
                    policy_kwargs=dict(activation_fn=nn.Tanh, net_arch=list(cfg.net_arch)),
                    tensorboard_log=str(log_dir), seed=seed, verbose=1, device="cpu",
                )
                remaining = budget
            if remaining < 0:
                raise RuntimeError(f"Checkpoint exceeds requested budget for {name}")
            if remaining > 0:
                callback = PeriodicCheckpoint(checkpoint_dir, CHECKPOINT_INTERVAL)
                model.learn(total_timesteps=remaining, reset_num_timesteps=resume_from is None,
                            callback=callback, tb_log_name="PPO")
            if model.num_timesteps != budget:
                raise RuntimeError(f"Expected {budget} steps, got {model.num_timesteps}")
            model.save(str(model_path))
            row["status"] = "completed"
            print(f"SAVED: {model_path}", flush=True)
        except BaseException:
            row["status"] = "interrupted"
            raise
        finally:
            env.close()
            write_index(rows, index_path)
    print(f"\nCompleted {len(rows)} policies. Index: {index_path}", flush=True)


if __name__ == "__main__":
    main()
