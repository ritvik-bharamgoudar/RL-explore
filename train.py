
from pathlib import Path
from dataclasses import asdict
import json

import torch.nn as nn
from sb3_contrib import MaskablePPO
from stable_baselines3.common.monitor import Monitor

from training_config import TrainingConfig

def train(
    env_factory,
    reward_cfg,
    seed=42,
    timesteps=None,
    training_cfg=None,
    run_name=None,
):


#def train(env_factory, reward_cfg, seed=42, timesteps=None):
    """
    Train one Maskable PPO model for one reward variant.

    env_factory(reward_cfg, seed) must return a Gymnasium
    environment with a native action_masks() method.
    """

    #cfg = TrainingConfig()
    cfg=training_cfg if training_cfg is not None else TrainingConfig()

    if timesteps is None:
        timesteps = cfg.total_timesteps

    # Separate output for each reward variant and seed
    #run_name = f"{reward_cfg.reward_type}_seed{seed}"
#     run_name = (
#     f"{reward_cfg.reward_type}"
#     f"_a{reward_cfg.alpha}"
#     f"_b{reward_cfg.beta}"
#     f"_eta{reward_cfg.eta}"
#     f"_seed{seed}"
# )

    if run_name is None:
        run_name = (
            f"{reward_cfg.reward_type}"
            f"_a{reward_cfg.alpha}"
            f"_b{reward_cfg.beta}"
            f"_eta{reward_cfg.eta}"
            f"_seed{seed}"
        )

    model_dir = Path(cfg.model_dir) / run_name
    log_dir = Path(cfg.log_dir) / run_name

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    # Create environment
    env = env_factory(reward_cfg, seed)
    env = Monitor(env, filename=str(log_dir / "monitor.csv"))

    # Define policy and value neural networks
    policy_kwargs = dict(
        activation_fn=nn.Tanh,
        net_arch=list(cfg.net_arch)
    )

    # Initialize Maskable PPO
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=cfg.learning_rate,
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        ent_coef=cfg.ent_coef,
        vf_coef=cfg.vf_coef,
        max_grad_norm=cfg.max_grad_norm,
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(log_dir),
        seed=seed,
        verbose=1,
        device="cpu"
    )

    try:
        print(f"Training: {run_name}")

        model.learn(
            total_timesteps=timesteps,
            tb_log_name="PPO"
        )

        # Save trained model
        model_path = model_dir / "final_model.zip"
        model.save(str(model_path))

        # Save experiment configuration
        manifest = {
            "reward": asdict(reward_cfg),
            "training": asdict(cfg),
            "seed": seed,
            "requested_timesteps": timesteps
        }

        with open(model_dir / "config.json", "w") as f:
            json.dump(manifest, f, indent=4)

        print(f"Model saved: {model_path}")

        return str(model_path)

    finally:
        env.close()


def load_policy(model_path):
    """Load a previously trained Maskable PPO policy."""
    return MaskablePPO.load(model_path, device="cpu")


def predict_action(policy, observation, action_mask):
    """Select a valid frontier action."""
    action, _ = policy.predict(
        observation,
        action_masks=action_mask,
        deterministic=True
    )
    return int(action)
