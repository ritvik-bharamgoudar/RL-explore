
from run_training import make_env
from train import train
from rewards import RewardConfig

# Reward configurations to compare
reward_configs = [
    RewardConfig(
        reward_type="area",
        alpha=0.02,
    ),

    RewardConfig(
        reward_type="area_distance",
        alpha=0.02,
        beta=0.002,
    ),

    RewardConfig(
        reward_type="area_distance",
        alpha=0.02,
        beta=0.005,
    ),

    RewardConfig(
        reward_type="area_distance",
        alpha=0.02,
        beta=0.010,
    ),

    RewardConfig(
        reward_type="potential",
        alpha=0.02,
        eta=0.5,
        gamma=0.99,
    ),

    RewardConfig(
        reward_type="potential",
        alpha=0.02,
        eta=1.0,
        gamma=0.99,
    ),

    RewardConfig(
        reward_type="potential",
        alpha=0.02,
        eta=2.0,
        gamma=0.99,
    ),
]

# Initial screening budget
TIMESTEPS = 10_240
SEED = 42


if __name__ == "__main__":

    for i, reward_cfg in enumerate(reward_configs, start=1):

        print(
            f"\nTraining configuration "
            f"{i}/{len(reward_configs)}"
        )

        print(reward_cfg)

        model_path = train(
            env_factory=make_env,
            reward_cfg=reward_cfg,
            seed=SEED,
            timesteps=TIMESTEPS,
        )

        print(f"Saved model: {model_path}")

    print("\nAll reward experiments completed!")
