from indoor_env.env_updated import IndoorEnv
from rewards import RewardConfig
from train import train


def make_env(reward_cfg, seed):
    return IndoorEnv(
        size=(100, 100),
        default_connection="mixed",
        max_steps=1000,
        reward_cfg=reward_cfg,
    )


if __name__ == "__main__":

    reward_cfg = RewardConfig(
        reward_type="area",
        alpha=1.0,
        beta=0.1,
    )

    train(
        env_factory=make_env,
        reward_cfg=reward_cfg,
        seed=42,
        timesteps=2_000,
    )