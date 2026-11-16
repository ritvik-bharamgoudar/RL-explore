
from sb3_contrib import MaskablePPO
from sb3_contrib.common.envs import InvalidActionEnvDiscrete
from sb3_contrib.common.maskable.utils import get_action_masks

from training_config import TrainingConfig


cfg = TrainingConfig()

# Temporary environment with 20 actions
env = InvalidActionEnvDiscrete(
    dim=20,
    n_invalid_actions=10
)

# Create model using our PPO configuration
model = MaskablePPO(
    "MlpPolicy",
    env,
    learning_rate=cfg.learning_rate,
    n_steps=cfg.n_steps,
    batch_size=cfg.batch_size,
    n_epochs=cfg.n_epochs,
    gamma=cfg.gamma,
    gae_lambda=cfg.gae_lambda,
    clip_range=cfg.clip_range,
    ent_coef=cfg.ent_coef,
    seed=cfg.seed,
    verbose=1
)

# Short test training
model.learn(total_timesteps=2048)

# Check action masking
obs, info = env.reset()

mask = get_action_masks(env)

action, _ = model.predict(
    obs,
    action_masks=mask
)

print("Action mask:", mask)
print("Selected action:", action)
print("Selected action valid:", bool(mask[int(action)]))

assert mask[int(action)], "Invalid action selected!"

env.close()
