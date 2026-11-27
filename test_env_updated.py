import numpy as np

from run_training import make_env
from rewards import RewardConfig

reward_cfg = RewardConfig(reward_type="area")
env = make_env(reward_cfg, seed=42)

try:
    obs, info = env.reset(seed=42)

    print("Observation shape:", obs.shape)
    print("Observation dtype:", obs.dtype)
    print("Expected shape:", env.observation_space.shape)

    mask = env.action_masks()
    print("Action mask shape:", mask.shape)
    print("Valid actions:", np.count_nonzero(mask))
    print("Initial coverage:", info["coverage"])

    assert env.observation_space.contains(obs)
    assert mask.shape == (env.action_space.n,)
    assert mask.dtype == np.bool_
    assert np.any(mask), "No valid frontier candidates"

    print("RESET TEST PASSED")

    print("\n--- STEP TEST ---")

    for i in range(10):

        mask = env.action_masks()
        valid_actions = np.flatnonzero(mask)

        if len(valid_actions) == 0:
            print("No valid actions remaining")
            break

        action = int(env.np_random.choice(valid_actions))

        obs, reward, terminated, truncated, info = env.step(action)

        print(
            f"Step {i+1}: "
            f"Action={action}, "
            f"Reward={reward:.2f}, "
            f"Coverage={info['coverage']:.3f}, "
            f"Distance={info['step_distance']:.2f}"
        )

        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)

        if terminated or truncated:
            print("Episode finished")
            break

    print("STEP TEST PASSED")


finally:
    env.close()


from sb3_contrib.common.maskable.utils import get_action_masks

env = make_env(reward_cfg, seed=42)

try:
    obs, info = env.reset(seed=42)

    for i in range(100):
        mask = get_action_masks(env)

        valid_actions = np.flatnonzero(mask)

        assert len(valid_actions) > 0, "No valid actions"

        action = int(env.np_random.choice(valid_actions))

        obs, reward, terminated, truncated, info = env.step(action)

        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)

        if terminated or truncated:
            obs, info = env.reset()

    print("MASKABLE ENV TEST PASSED")

finally:
    env.close()