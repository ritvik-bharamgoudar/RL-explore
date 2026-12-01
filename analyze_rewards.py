
import numpy as np

from run_training import make_env
from rewards import RewardConfig

reward_cfg = RewardConfig(
    reward_type="potential",
    alpha=0.02,
    beta=0.002,
    eta=1.0,
    gamma=0.99
)

alpha = reward_cfg.alpha
beta = reward_cfg.beta
eta = reward_cfg.eta
gamma = reward_cfg.gamma

env = make_env(reward_cfg, seed=42)

new_cells = []
distances = []
potential_changes = []
discounted_potential_changes = []
actual_rewards = []

try:
    # Five reproducible test episodes
    for seed in range(5):
        obs, info = env.reset(seed=seed)

        for step in range(200):
            valid_actions = np.flatnonzero(
                env.action_masks()
            )

            if len(valid_actions) == 0:
                break

            # Random valid frontier selection
            action = int(
                env.np_random.choice(valid_actions)
            )

            phi_before = info["frontier_potential"]

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            phi_after = info["frontier_potential"]

            # Terminal states have zero potential
            if terminated:
                phi_after = 0.0

            new_cells.append(
                info["new_cells_discovered"]
            )

            distances.append(
                info["step_distance"]
            )

            potential_changes.append(
                phi_after - phi_before
            )

            discounted_potential_changes.append(
                gamma * phi_after - phi_before
            )

            actual_rewards.append(reward)

            if terminated or truncated:
                break

finally:
    env.close()


def show_stats(name, values):
    values = np.asarray(values, dtype=float)

    print(f"\n{name}")
    print(f"  Mean:   {np.mean(values):.4f}")
    print(f"  Median: {np.median(values):.4f}")
    print(f"  Std:    {np.std(values):.4f}")
    print(f"  Min:    {np.min(values):.4f}")
    print(f"  Max:    {np.max(values):.4f}")


# Convert collected data to arrays
new_cells = np.asarray(new_cells)
distances = np.asarray(distances)
potential_changes = np.asarray(potential_changes)
discounted_potential_changes = np.asarray(
    discounted_potential_changes
)
actual_rewards = np.asarray(actual_rewards)

# Reward contributions
area_contribution = alpha * new_cells
distance_penalty = -beta * distances

potential_contribution = (
    eta * discounted_potential_changes
)

# The three reward formulations
area_reward = area_contribution

area_distance_reward = (
    area_contribution + distance_penalty
)

potential_reward = (
    area_contribution + potential_contribution
)


# Raw measurements
show_stats("New cells discovered", new_cells)
show_stats("Distance traveled", distances)
show_stats("Potential change (undiscounted)", potential_changes)

# Individual reward contributions
show_stats("Area contribution", area_contribution)
show_stats("Distance penalty", distance_penalty)
show_stats("Discounted potential change", discounted_potential_changes)
show_stats("Potential contribution (eta applied)", potential_contribution)

# Compare all reward formulations
print("\n--- REWARD COMPARISON ---")

show_stats("Area reward", area_reward)
show_stats("Area-distance reward", area_distance_reward)
show_stats("Potential reward", potential_reward)

# Check that the implemented reward matches our calculation
print("\n--- REWARD VERIFICATION ---")

max_difference = np.max(
    np.abs(actual_rewards - potential_reward)
)

print(f"Max difference: {max_difference:.10f}")

assert np.allclose(
    actual_rewards, potential_reward, atol=1e-6
), "Potential reward does not match rewards.py!"

print("REWARD VERIFICATION PASSED")

print("\nTotal decisions:", len(new_cells))
