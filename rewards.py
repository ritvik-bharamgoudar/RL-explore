
from dataclasses import dataclass


@dataclass #Class for reward configuration. Alpha and Beta are hyperparameters
class RewardConfig:
    reward_type: str = "area"
    alpha: float = 1.0
    beta: float = 0.1
    eta: float = 1.0
    gamma: float = 0.99


def compute_reward(prev_info, next_info, reward_cfg):
    """
    Compute the reward for one frontier-selection step.

    Parameters
    ----------
    prev_info : dict
        Diagnostics before executing the action. Diagnostics are implemented by Person X

    next_info : dict
        Diagnostics after executing the action.

    reward_cfg : RewardConfig
        Selected reward formulation and coefficients.

    Returns
    -------
    float
        Reward received by the agent.
    """

    new_cells = next_info["new_cells_discovered"]
    distance = next_info["step_distance"]

    if reward_cfg.reward_type == "area": #Area based reward
        reward = reward_cfg.alpha * new_cells

    elif reward_cfg.reward_type == "area_distance": #Area-distance based reward
        reward = (
            reward_cfg.alpha * new_cells
            - reward_cfg.beta * distance
        )

    elif reward_cfg.reward_type == "potential":

        phi_before = prev_info["frontier_potential"]
        phi_after = next_info["frontier_potential"]

        if next_info.get("terminated", False):
            phi_after = 0.0

        reward = (
            reward_cfg.alpha * new_cells
            + reward_cfg.eta * (
                reward_cfg.gamma * phi_after - phi_before
            )
        )

    else:
        raise ValueError(
            f"Unknown reward type: {reward_cfg.reward_type}"
        )

    return float(reward)
