
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    # PPO hyperparameters
    learning_rate: float = 3e-4
    n_steps: int = 1024
    batch_size: int = 64
    n_epochs: int = 10

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2

    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Neural network
    net_arch: tuple = (64, 64) #Multilayer perceptron

    # Training budget (initial development run)
    total_timesteps: int = 20_000
    seed: int = 42

    # Logging and checkpointing
    log_dir: str = "logs"
    model_dir: str = "models"
