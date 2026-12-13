"""
This module contains the DQN hyperparameter configuration.
"""

from dataclasses import dataclass


@dataclass
class DQNConfig:
    """Hyperparameters for the DQN agent."""

    learning_rate: float = 1e-3
    discount_factor: float = 1.0
    batch_size: int = 64
    replay_capacity: int = 100_000
    hidden_sizes: tuple[int, int] = (128, 128)

    epsilon_initial: float = 1.0
    epsilon_final: float = 0.05
    epsilon_decay_episodes: int = 50_000

    warmup_steps: int = 1_000
    train_frequency: int = 4
    target_sync_interval: int = 1_000

    gradient_clip_norm: float = 10.0
    huber_beta: float = 1.0

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be between 0 and 1")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.replay_capacity < self.batch_size:
            raise ValueError("replay_capacity must be at least batch_size")
        if len(self.hidden_sizes) != 2 or any(
            size <= 0 for size in self.hidden_sizes
        ):
            raise ValueError(
                "hidden_sizes must contain exactly two positive values"
            )
        if not 0.0 <= self.epsilon_final <= self.epsilon_initial <= 1.0:
            raise ValueError(
                "epsilon values must satisfy 0 <= epsilon_final "
                "<= epsilon_initial <= 1"
            )
        if self.epsilon_decay_episodes <= 0:
            raise ValueError("epsilon_decay_episodes must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.train_frequency <= 0:
            raise ValueError("train_frequency must be positive")
        if self.target_sync_interval <= 0:
            raise ValueError("target_sync_interval must be positive")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.huber_beta <= 0:
            raise ValueError("huber_beta must be positive")

    @property
    def epsilon_decay(self) -> float:
        """Return the per-episode epsilon decay amount."""
        return (
            self.epsilon_initial - self.epsilon_final
        ) / self.epsilon_decay_episodes
