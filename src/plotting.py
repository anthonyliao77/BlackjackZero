"""
This module contains the training visualization helpers.
"""

import matplotlib.pyplot as plt
import numpy as np

ROLLING_WINDOW = 500
PLOT_PATH = "training_metrics.png"


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """
    Returns the moving average of a sequence.
    """
    if len(values) == 0:
        return values

    window = min(window, len(values))
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_training(
    returns: np.ndarray,
    epsilons: list[float],
    td_errors: np.ndarray,
    hand_returns: list[float] | None = None,
    window: int = ROLLING_WINDOW,
    plot_path: str = PLOT_PATH
) -> None:
    """
    Plots the training progress and saves the figure.
    """
    reward_average = moving_average(returns, window)

    if hand_returns:
        hand_rewards = np.asarray(hand_returns)
        win_rate = moving_average((hand_rewards > 0).astype(float), window)
        win_rate_title = "Hand win rate (moving average)"
        win_rate_xlabel = "Hand"
    else:
        win_rate = moving_average((returns > 0).astype(float), window)
        win_rate_title = "Win rate (moving average)"
        win_rate_xlabel = "Episode"

    td_error_average = moving_average(td_errors, window)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    axs[0, 0].plot(reward_average)
    axs[0, 0].set_title("Episode reward (moving average)")
    axs[0, 0].set_xlabel("Episode")
    axs[0, 0].set_ylabel("Reward")

    axs[0, 1].plot(win_rate)
    axs[0, 1].set_title(win_rate_title)
    axs[0, 1].set_xlabel(win_rate_xlabel)
    axs[0, 1].set_ylabel("Win rate")

    axs[1, 0].plot(epsilons)
    axs[1, 0].set_title("Epsilon decay")
    axs[1, 0].set_xlabel("Episode")
    axs[1, 0].set_ylabel("Epsilon")

    axs[1, 1].plot(td_error_average)
    axs[1, 1].set_title("TD error (moving average)")
    axs[1, 1].set_xlabel("Training step")
    axs[1, 1].set_ylabel("TD error")

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.show()
