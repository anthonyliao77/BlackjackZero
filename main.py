"""
This module contains the main game loop.
"""

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.agent import BlackjackAgent
from src.blackjack import activate_env, create_env

# Hyperparameters
LEARNING_RATE = 0.01
N_EPISODES = 100_000
EPSILON_INITIAL = 1.0
EPSILON_DECAY = EPSILON_INITIAL / (N_EPISODES / 2)  # reduce the exploration over time
EPSILON_FINAL = 0.1
DISCOUNT_FACTOR = 1.0

# Evaluation and plotting
EVAL_EPISODES = 5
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
    td_errors: np.ndarray
) -> None:
    """
    Plots the training progress and saves the figure.
    """
    reward_average = moving_average(returns, ROLLING_WINDOW)
    win_rate = moving_average((returns > 0).astype(float), ROLLING_WINDOW)
    td_error_average = moving_average(td_errors, ROLLING_WINDOW)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    axs[0, 0].plot(reward_average)
    axs[0, 0].set_title("Episode reward (moving average)")
    axs[0, 0].set_xlabel("Episode")
    axs[0, 0].set_ylabel("Reward")

    axs[0, 1].plot(win_rate)
    axs[0, 1].set_title("Win rate (moving average)")
    axs[0, 1].set_xlabel("Episode")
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
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
    plt.show()


def evaluate(agent: BlackjackAgent, n_episodes: int) -> None:
    """
    Plays greedy evaluation episodes in a rendered environment.
    """
    render_env = create_env(render_mode="human")
    results = []

    try:
        for episode in range(n_episodes):
            observation, info = activate_env(render_env)
            game_finish = False
            total_reward = 0.0

            while not game_finish:
                action = agent.get_action(observation, greedy=True)
                observation, reward, terminated, truncated, info = render_env.step(action)
                total_reward += reward
                game_finish = terminated or truncated

            results.append(total_reward)
            outcome = "win" if total_reward > 0 else "loss" if total_reward < 0 else "draw"
            print(
                f"Evaluation episode {episode + 1}/{n_episodes}: "
                f"{outcome} (reward {total_reward:+.1f})"
            )
    finally:
        render_env.close()

    wins = sum(result > 0 for result in results)
    draws = sum(result == 0 for result in results)
    losses = sum(result < 0 for result in results)
    print(
        f"Evaluation summary: {wins} wins, {draws} draws, {losses} losses "
        f"| average reward {np.mean(results):+.2f}"
    )


def main() -> None:
    """
    Trains the agent, plots the training metrics, and shows the learned policy.
    """
    game_env = create_env()

    agent = BlackjackAgent(
        game_env=game_env,
        learning_rate=LEARNING_RATE,
        epsilon_initial=EPSILON_INITIAL,
        epsilon_decay=EPSILON_DECAY,
        epsilon_final=EPSILON_FINAL,
        discount_factor=DISCOUNT_FACTOR
    )

    game_env = gym.wrappers.RecordEpisodeStatistics(
        game_env,
        buffer_length=N_EPISODES
    )

    epsilons = []

    for _ in tqdm(range(N_EPISODES)):
        observation, info = activate_env(game_env)
        game_finish = False

        while not game_finish:
            action = agent.get_action(observation)
            next_observation, reward, game_terminated, truncated, info = game_env.step(action)

            agent.update_q(
                observation,
                next_observation,
                action,
                reward,
                game_terminated
            )

            observation = next_observation
            game_finish = game_terminated or truncated

        agent.update_epsilon()
        epsilons.append(agent.epsilon)

    returns = np.array(game_env.return_queue).flatten()
    td_errors = np.array(agent.training_error)
    game_env.close()

    plot_training(returns, epsilons, td_errors)
    evaluate(agent, EVAL_EPISODES)


if __name__ == "__main__":
    main()
