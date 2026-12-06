"""
This module contains the evaluation loop for the blackjack agent.
"""

import numpy as np

from src.agent import BlackjackAgent
from src.blackjack import activate_env, create_env


def evaluate(agent: BlackjackAgent, n_episodes: int = 5) -> None:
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
