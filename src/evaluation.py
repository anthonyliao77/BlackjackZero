"""
This module contains the evaluation loop for the blackjack agent.
"""

from typing import Protocol

import numpy as np

from src.blackjack import activate_env, create_game_env


class ActionSelectingAgent(Protocol):
    """Agent interface required for rendered evaluation."""

    def get_action(
        self,
        observation: tuple[int, ...],
        action_mask: np.ndarray | None = None,
        greedy: bool = False,
    ) -> int: ...


def evaluate(
    agent: ActionSelectingAgent,
    n_episodes: int = 5,
    env_variant: str = "casino",
) -> None:
    """
    Plays greedy evaluation episodes in a rendered environment.
    """
    render_env = create_game_env(env_variant=env_variant, render_mode="human")
    hand_results = []

    try:
        for episode in range(n_episodes):
            observation, info = activate_env(render_env)
            action_mask = info.get("action_mask")
            game_finish = False
            total_reward = 0.0

            while not game_finish:
                action = agent.get_action(
                    observation,
                    action_mask=action_mask,
                    greedy=True,
                )
                observation, reward, terminated, truncated, info = render_env.step(action)
                action_mask = info.get("action_mask")
                total_reward += reward
                game_finish = terminated or truncated

            episode_hand_results = info.get("hand_results")
            if episode_hand_results is None:
                outcome = (
                    "win"
                    if total_reward > 0
                    else "loss" if total_reward < 0 else "draw"
                )
                episode_hand_results = [
                    {"outcome": outcome, "reward": total_reward}
                ]

            hand_results.extend(episode_hand_results)
            outcomes = ", ".join(
                f"{result['outcome']} {result['reward']:+.1f}"
                for result in episode_hand_results
            )
            print(
                f"Evaluation episode {episode + 1}/{n_episodes}: "
                f"net {total_reward:+.1f} ({outcomes})"
            )
    finally:
        render_env.close()

    wins = sum(result["reward"] > 0 for result in hand_results)
    draws = sum(result["reward"] == 0 for result in hand_results)
    losses = sum(result["reward"] < 0 for result in hand_results)
    average_reward = np.mean([result["reward"] for result in hand_results])
    print(
        f"Evaluation summary: {len(hand_results)} hands | "
        f"{wins} wins, {draws} draws, {losses} losses | "
        f"average reward per hand {average_reward:+.2f}"
    )
