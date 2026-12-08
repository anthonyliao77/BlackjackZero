"""
This module contains the main game loop.
"""

import gymnasium as gym
import numpy as np
from tqdm import tqdm

from src.agent import BlackjackAgent
from src.blackjack import activate_env, create_game_env
from src.evaluation import evaluate
from src.plotting import plot_training

# Environment
ENV_VARIANT = "casino"

# Hyperparameters
LEARNING_RATE = 0.01
N_EPISODES = 100_000
EPSILON_INITIAL = 1.0
EPSILON_DECAY = EPSILON_INITIAL / (N_EPISODES / 2)  # reduce the exploration over time
EPSILON_FINAL = 0.1
DISCOUNT_FACTOR = 1.0

# Evaluation
EVAL_EPISODES = 5


def main() -> None:
    """
    Trains the agent, plots the training metrics, and shows the learned policy.
    """
    game_env = create_game_env(env_variant=ENV_VARIANT)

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
    hand_returns = []

    for _ in tqdm(range(N_EPISODES)):
        observation, info = activate_env(game_env)
        action_mask = info.get("action_mask")
        game_finish = False

        while not game_finish:
            action = agent.get_action(observation, action_mask=action_mask)
            next_observation, reward, game_terminated, truncated, info = game_env.step(action)
            next_action_mask = info.get("action_mask")

            agent.update_q(
                observation,
                next_observation,
                action,
                reward,
                game_terminated,
                next_action_mask=next_action_mask
            )

            observation = next_observation
            action_mask = next_action_mask
            game_finish = game_terminated or truncated

        hand_results = info.get("hand_results", [])
        hand_returns.extend(result["reward"] for result in hand_results)

        agent.update_epsilon()
        epsilons.append(agent.epsilon)

    returns = np.array(game_env.return_queue).flatten()
    td_errors = np.array(agent.training_error)
    game_env.close()

    plot_training(
        returns,
        epsilons,
        td_errors,
        hand_returns=hand_returns or None
    )
    evaluate(agent, EVAL_EPISODES, env_variant=ENV_VARIANT)


if __name__ == "__main__":
    main()
