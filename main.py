"""
This module contains the main game loop and training entrypoint.
"""

import argparse
import random
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from src.agent import BlackjackAgent
from src.blackjack import activate_env, create_game_env
from src.dqn.agent import DQNBlackJackAgent
from src.dqn.config import DQNConfig
from src.dqn.observation_encoder import CasinoObservationEncoder
from src.evaluation import evaluate
from src.plotting import plot_training

# Environment
ENV_VARIANT = "casino"

# Hyperparameters
LEARNING_RATE = 0.01
N_EPISODES = 100_000
EPSILON_INITIAL = 1.0
EPSILON_FINAL = 0.1
DISCOUNT_FACTOR = 1.0

# Evaluation
EVAL_EPISODES = 5

# Artifacts
TABULAR_PLOT_PATH = "training_metrics.png"
DQN_PLOT_PATH = "dqn_training_metrics.png"
DQN_CHECKPOINT_PATH = "dqn_model.pt"


@dataclass
class TrainingMetrics:
    """Metrics collected during one training run."""

    returns: np.ndarray
    epsilons: list[float]
    td_errors: np.ndarray
    hand_returns: list[float]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses command-line options."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate a blackjack agent.",
    )
    parser.add_argument(
        "--agent",
        choices=("tabular", "dqn"),
        default="tabular",
        help="Agent implementation to train (default: tabular)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=N_EPISODES,
        help=f"Number of training episodes (default: {N_EPISODES})",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=EVAL_EPISODES,
        help=f"Number of rendered evaluation episodes (default: {EVAL_EPISODES})",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Device for DQN training (default: auto)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for training",
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Skip rendered evaluation",
    )
    parser.add_argument(
        "--load",
        metavar="PATH",
        default=None,
        help="Load a DQN checkpoint before training",
    )
    parser.add_argument(
        "--save",
        metavar="PATH",
        default=None,
        help=f"Save the DQN checkpoint (default: {DQN_CHECKPOINT_PATH})",
    )

    args = parser.parse_args(argv)

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.eval_episodes < 0:
        parser.error("--eval-episodes cannot be negative")
    if args.agent == "tabular" and (args.load or args.save):
        parser.error("--load and --save are only supported with --agent dqn")

    return args


def seed_everything(seed: int | None) -> None:
    """Sets Python, NumPy, and PyTorch random seeds."""
    if seed is None:
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_agent(
    args: argparse.Namespace,
    game_env,
) -> BlackjackAgent | DQNBlackJackAgent:
    """Creates the selected agent."""
    if args.agent == "tabular":
        epsilon_decay = EPSILON_INITIAL / max(args.episodes / 2, 1)
        return BlackjackAgent(
            game_env=game_env,
            learning_rate=LEARNING_RATE,
            epsilon_initial=EPSILON_INITIAL,
            epsilon_decay=epsilon_decay,
            epsilon_final=EPSILON_FINAL,
            discount_factor=DISCOUNT_FACTOR,
        )

    encoder = CasinoObservationEncoder.from_env(game_env)
    agent = DQNBlackJackAgent(
        game_env=game_env,
        encoder=encoder,
        config=DQNConfig(),
        device=args.device,
    )
    if args.load is not None:
        agent.load(args.load)
    return agent


def train_agent(
    agent: BlackjackAgent | DQNBlackJackAgent,
    game_env,
    n_episodes: int,
    *,
    seed: int | None = None,
    progress: bool = True,
) -> TrainingMetrics:
    """Trains either agent using the shared masked training loop."""
    stats_env = gym.wrappers.RecordEpisodeStatistics(
        game_env,
        buffer_length=n_episodes,
    )
    epsilons: list[float] = []
    hand_returns: list[float] = []
    env_steps = 0

    try:
        for episode in tqdm(
            range(n_episodes),
            disable=not progress,
            desc="Training",
        ):
            reset_seed = seed if episode == 0 else None
            observation, info = activate_env(stats_env, seed=reset_seed)
            action_mask = info.get("action_mask")
            game_finish = False

            while not game_finish:
                action = agent.get_action(
                    observation,
                    action_mask=action_mask,
                )
                next_observation, reward, terminated, truncated, info = (
                    stats_env.step(action)
                )
                next_action_mask = info.get("action_mask")

                if isinstance(agent, DQNBlackJackAgent):
                    agent.remember(
                        observation,
                        action,
                        next_observation,
                        reward,
                        terminated,
                        next_action_mask,
                    )
                    env_steps += 1
                    if env_steps % agent.config.train_frequency == 0:
                        agent.train_step()
                else:
                    agent.update_q(
                        observation,
                        next_observation,
                        action,
                        reward,
                        terminated,
                        next_action_mask=next_action_mask,
                    )

                observation = next_observation
                action_mask = next_action_mask
                game_finish = terminated or truncated

            hand_results = info.get("hand_results", [])
            hand_returns.extend(result["reward"] for result in hand_results)

            agent.update_epsilon()
            epsilons.append(agent.epsilon)
    finally:
        stats_env.close()

    returns = np.array(stats_env.return_queue).flatten()
    td_errors = np.array(agent.training_error)

    return TrainingMetrics(
        returns=returns,
        epsilons=epsilons,
        td_errors=td_errors,
        hand_returns=hand_returns,
    )


def main(argv: list[str] | None = None) -> None:
    """
    Trains the selected agent, plots the training metrics, saves a DQN
    checkpoint, and shows the learned policy.
    """
    args = parse_args(argv)
    seed_everything(args.seed)

    game_env = create_game_env(env_variant=ENV_VARIANT)
    try:
        agent = build_agent(args, game_env)
        metrics = train_agent(
            agent,
            game_env,
            args.episodes,
            seed=args.seed,
        )
    except Exception:
        game_env.close()
        raise

    if isinstance(agent, DQNBlackJackAgent):
        agent.save(args.save or DQN_CHECKPOINT_PATH)
        plot_path = DQN_PLOT_PATH
    else:
        plot_path = TABULAR_PLOT_PATH

    plot_training(
        metrics.returns,
        metrics.epsilons,
        metrics.td_errors,
        hand_returns=metrics.hand_returns or None,
        plot_path=plot_path,
    )

    if not args.no_render:
        evaluate(agent, args.eval_episodes, env_variant=ENV_VARIANT)


if __name__ == "__main__":
    main()
