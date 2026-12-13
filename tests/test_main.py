"""Tests for the CLI and shared training loop."""

import io
import unittest
from contextlib import redirect_stderr

import numpy as np

import main
from src.agent import BlackjackAgent
from src.casino_blackjack import CasinoBlackjackEnv
from src.dqn.agent import DQNBlackJackAgent
from src.dqn.config import DQNConfig
from src.dqn.observation_encoder import CasinoObservationEncoder


class MainCliTest(unittest.TestCase):
    def test_defaults_to_tabular_training(self) -> None:
        args = main.parse_args([])

        self.assertEqual(args.agent, "tabular")
        self.assertEqual(args.episodes, main.N_EPISODES)
        self.assertEqual(args.eval_episodes, main.EVAL_EPISODES)
        self.assertEqual(args.device, "auto")
        self.assertIsNone(args.seed)
        self.assertFalse(args.no_render)
        self.assertIsNone(args.load)
        self.assertIsNone(args.save)

    def test_accepts_dqn_checkpoint_options(self) -> None:
        args = main.parse_args(
            [
                "--agent",
                "dqn",
                "--device",
                "cpu",
                "--load",
                "old.pt",
                "--save",
                "new.pt",
            ]
        )

        self.assertEqual(args.agent, "dqn")
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.load, "old.pt")
        self.assertEqual(args.save, "new.pt")

    def test_tabular_agent_rejects_checkpoint_options(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main.parse_args(["--load", "model.pt"])

    def test_rejects_non_positive_episode_count(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main.parse_args(["--episodes", "0"])

    def test_rejects_negative_evaluation_episode_count(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main.parse_args(["--eval-episodes", "-1"])


class SharedTrainingLoopTest(unittest.TestCase):
    def test_tabular_loop_trains_and_returns_metrics(self) -> None:
        game_env = CasinoBlackjackEnv()
        agent = BlackjackAgent(
            game_env=game_env,
            learning_rate=0.01,
            epsilon_initial=0.0,
            epsilon_decay=0.0,
            epsilon_final=0.0,
            discount_factor=1.0,
        )

        metrics = main.train_agent(
            agent,
            game_env,
            n_episodes=2,
            seed=0,
            progress=False,
        )

        self.assertEqual(len(metrics.returns), 2)
        self.assertEqual(len(metrics.epsilons), 2)
        self.assertGreater(len(agent.training_error), 0)
        self.assertTrue(np.isfinite(agent.training_error).all())

    def test_dqn_loop_trains_with_action_masks(self) -> None:
        game_env = CasinoBlackjackEnv()
        encoder = CasinoObservationEncoder.from_env(game_env)
        agent = DQNBlackJackAgent(
            game_env=game_env,
            encoder=encoder,
            config=DQNConfig(
                batch_size=1,
                replay_capacity=16,
                hidden_sizes=(8, 8),
                warmup_steps=1,
                train_frequency=1,
                target_sync_interval=2,
                epsilon_initial=0.0,
                epsilon_final=0.0,
            ),
            device="cpu",
        )

        metrics = main.train_agent(
            agent,
            game_env,
            n_episodes=2,
            seed=0,
            progress=False,
        )

        self.assertEqual(len(metrics.returns), 2)
        self.assertEqual(len(metrics.epsilons), 2)
        self.assertGreater(agent.train_steps, 0)
        self.assertTrue(metrics.td_errors.size > 0)
        self.assertTrue(np.isfinite(metrics.td_errors).all())
        self.assertTrue(metrics.hand_returns)


if __name__ == "__main__":
    unittest.main()
