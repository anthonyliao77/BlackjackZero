"""Integration tests for environment factories and masked training."""

import unittest

import gymnasium as gym
import numpy as np

from src.agent import BlackjackAgent
from src.blackjack import create_game_env
from src.casino_blackjack import CasinoBlackjackEnv, CasinoRules


class EnvironmentFactoryTest(unittest.TestCase):
    def test_casino_variant_has_four_actions(self) -> None:
        env = create_game_env(env_variant="casino")
        try:
            self.assertEqual(env.action_space.n, 4)
        finally:
            env.close()

    def test_classic_variant_has_two_actions(self) -> None:
        env = create_game_env(env_variant="classic")
        try:
            self.assertEqual(env.action_space.n, 2)
        finally:
            env.close()

    def test_unknown_variant_raises(self) -> None:
        with self.assertRaises(ValueError):
            create_game_env(env_variant="unknown")

    def test_classic_variant_rejects_casino_rules(self) -> None:
        with self.assertRaises(ValueError):
            create_game_env(
                env_variant="classic",
                rules=CasinoRules(),
            )


class MaskedTrainingIntegrationTest(unittest.TestCase):
    def test_record_episode_statistics_preserves_casino_info(self) -> None:
        card_iterator = iter([10, 10, 8, 8])
        env = CasinoBlackjackEnv(card_source=lambda: next(card_iterator))
        env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=1)

        try:
            _, info = env.reset(seed=0)
            self.assertIn("action_mask", info)

            _, _, terminated, _, info = env.step(0)

            self.assertTrue(terminated)
            self.assertIn("action_mask", info)
            self.assertIn("hand_results", info)
            self.assertIn("episode", info)
        finally:
            env.close()

    def test_masked_training_episode_updates_finite_q_values(self) -> None:
        card_iterator = iter([10, 10, 8, 8])
        env = CasinoBlackjackEnv(card_source=lambda: next(card_iterator))
        agent = BlackjackAgent(
            game_env=env,
            learning_rate=0.01,
            epsilon_initial=0.0,
            epsilon_decay=0.0,
            epsilon_final=0.0,
            discount_factor=1.0,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=1)

        try:
            observation, info = env.reset(seed=0)
            action_mask = info["action_mask"]
            game_finish = False

            while not game_finish:
                action = agent.get_action(observation, action_mask=action_mask)
                next_observation, reward, terminated, truncated, info = env.step(action)
                next_action_mask = info.get("action_mask")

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

            self.assertTrue(np.isfinite(agent.training_error[-1]))
            self.assertEqual(len(agent.q_values[observation]), 4)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
