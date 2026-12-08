"""Tests for the action-masked Q-learning agent."""

from types import SimpleNamespace
import unittest

import numpy as np
from gymnasium import spaces

from src.agent import BlackjackAgent


def make_agent(action_count: int = 4, epsilon: float = 0.0) -> BlackjackAgent:
    game_env = SimpleNamespace(action_space=spaces.Discrete(action_count))
    return BlackjackAgent(
        game_env=game_env,
        learning_rate=0.1,
        epsilon_initial=epsilon,
        epsilon_decay=0.0,
        epsilon_final=epsilon,
        discount_factor=1.0,
    )


class BlackjackAgentTest(unittest.TestCase):
    def test_exploration_only_chooses_legal_actions(self) -> None:
        agent = make_agent(epsilon=1.0)
        mask = np.array([False, True, False, True])

        actions = {agent.get_action((1, 2, 3), action_mask=mask) for _ in range(200)}

        self.assertEqual(actions, {1, 3})

    def test_greedy_action_ignores_illegal_high_value_actions(self) -> None:
        agent = make_agent()
        observation = (1, 2, 3)
        agent.q_values[observation] = np.array([100.0, 1.0, 2.0, 3.0])
        mask = np.array([False, False, True, False])

        self.assertEqual(agent.get_action(observation, action_mask=mask, greedy=True), 2)

    def test_greedy_action_without_mask_uses_all_actions(self) -> None:
        agent = make_agent(action_count=3)
        observation = (1, 2, 3)
        agent.q_values[observation] = np.array([0.0, 5.0, 1.0])

        self.assertEqual(agent.get_action(observation, greedy=True), 1)

    def test_update_q_masks_bootstrap_actions(self) -> None:
        agent = make_agent()
        observation = (1, 2, 3)
        next_observation = (4, 5, 6)
        agent.q_values[next_observation] = np.array([100.0, 5.0, 0.0, 0.0])
        mask = np.array([False, True, False, False])

        agent.update_q(
            observation,
            next_observation,
            action=0,
            reward=0.0,
            game_finish=False,
            next_action_mask=mask,
        )

        self.assertAlmostEqual(agent.q_values[observation][0], 0.5)
        self.assertAlmostEqual(agent.training_error[-1], 5.0)

    def test_terminal_update_ignores_empty_next_mask(self) -> None:
        agent = make_agent()
        observation = (1, 2, 3)
        next_observation = (4, 5, 6)
        agent.q_values[next_observation] = np.array([100.0, 5.0, 0.0, 0.0])
        mask = np.zeros(4, dtype=bool)

        agent.update_q(
            observation,
            next_observation,
            action=0,
            reward=1.0,
            game_finish=True,
            next_action_mask=mask,
        )

        self.assertTrue(np.isfinite(agent.training_error[-1]))
        self.assertAlmostEqual(agent.q_values[observation][0], 0.1)
        self.assertAlmostEqual(agent.training_error[-1], 1.0)

    def test_get_action_raises_when_no_actions_are_legal(self) -> None:
        agent = make_agent()

        with self.assertRaises(ValueError):
            agent.get_action(
                (1, 2, 3),
                action_mask=np.zeros(4, dtype=bool),
            )

    def test_update_q_raises_for_empty_nonterminal_mask(self) -> None:
        agent = make_agent()

        with self.assertRaises(ValueError):
            agent.update_q(
                (1, 2, 3),
                (4, 5, 6),
                action=0,
                reward=0.0,
                game_finish=False,
                next_action_mask=np.zeros(4, dtype=bool),
            )

    def test_action_mask_shape_is_validated(self) -> None:
        agent = make_agent()

        with self.assertRaises(ValueError):
            agent.get_action((1, 2, 3), action_mask=np.ones(3, dtype=bool))


if __name__ == "__main__":
    unittest.main()
