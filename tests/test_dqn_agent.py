"""Tests for the DQN agent."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.casino_blackjack import CasinoBlackjackEnv
from src.dqn.agent import DQNBlackJackAgent
from src.dqn.config import DQNConfig
from src.dqn.observation_encoder import CasinoObservationEncoder


def make_agent(
    *,
    batch_size: int = 4,
    warmup_steps: int = 4,
    target_sync_interval: int = 1_000,
    epsilon_initial: float = 0.0,
    epsilon_final: float = 0.0,
    epsilon_decay_episodes: int = 50_000,
) -> DQNBlackJackAgent:
    env = CasinoBlackjackEnv()
    encoder = CasinoObservationEncoder.from_env(env)
    config = DQNConfig(
        batch_size=batch_size,
        replay_capacity=32,
        hidden_sizes=(16, 16),
        warmup_steps=warmup_steps,
        target_sync_interval=target_sync_interval,
        epsilon_initial=epsilon_initial,
        epsilon_final=epsilon_final,
        epsilon_decay_episodes=epsilon_decay_episodes,
    )
    return DQNBlackJackAgent(env, encoder, config, device="cpu")


def play_episode(agent: DQNBlackJackAgent, seed: int = 0) -> None:
    observation, info = agent.game_env.reset(seed=seed)
    done = False
    while not done:
        action = agent.get_action(observation, info["action_mask"])
        next_observation, reward, terminated, truncated, info = (
            agent.game_env.step(action)
        )
        agent.remember(
            observation,
            action,
            next_observation,
            reward,
            terminated,
            info["action_mask"],
        )
        observation = next_observation
        done = terminated or truncated


class DQNBlackJackAgentActionTest(unittest.TestCase):
    def test_exploration_only_chooses_legal_actions(self) -> None:
        agent = make_agent(epsilon_initial=1.0, epsilon_final=1.0)
        observation, _ = agent.game_env.reset(seed=0)
        mask = np.array([False, True, False, True])

        actions = {
            agent.get_action(observation, action_mask=mask)
            for _ in range(100)
        }

        self.assertTrue(actions)
        self.assertTrue(actions.issubset({1, 3}))

    def test_greedy_action_uses_only_legal_action(self) -> None:
        agent = make_agent()
        observation, _ = agent.game_env.reset(seed=0)
        mask = np.array([False, False, True, False])

        self.assertEqual(
            agent.get_action(observation, action_mask=mask, greedy=True),
            2,
        )


class DQNBlackJackAgentMemoryTest(unittest.TestCase):
    def test_missing_next_mask_defaults_to_all_actions(self) -> None:
        agent = make_agent()
        observation, _ = agent.game_env.reset(seed=0)

        agent.remember(
            observation,
            action=0,
            next_observation=observation,
            reward=0.0,
            game_terminated=False,
            next_action_mask=None,
        )
        transition = agent.replay_memory.sample(1)[0]

        self.assertTrue(np.all(transition.next_action_mask))
        self.assertEqual(transition.observation, observation)
        self.assertEqual(transition.next_observation, observation)
        self.assertEqual(transition.reward, 0.0)

    def test_terminal_transition_accepts_empty_mask(self) -> None:
        agent = make_agent()
        observation, _ = agent.game_env.reset(seed=0)
        mask = np.zeros(agent.n_actions, dtype=bool)

        agent.remember(
            observation,
            action=0,
            next_observation=observation,
            reward=1.0,
            game_terminated=True,
            next_action_mask=mask,
        )
        transition = agent.replay_memory.sample(1)[0]

        self.assertFalse(transition.next_action_mask.any())

    def test_empty_nonterminal_mask_is_rejected(self) -> None:
        agent = make_agent()
        observation, _ = agent.game_env.reset(seed=0)

        with self.assertRaises(ValueError):
            agent.remember(
                observation,
                action=0,
                next_observation=observation,
                reward=0.0,
                game_terminated=False,
                next_action_mask=np.zeros(agent.n_actions, dtype=bool),
            )

    def test_invalid_mask_shape_is_rejected(self) -> None:
        agent = make_agent()
        observation, _ = agent.game_env.reset(seed=0)

        with self.assertRaises(ValueError):
            agent.remember(
                observation,
                action=0,
                next_observation=observation,
                reward=0.0,
                game_terminated=False,
                next_action_mask=np.ones(agent.n_actions - 1, dtype=bool),
            )


class DQNBlackJackAgentTrainingTest(unittest.TestCase):
    def test_train_step_updates_and_synchronizes_target(self) -> None:
        agent = make_agent(batch_size=1, warmup_steps=1, target_sync_interval=1)
        play_episode(agent)

        agent.train_step()

        self.assertEqual(agent.train_steps, 1)
        self.assertEqual(len(agent.training_error), 1)
        self.assertTrue(np.isfinite(agent.training_error[0]))
        for online, target in zip(
            agent.online_network.parameters(),
            agent.target_network.parameters(),
        ):
            self.assertTrue(torch.equal(online, target))

    def test_train_step_accepts_defaulted_next_mask(self) -> None:
        agent = make_agent(batch_size=1, warmup_steps=1)
        observation, _ = agent.game_env.reset(seed=0)

        agent.remember(
            observation,
            action=0,
            next_observation=observation,
            reward=0.0,
            game_terminated=False,
            next_action_mask=None,
        )
        agent.train_step()

        self.assertEqual(agent.train_steps, 1)
        self.assertTrue(np.isfinite(agent.training_error[0]))

    def test_epsilon_decay_stops_at_final_value(self) -> None:
        agent = make_agent(
            epsilon_initial=1.0,
            epsilon_final=0.0,
            epsilon_decay_episodes=4,
        )

        agent.update_epsilon()
        self.assertAlmostEqual(agent.epsilon, 0.75)
        agent.update_epsilon()
        agent.update_epsilon()
        agent.update_epsilon()
        agent.update_epsilon()
        self.assertEqual(agent.epsilon, 0.0)

    def test_save_and_load_restore_online_and_target_networks(self) -> None:
        agent = make_agent()
        expected = {
            name: value.clone()
            for name, value in agent.online_network.state_dict().items()
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dqn.pt"
            agent.save(str(path))

            with torch.no_grad():
                for parameter in agent.online_network.parameters():
                    parameter.add_(1.0)

            agent.load(str(path))

        for name, value in agent.online_network.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]))
        for name, value in agent.target_network.state_dict().items():
            self.assertTrue(torch.equal(value, expected[name]))
