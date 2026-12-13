"""Tests for DQN configuration and network dimensions."""

import unittest

import torch

from src.dqn.config import DQNConfig
from src.dqn.q_network import QNetwork


class DQNConfigTest(unittest.TestCase):
    def test_rejects_single_hidden_size(self) -> None:
        with self.assertRaises(ValueError):
            DQNConfig(hidden_sizes=(128,))

    def test_rejects_three_hidden_sizes(self) -> None:
        with self.assertRaises(ValueError):
            DQNConfig(hidden_sizes=(128, 128, 128))

    def test_rejects_non_positive_hidden_size(self) -> None:
        with self.assertRaises(ValueError):
            DQNConfig(hidden_sizes=(128, 0))


class QNetworkTest(unittest.TestCase):
    def test_uses_configured_hidden_sizes(self) -> None:
        network = QNetwork(
            n_observations=88,
            n_actions=4,
            hidden_sizes=(32, 16),
        )
        output = network(torch.zeros(3, 88))

        self.assertEqual(network.input_layer.in_features, 88)
        self.assertEqual(network.input_layer.out_features, 32)
        self.assertEqual(network.hidden_layer.in_features, 32)
        self.assertEqual(network.hidden_layer.out_features, 16)
        self.assertEqual(network.output_layer.in_features, 16)
        self.assertEqual(network.output_layer.out_features, 4)
        self.assertEqual(output.shape, (3, 4))
