"""
This module contains the Q-network.
"""
import torch.nn.functional as F
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, n_observations, n_actions):
        """
        Initialize the DQN.

        Args:
        n_observations: input
        n_actions: output

        """
        super().__init__()
        self.input_layer = nn.Linear(n_observations, 128)
        self.hidden_layer = nn.Linear(128, 128)
        self.output_layer = nn.Linear(128, n_actions)

    def forward(self, X):
        X = F.relu(self.input_layer(X))
        X = F.relu(self.hidden_layer(X))
        return self.output_layer(X)
