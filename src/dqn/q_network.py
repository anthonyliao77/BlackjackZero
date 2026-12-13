"""
This module contains the Q-network.
"""
import torch.nn.functional as F
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, n_observations, n_actions, hidden_sizes=(128, 128)):
        """
        Initialize the DQN.

        Args:
        n_observations: input
        n_actions: output
        hidden_sizes: sizes of the two hidden layers

        """
        super().__init__()
        input_size, hidden_size = hidden_sizes
        self.input_layer = nn.Linear(n_observations, input_size)
        self.hidden_layer = nn.Linear(input_size, hidden_size)
        self.output_layer = nn.Linear(hidden_size, n_actions)

    def forward(self, x):
        x = F.relu(self.input_layer(x))
        x = F.relu(self.hidden_layer(x))
        return self.output_layer(x)
