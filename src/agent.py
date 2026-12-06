"""
This module contains the blackjack agent.
"""
from collections import defaultdict

import numpy as np


class BlackjackAgent:
    def __init__(
        self,
        game_env,
        learning_rate: float,
        epsilon_initial: float,
        epsilon_decay: float,
        epsilon_final: float,
        discount_factor: float
    ):

        """Initialize a Reinforcement Learning agent with an empty dictionary
            of state-action values (q_values), a learning rate and an epsilon.

            Args:
                learning_rate: The learning rate
                epsilon_initial: The initial epsilon value
                epsilon_decay: The decay for epsilon
                epsilon_final: The final epsilon value
                discount_factor: The discount factor for computing the Q-value
        """
        self.game_env = game_env
        self.q_values = defaultdict(
            lambda: np.zeros(game_env.action_space.n)
        )
        self.learning_rate = learning_rate
        self.epsilon = epsilon_initial
        self.epsilon_decay = epsilon_decay
        self.epsilon_final = epsilon_final
        self.discount_factor = discount_factor

        self.training_error = []

    def get_action(
        self,
        observation: tuple[int, int, bool],
        greedy: bool = False
    ) -> int:
        """
        Returns the best action with probability (1 - epsilon)
        otherwise a random action with probability
        epsilon to ensure exploration. Greedy evaluation skips
        exploration entirely.
        """
        if not greedy and np.random.random() < self.epsilon:
            return self.game_env.action_space.sample()  # exploration
        return int(np.argmax(self.q_values[observation]))  # exploitation

    def update_q(
        self, 
        observation: tuple[int, int, bool],  # player sum, dealer hand, ace?
        next_observation: tuple[int, int, bool],
        action: int,
        reward: float,
        game_finish: bool
    ):

        """
        Updates q-table by first performing bellman-equation,
        then computing TD error and finally update q-table with new value.
        """
        q_next = (not game_finish) * np.max(self.q_values[next_observation])

        # temporal difference error
        temporal_difference = reward + self.discount_factor * q_next
        td_error = temporal_difference - self.q_values[observation][action]

        # update q table
        self.q_values[observation][action] += self.learning_rate * td_error

        # used for training analytics
        self.training_error.append(td_error)

    def update_epsilon(self):
        """
        This function applies linear epsilon decay.
        """
        self.epsilon = max(
            self.epsilon_final,
            self.epsilon - self.epsilon_decay
        )
