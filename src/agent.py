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
        observation: tuple[int, ...],
        action_mask: np.ndarray | None = None,
        greedy: bool = False
    ) -> int:
        """
        Returns a legal action using epsilon-greedy selection. When an action
        mask is provided, both exploration and exploitation only consider legal
        actions. Greedy evaluation skips exploration entirely.
        """
        action_mask = self._normalize_action_mask(action_mask)
        legal_actions = np.flatnonzero(action_mask)

        if len(legal_actions) == 0:
            raise ValueError("No legal actions are available for this observation")

        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.choice(legal_actions))

        q_values = self.q_values[observation]
        return int(legal_actions[np.argmax(q_values[legal_actions])])

    def update_q(
        self,
        observation: tuple[int, ...],
        next_observation: tuple[int, ...],
        action: int,
        reward: float,
        game_finish: bool,
        next_action_mask: np.ndarray | None = None
    ):

        """
        Updates q-table by first performing bellman-equation,
        then computing TD error and finally update q-table with new value.
        Illegal next actions are excluded from the bootstrap target.
        """
        q_next = 0.0
        if not game_finish:
            next_q_values = self.q_values[next_observation]
            next_action_mask = self._normalize_action_mask(next_action_mask)
            legal_actions = np.flatnonzero(next_action_mask)

            if len(legal_actions) == 0:
                raise ValueError(
                    "No legal next actions are available for a non-terminal state"
                )

            q_next = float(np.max(next_q_values[legal_actions]))

        # temporal difference error
        temporal_difference = reward + self.discount_factor * q_next
        td_error = temporal_difference - self.q_values[observation][action]

        # update q table
        self.q_values[observation][action] += self.learning_rate * td_error

        # used for training analytics
        self.training_error.append(td_error)

    def _normalize_action_mask(self, action_mask: np.ndarray | None) -> np.ndarray:
        """
        Returns a boolean mask covering every action in the action space.
        """
        if action_mask is None:
            return np.ones(self.game_env.action_space.n, dtype=bool)

        action_mask = np.asarray(action_mask, dtype=bool)
        if action_mask.shape != (self.game_env.action_space.n,):
            raise ValueError(
                f"Expected action mask of shape ({self.game_env.action_space.n},), "
                f"got {action_mask.shape}"
            )
        return action_mask

    def update_epsilon(self):
        """
        This function applies linear epsilon decay.
        """
        self.epsilon = max(
            self.epsilon_final,
            self.epsilon - self.epsilon_decay
        )
