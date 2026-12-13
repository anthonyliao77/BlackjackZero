"""
This module contains the DQN agent.
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.dqn.config import DQNConfig
from src.dqn.observation_encoder import CasinoObservationEncoder
from src.dqn.q_network import QNetwork
from src.dqn.replay_memory import ReplayMemory


class DQNBlackJackAgent():

    def __init__(
        self,
        game_env,
        encoder: CasinoObservationEncoder,
        config: DQNConfig,
        device: str | None = None
    ) -> None:

        self.game_env = game_env
        self.config = config
        self.encoder = encoder
        self.epsilon = config.epsilon_initial
        if device is None or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.n_actions = game_env.action_space.n
        self.online_network = QNetwork(
            encoder.output_dim,
            self.n_actions,
            hidden_sizes=self.config.hidden_sizes,
        ).to(self.device)
        self.target_network = QNetwork(
            encoder.output_dim,
            self.n_actions,
            hidden_sizes=self.config.hidden_sizes,
        ).to(self.device)

        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()
        for parameter in self.target_network.parameters():
            parameter.requires_grad = False

        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(),
            lr=self.config.learning_rate
        )

        self.replay_memory = ReplayMemory(self.config.replay_capacity)

        self.train_steps = 0
        self.training_error = []


    def get_action(
        self,
        observation: tuple[int, ...],
        action_mask: np.ndarray | None = None,
        greedy: bool = False
    ) -> int:
        action_mask = self._normalize_action_mask(action_mask)
        legal_actions = np.flatnonzero(action_mask)

        if not greedy and np.random.random() < self.epsilon:
            return int(np.random.choice(legal_actions))

        encoded = self.encoder.encode(observation).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_network(encoded).squeeze(0)
            legal_mask = torch.as_tensor(action_mask, device=self.device)
            q_values = q_values.masked_fill(~legal_mask, -torch.inf)

        return int(q_values.argmax().item())

    def remember(
        self,
        observation: tuple[int, ...],
        action: int,
        next_observation: tuple[int, ...],
        reward: float,
        game_terminated: bool,
        next_action_mask: np.ndarray | None = None,
    ) -> None:
        """
        Pushes the transition to memory.

        A missing next-action mask means all actions are legal. Terminal
        transitions may store an empty mask because they do not bootstrap.
        """
        next_action_mask = self._normalize_next_action_mask(
            next_action_mask,
            game_terminated,
        )
        self.replay_memory.push(
            observation,
            action,
            next_observation,
            reward,
            game_terminated,
            next_action_mask
        )

    def train_step(self) -> None:
        """Performs one DQN optimization step using a replay batch.

        Samples transitions from replay memory, encodes the current and next
        observations, and computes Bellman targets from the target network.
        Illegal next actions are masked out, and terminal transitions do not
        bootstrap. The online network is updated with Huber loss.

        Training is skipped until the replay buffer contains at least
        ``max(config.batch_size, config.warmup_steps)`` transitions. The target
        network is synchronized every ``config.target_sync_interval`` updates.
        """
        minimum_size = max(
            self.config.batch_size,
            self.config.warmup_steps,
        )
        if len(self.replay_memory) < minimum_size:
            return

        transitions = self.replay_memory.sample(self.config.batch_size)

        observation = [transition.observation for transition in transitions]
        next_observation = [transition.next_observation for transition in transitions]

        state = self.encoder.encode_batch(observation).to(self.device)
        next_state = self.encoder.encode_batch(next_observation).to(self.device)

        action = torch.as_tensor(
            [transition.action for transition in transitions],
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)
        reward = torch.as_tensor(
            [transition.reward for transition in transitions],
            dtype=torch.float32,
            device=self.device
        )
        game_terminated = torch.as_tensor(
            [transition.game_terminated for transition in transitions],
            dtype=torch.bool,
            device=self.device
        )
        next_action_mask = torch.as_tensor(
            np.asarray(
                [transition.next_action_mask for transition in transitions],
                dtype=bool,
            ),
            dtype=torch.bool,
            device=self.device,
        )

        curr_q = self.online_network(state).gather(1, action).squeeze(1)

        with torch.no_grad():
            next_q = self.target_network(next_state)
            next_q = next_q.masked_fill(~next_action_mask, -torch.inf)
            next_max = next_q.max(dim=1).values

            bootstrap = reward + self.config.discount_factor * next_max
            target = torch.where(game_terminated, reward, bootstrap)

        loss = F.smooth_l1_loss(
            curr_q,
            target,
            beta=self.config.huber_beta,
        )

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.online_network.parameters(),
            self.config.gradient_clip_norm,
        )
        self.optimizer.step()

        temporal_difference = target - curr_q
        self.training_error.append(
            temporal_difference.detach().abs().mean().item()
        )

        self.train_steps += 1
        if self.train_steps % self.config.target_sync_interval == 0:
            self.target_network.load_state_dict(
                self.online_network.state_dict()
            )

    def _normalize_action_mask(self, action_mask: np.ndarray | None) -> np.ndarray:
        """Returns a boolean mask covering every action in the action space."""
        if action_mask is None:
            return np.ones(self.n_actions, dtype=bool)

        action_mask = np.asarray(action_mask, dtype=bool)
        if action_mask.shape != (self.n_actions,):
            raise ValueError(
                f"Expected action mask of shape ({self.n_actions},), "
                f"got {action_mask.shape}"
            )
        if not action_mask.any():
            raise ValueError("No legal actions are available")
        return action_mask

    def _normalize_next_action_mask(
        self,
        action_mask: np.ndarray | None,
        game_terminated: bool,
    ) -> np.ndarray:
        """Returns a valid mask for the next state.

        Missing masks default to every action being legal. Empty masks are
        only valid for terminal transitions, which ignore bootstrapping.
        """
        if action_mask is None:
            return np.ones(self.n_actions, dtype=bool)

        action_mask = np.asarray(action_mask, dtype=bool)
        if action_mask.shape != (self.n_actions,):
            raise ValueError(
                f"Expected action mask of shape ({self.n_actions},), "
                f"got {action_mask.shape}"
            )
        if not game_terminated and not action_mask.any():
            raise ValueError(
                "No legal next actions are available for a non-terminal state"
            )
        return action_mask

    def update_epsilon(self) -> None:
        """Linear epsilon decay"""
        self.epsilon = max(
            self.config.epsilon_final,
            self.epsilon - self.config.epsilon_decay,
        )

    def save(self, path: str):
        """Saves the q network weights to path."""
        torch.save(self.online_network.state_dict(), path)

    def load(self, path: str):
        """Loads the q network weights from path."""
        state_dict = torch.load(
            path,
            map_location=self.device,
            weights_only=True,
        )
        self.online_network.load_state_dict(state_dict)
        self.target_network.load_state_dict(state_dict)
