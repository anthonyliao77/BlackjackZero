"""
This module converts casino blackjack observations into neural-network inputs.
"""

import operator
from collections.abc import Iterable

import torch

Observation = tuple[int, ...]


class CasinoObservationEncoder:
    """Encodes casino observations as fixed-size one-hot feature vectors."""

    DEALER_DIM = 10
    HAND_TOTAL_DIM = 32
    HAND_FLAG_DIM = 3
    HAND_DIM = HAND_TOTAL_DIM + HAND_FLAG_DIM

    def __init__(self, max_hands: int = 2) -> None:
        if max_hands < 1:
            raise ValueError("max_hands must be at least 1")

        self.max_hands = max_hands
        self._observation_length = 3 + 4 * max_hands + 2
        self._active_index_dim = max_hands + 1
        self._hand_count_dim = max_hands + 1

        self._dealer_offset = 0
        self._active_index_offset = self._dealer_offset + self.DEALER_DIM
        self._hand_count_offset = (
            self._active_index_offset + self._active_index_dim
        )
        self._hand_offset = self._hand_count_offset + self._hand_count_dim
        self._can_double_offset = (
            self._hand_offset + max_hands * self.HAND_DIM
        )
        self._can_split_offset = self._can_double_offset + 1
        self._output_dim = self._can_split_offset + 1

    @property
    def output_dim(self) -> int:
        """Returns the number of features produced by the encoder."""
        return self._output_dim

    @classmethod
    def from_env(cls, env) -> "CasinoObservationEncoder":
        """Builds an encoder using the environment's configured hand limit."""
        unwrapped_env = env.unwrapped
        rules = getattr(unwrapped_env, "rules", None)

        if rules is None or not hasattr(rules, "max_hands"):
            raise ValueError("env must expose rules.max_hands")

        return cls(max_hands=int(rules.max_hands))

    def encode(self, observation: Observation) -> torch.Tensor:
        """Encodes one observation into a float32 feature tensor."""
        values = self._validate_observation(observation)
        encoded = torch.zeros(self._output_dim, dtype=torch.float32)

        dealer_upcard, active_index, num_hands = values[:3]
        encoded[self._dealer_offset + dealer_upcard - 1] = 1.0
        encoded[self._active_index_offset + active_index] = 1.0
        encoded[self._hand_count_offset + num_hands] = 1.0

        for hand_index in range(self.max_hands):
            hand_offset = self._hand_offset + hand_index * self.HAND_DIM
            observation_offset = 3 + hand_index * 4
            hand_total, usable_ace, done, doubled = values[
                observation_offset:observation_offset + 4
            ]

            encoded[hand_offset + hand_total] = 1.0
            encoded[hand_offset + self.HAND_TOTAL_DIM] = float(usable_ace)
            encoded[hand_offset + self.HAND_TOTAL_DIM + 1] = float(done)
            encoded[hand_offset + self.HAND_TOTAL_DIM + 2] = float(doubled)

        can_double, can_split = values[-2:]
        encoded[self._can_double_offset] = float(can_double)
        encoded[self._can_split_offset] = float(can_split)
        return encoded

    def encode_batch(
        self,
        observations: Iterable[Observation],
    ) -> torch.Tensor:
        """Encodes multiple observations into a float32 batch tensor."""
        observations = list(observations)
        encoded = torch.zeros(
            (len(observations), self._output_dim),
            dtype=torch.float32,
        )

        for index, observation in enumerate(observations):
            encoded[index] = self.encode(observation)

        return encoded

    def _validate_observation(self, observation: Observation) -> Observation:
        try:
            values = tuple(operator.index(value) for value in observation)
        except TypeError as error:
            raise ValueError("observation must contain integers") from error

        if len(values) != self._observation_length:
            raise ValueError(
                f"Expected observation of length {self._observation_length}, "
                f"got {len(values)}"
            )

        dealer_upcard, active_index, num_hands = values[:3]
        if not 1 <= dealer_upcard <= 10:
            raise ValueError("dealer_upcard must be between 1 and 10")
        if not 0 <= active_index <= self.max_hands:
            raise ValueError(
                f"active_index must be between 0 and {self.max_hands}"
            )
        if not 0 <= num_hands <= self.max_hands:
            raise ValueError(
                f"num_hands must be between 0 and {self.max_hands}"
            )

        for hand_index in range(self.max_hands):
            observation_offset = 3 + hand_index * 4
            hand_total, usable_ace, done, doubled = values[
                observation_offset:observation_offset + 4
            ]

            if not 0 <= hand_total < self.HAND_TOTAL_DIM:
                raise ValueError(
                    f"hand {hand_index} total must be between 0 and "
                    f"{self.HAND_TOTAL_DIM - 1}"
                )
            if usable_ace not in (0, 1):
                raise ValueError(f"hand {hand_index} usable_ace must be 0 or 1")
            if done not in (0, 1):
                raise ValueError(f"hand {hand_index} done must be 0 or 1")
            if doubled not in (0, 1):
                raise ValueError(f"hand {hand_index} doubled must be 0 or 1")

        if values[-2] not in (0, 1):
            raise ValueError("can_double must be 0 or 1")
        if values[-1] not in (0, 1):
            raise ValueError("can_split must be 0 or 1")

        return values
