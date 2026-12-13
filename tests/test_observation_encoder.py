"""Tests for the casino observation encoder."""

import unittest

import torch

from src.casino_blackjack import CasinoBlackjackEnv
from src.dqn.observation_encoder import CasinoObservationEncoder


def make_encoder(max_hands: int = 2) -> CasinoObservationEncoder:
    return CasinoObservationEncoder(max_hands=max_hands)


class CasinoObservationEncoderTest(unittest.TestCase):
    def test_output_dimension_and_dtype(self) -> None:
        encoder = make_encoder()
        encoded = encoder.encode((5, 0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 1, 0))

        self.assertEqual(encoder.output_dim, 88)
        self.assertEqual(encoded.shape, (88,))
        self.assertEqual(encoded.dtype, torch.float32)

    def test_one_hot_positions_and_binary_flags(self) -> None:
        encoder = make_encoder()
        encoded = encoder.encode((5, 0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 1, 0))

        self.assertEqual(int(encoded[0:10].argmax()), 4)
        self.assertEqual(float(encoded[0:10].sum()), 1.0)
        self.assertEqual(int(encoded[10:13].argmax()), 0)
        self.assertEqual(float(encoded[10:13].sum()), 1.0)
        self.assertEqual(int(encoded[13:16].argmax()), 1)
        self.assertEqual(float(encoded[13:16].sum()), 1.0)
        self.assertEqual(int(encoded[16:48].argmax()), 10)
        self.assertEqual(float(encoded[16:48].sum()), 1.0)
        self.assertEqual(float(encoded[48]), 0.0)
        self.assertEqual(float(encoded[49]), 0.0)
        self.assertEqual(float(encoded[50]), 0.0)
        self.assertEqual(float(encoded[86]), 1.0)
        self.assertEqual(float(encoded[87]), 0.0)
        self.assertEqual(float(encoded.sum()), 6.0)

    def test_hand_flags_are_encoded(self) -> None:
        encoder = make_encoder()
        encoded = encoder.encode(
            (10, 2, 2, 21, 1, 1, 1, 17, 0, 0, 0, 1, 1)
        )

        self.assertEqual(int(encoded[9]), 1)
        self.assertEqual(int(encoded[12]), 1)
        self.assertEqual(int(encoded[15]), 1)
        self.assertEqual(int(encoded[16 + 21]), 1)
        self.assertEqual(float(encoded[48]), 1.0)
        self.assertEqual(float(encoded[49]), 1.0)
        self.assertEqual(float(encoded[50]), 1.0)
        self.assertEqual(int(encoded[51 + 17]), 1)
        self.assertEqual(float(encoded[83]), 0.0)
        self.assertEqual(float(encoded[84]), 0.0)
        self.assertEqual(float(encoded[85]), 0.0)
        self.assertEqual(float(encoded[86]), 1.0)
        self.assertEqual(float(encoded[87]), 1.0)

    def test_batch_encoding_matches_single_observations(self) -> None:
        encoder = make_encoder()
        observations = [
            (5, 0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 1, 0),
            (10, 1, 2, 19, 0, 0, 1, 18, 0, 0, 0, 0, 0),
        ]

        batch = encoder.encode_batch(observations)

        self.assertEqual(batch.shape, (2, 88))
        self.assertEqual(batch.dtype, torch.float32)
        torch.testing.assert_close(batch[0], encoder.encode(observations[0]))
        torch.testing.assert_close(batch[1], encoder.encode(observations[1]))

    def test_single_hand_configuration(self) -> None:
        encoder = make_encoder(max_hands=1)
        encoded = encoder.encode((1, 0, 1, 10, 0, 0, 0, 1, 0))

        self.assertEqual(encoder.output_dim, 51)
        self.assertEqual(encoded.shape, (51,))

    def test_from_env_uses_environment_rules(self) -> None:
        env = CasinoBlackjackEnv()
        encoder = CasinoObservationEncoder.from_env(env)
        observation, _ = env.reset(seed=0)

        self.assertEqual(encoder.max_hands, env.rules.max_hands)
        self.assertEqual(encoder.encode(observation).shape, (encoder.output_dim,))

    def test_invalid_observations_raise_value_error(self) -> None:
        encoder = make_encoder()
        valid = (5, 0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 1, 0)
        invalid_observations = {
            "wrong length": valid[:-1],
            "dealer too low": (0,) + valid[1:],
            "dealer too high": (11,) + valid[1:],
            "active index too high": valid[:1] + (3,) + valid[2:],
            "hand count too high": valid[:2] + (3,) + valid[3:],
            "hand total too high": valid[:3] + (32,) + valid[4:],
            "invalid usable ace": valid[:4] + (2,) + valid[5:],
            "invalid done flag": valid[:5] + (2,) + valid[6:],
            "invalid doubled flag": valid[:6] + (2,) + valid[7:],
            "invalid can_double": valid[:-2] + (2, valid[-1]),
            "invalid can_split": valid[:-1] + (2,),
            "non-integer value": valid[:3] + (10.5,) + valid[4:],
        }

        for label, observation in invalid_observations.items():
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    encoder.encode(observation)
