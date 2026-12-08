"""Tests for the casino-style blackjack environment."""

import os
import unittest

import numpy as np

from src.casino_blackjack import (
    DOUBLE,
    HIT,
    SPLIT,
    STICK,
    CasinoBlackjackEnv,
    CasinoRules,
)


def make_env(cards: list[int], rules: CasinoRules | None = None) -> CasinoBlackjackEnv:
    card_iterator = iter(cards)
    env = CasinoBlackjackEnv(
        rules=rules,
        card_source=lambda: next(card_iterator),
    )
    return env


def reset_env(env: CasinoBlackjackEnv) -> tuple[tuple[int, ...], dict]:
    return env.reset(seed=0)


class CasinoBlackjackResetTest(unittest.TestCase):
    def test_player_natural_pays_three_to_two(self) -> None:
        env = make_env([1, 9, 10, 7])
        observation, info = reset_env(env)

        self.assertTrue(env.pending_terminal)
        np.testing.assert_array_equal(info["action_mask"], [True, False, False, False])

        observation, reward, terminated, truncated, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 1.5)
        self.assertEqual(info["hand_results"][0]["outcome"], "blackjack")
        self.assertEqual(observation[1], env.rules.max_hands)

    def test_natural_against_natural_pushes(self) -> None:
        env = make_env([1, 1, 10, 10])
        _, info = reset_env(env)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["hand_results"][0]["outcome"], "push")

    def test_dealer_natural_is_checked_before_player_acts(self) -> None:
        env = make_env([9, 1, 7, 10])
        _, info = reset_env(env)

        np.testing.assert_array_equal(info["action_mask"], [True, False, False, False])

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["hand_results"][0]["outcome"], "loss")

    def test_dealer_natural_without_peek_is_settled_after_player_acts(self) -> None:
        rules = CasinoRules(dealer_peek=False)
        env = make_env([9, 1, 7, 10], rules)
        _, info = reset_env(env)

        self.assertFalse(env.pending_terminal)
        self.assertFalse(info["hand_results"] if "hand_results" in info else False)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["dealer_sum"], 21)

    def test_dealer_natural_beats_doubled_hand_without_peek(self) -> None:
        rules = CasinoRules(dealer_peek=False)
        env = make_env([5, 1, 6, 10, 9], rules)
        reset_env(env)

        _, reward, terminated, _, info = env.step(DOUBLE)

        self.assertTrue(terminated)
        self.assertEqual(reward, -2.0)
        self.assertTrue(info["hand_results"][0]["doubled"])

    def test_seeded_reset_reproduces_the_same_observation(self) -> None:
        env = CasinoBlackjackEnv()
        first_observation, _ = env.reset(seed=42)
        second_observation, _ = env.reset(seed=42)

        self.assertEqual(first_observation, second_observation)


class CasinoBlackjackPlayerActionTest(unittest.TestCase):
    def test_stick_resolves_dealer_and_scores_hand(self) -> None:
        env = make_env([10, 10, 8, 7])
        reset_env(env)

        observation, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 1.0)
        self.assertEqual(observation[1], env.rules.max_hands)
        self.assertEqual(info["hand_results"][0]["player_sum"], 18)
        self.assertEqual(info["dealer_sum"], 17)

    def test_hit_bust_is_an_immediate_loss(self) -> None:
        env = make_env([10, 9, 2, 7, 10])
        reset_env(env)

        _, reward, terminated, _, info = env.step(HIT)

        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["hand_results"][0]["outcome"], "bust")

    def test_dealer_bust_pays_the_player(self) -> None:
        env = make_env([10, 10, 8, 6, 10])
        reset_env(env)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["dealer_sum"], 26)

    def test_equal_scores_push(self) -> None:
        env = make_env([10, 10, 8, 8])
        reset_env(env)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["hand_results"][0]["outcome"], "push")

    def test_double_draws_once_and_doubles_the_bet(self) -> None:
        env = make_env([5, 9, 6, 7, 10, 2])
        _, info = reset_env(env)

        self.assertTrue(info["action_mask"][DOUBLE])

        _, reward, terminated, _, info = env.step(DOUBLE)

        self.assertTrue(terminated)
        self.assertEqual(reward, 2.0)
        self.assertEqual(info["hand_results"][0]["player_sum"], 21)
        self.assertEqual(info["hand_results"][0]["bet"], 2)
        self.assertTrue(info["hand_results"][0]["doubled"])

    def test_double_bust_loses_doubled_bet(self) -> None:
        env = make_env([10, 9, 6, 7, 10])
        reset_env(env)

        _, reward, terminated, _, _ = env.step(DOUBLE)

        self.assertTrue(terminated)
        self.assertEqual(reward, -2.0)

    def test_double_is_illegal_after_a_hit(self) -> None:
        env = make_env([5, 9, 2, 7, 10])
        reset_env(env)

        _, _, terminated, _, info = env.step(HIT)

        self.assertFalse(terminated)
        self.assertFalse(info["action_mask"][DOUBLE])

    def test_dealer_stands_on_soft_17_by_default(self) -> None:
        env = make_env([10, 1, 8, 6])
        reset_env(env)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info["dealer_sum"], 17)

    def test_dealer_hits_soft_17_when_configured(self) -> None:
        rules = CasinoRules(dealer_stands_soft_17=False)
        env = make_env([10, 1, 8, 6, 2], rules)
        reset_env(env)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, -1.0)
        self.assertEqual(info["dealer_sum"], 19)


class CasinoBlackjackSplitTest(unittest.TestCase):
    def test_split_creates_two_hands_and_sums_payouts(self) -> None:
        env = make_env([8, 9, 8, 7, 3, 2, 10])
        _, info = reset_env(env)

        self.assertTrue(info["action_mask"][SPLIT])

        observation, reward, terminated, _, info = env.step(SPLIT)

        self.assertFalse(terminated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(observation[2], 2)
        self.assertEqual(env.active_index, 0)
        self.assertTrue(info["action_mask"][DOUBLE])

        _, reward, terminated, _, info = env.step(STICK)

        self.assertFalse(terminated)
        self.assertEqual(env.active_index, 1)

        _, reward, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(reward, 2.0)
        self.assertEqual(len(info["hand_results"]), 2)
        self.assertEqual(
            sum(result["reward"] for result in info["hand_results"]),
            reward,
        )

    def test_split_aces_receive_one_card_and_finish_immediately(self) -> None:
        env = make_env([1, 9, 1, 7, 10, 9, 2])
        reset_env(env)

        _, reward, terminated, _, info = env.step(SPLIT)

        self.assertTrue(terminated)
        self.assertEqual(reward, 2.0)
        self.assertEqual(len(info["hand_results"]), 2)
        self.assertTrue(all(result["outcome"] == "win" for result in info["hand_results"]))
        self.assertFalse(info["action_mask"].any())

    def test_split_respects_max_hands(self) -> None:
        env = make_env([8, 9, 8, 7, 8, 2, 10])
        reset_env(env)

        _, _, terminated, _, info = env.step(SPLIT)

        self.assertFalse(terminated)
        self.assertEqual(len(env.hands), 2)
        self.assertFalse(info["action_mask"][SPLIT])

    def test_double_after_split_can_be_disabled(self) -> None:
        rules = CasinoRules(double_after_split=False)
        env = make_env([8, 9, 8, 7, 3, 2], rules)
        reset_env(env)

        _, _, terminated, _, info = env.step(SPLIT)

        self.assertFalse(terminated)
        self.assertFalse(info["action_mask"][DOUBLE])

    def test_split_is_illegal_for_unmatched_cards(self) -> None:
        env = make_env([8, 9, 7, 7])
        _, info = reset_env(env)

        self.assertFalse(info["action_mask"][SPLIT])

    def test_illegal_actions_raise(self) -> None:
        env = make_env([8, 9, 7, 7])
        reset_env(env)

        with self.assertRaises(ValueError):
            env.step(SPLIT)

    def test_step_after_terminal_raises(self) -> None:
        env = make_env([10, 10, 8, 8])
        reset_env(env)
        env.step(STICK)

        with self.assertRaises(RuntimeError):
            env.step(STICK)


class CasinoBlackjackObservationTest(unittest.TestCase):
    def test_terminal_observation_and_mask(self) -> None:
        env = make_env([10, 10, 8, 8])
        reset_env(env)

        observation, _, terminated, _, info = env.step(STICK)

        self.assertTrue(terminated)
        self.assertEqual(observation[1], env.rules.max_hands)
        self.assertFalse(info["action_mask"].any())

    def test_unused_hand_slots_are_zero_padded(self) -> None:
        env = make_env([10, 10, 8, 7])
        observation, _ = reset_env(env)

        self.assertEqual(observation[3:7], (18, 0, 0, 0))
        self.assertEqual(observation[7:11], (0, 0, 0, 0))

    def test_observation_space_contains_observations(self) -> None:
        env = make_env([8, 9, 8, 7, 3, 2, 10])
        observation, _ = reset_env(env)

        self.assertTrue(env.observation_space.contains(observation))

        observation, _, _, _, _ = env.step(SPLIT)
        self.assertTrue(env.observation_space.contains(observation))


class CasinoBlackjackRenderTest(unittest.TestCase):
    def test_human_render_smoke(self) -> None:
        previous_driver = os.environ.get("SDL_VIDEODRIVER")
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        env = CasinoBlackjackEnv(render_mode="human")
        try:
            env.reset(seed=0)
            env.step(STICK)
        finally:
            env.close()
            if previous_driver is None:
                os.environ.pop("SDL_VIDEODRIVER", None)
            else:
                os.environ["SDL_VIDEODRIVER"] = previous_driver


if __name__ == "__main__":
    unittest.main()
