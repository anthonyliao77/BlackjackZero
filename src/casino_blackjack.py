"""Casino-style blackjack environment with double down and split support."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from gymnasium import Env, spaces
from gymnasium.envs.toy_text.blackjack import (
    BlackjackEnv,
    draw_card,
    is_natural,
    sum_hand,
    usable_ace,
)

STICK = 0
HIT = 1
DOUBLE = 2
SPLIT = 3


def card_value(card: int) -> int:
    """Returns the scoring value of a card from the Gymnasium deck."""
    return int(card)


@dataclass(frozen=True)
class CasinoRules:
    """Configurable rules for the casino blackjack environment."""

    natural_payout: float = 1.5
    dealer_stands_soft_17: bool = True
    double_after_split: bool = True
    max_hands: int = 2
    dealer_peek: bool = True

    def __post_init__(self) -> None:
        if self.max_hands < 1:
            raise ValueError("max_hands must be at least 1")
        if self.natural_payout <= 0:
            raise ValueError("natural_payout must be positive")


@dataclass
class Hand:
    """A player hand with its bet and completion state."""

    cards: list[int]
    bet: int = 1
    done: bool = False
    doubled: bool = False
    from_split: bool = False
    split_aces: bool = False


class CasinoBlackjackEnv(BlackjackEnv):
    """Blackjack with 3:2 naturals, double down, split, and action masks."""

    def __init__(
        self,
        render_mode: str | None = None,
        rules: CasinoRules | None = None,
        card_source: Callable[[], int] | None = None,
    ):
        super().__init__(render_mode=render_mode)
        self.rules = rules or CasinoRules()
        self.card_source = card_source

        self.action_space = spaces.Discrete(4)
        self.observation_space = self._build_observation_space()

        self.hands: list[Hand] = []
        self.dealer: list[int] = []
        self.player: list[int] = []
        self.active_index = 0
        self.phase = "terminal"
        self.pending_terminal = False
        self.dealer_natural = False
        self._pending_reward = 0.0
        self._pending_results: list[dict] = []
        self._last_reward = 0.0
        self._last_results: list[dict] = []
        self.dealer_sum = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[tuple[int, ...], dict]:
        Env.reset(self, seed=seed, options=options)

        self.hands = []
        self.dealer = []
        self.active_index = 0
        self.phase = "player"
        self.pending_terminal = False
        self.dealer_natural = False
        self._pending_reward = 0.0
        self._pending_results = []
        self._last_reward = 0.0
        self._last_results = []
        self.dealer_sum = 0

        player_cards = [self._draw_card()]
        dealer_upcard = self._draw_card()
        player_cards.append(self._draw_card())
        dealer_hole_card = self._draw_card()

        self.hands = [Hand(cards=player_cards)]
        self.dealer = [dealer_upcard, dealer_hole_card]
        self.player = self.hands[0].cards
        self._set_dealer_display()

        self._resolve_initial_naturals()

        if self.render_mode == "human":
            self.render()

        return self._observation(), self._info()

    def step(self, action: int) -> tuple[tuple[int, ...], float, bool, bool, dict]:
        if self.phase == "terminal":
            raise RuntimeError("step() called after the episode has terminated")

        if self.pending_terminal:
            if action != STICK:
                raise ValueError("Only stick is legal after a natural blackjack")

            reward = self._pending_reward
            self._last_results = self._pending_results
            self._last_reward = reward
            self.pending_terminal = False
            self.phase = "terminal"
            self.active_index = self.rules.max_hands

            if self.render_mode == "human":
                self.render()

            return self._observation(), reward, True, False, self._info()

        action_mask = self._action_mask()
        if not self.action_space.contains(action) or not action_mask[action]:
            raise ValueError(f"Illegal action {action} for the current state")

        if action == STICK:
            self._stick()
        elif action == HIT:
            self._hit()
        elif action == DOUBLE:
            self._double()
        else:
            self._split()

        self._advance()

        terminated = self.phase == "terminal"
        reward = self._last_reward if terminated else 0.0

        if self.render_mode == "human":
            self.render()

        return self._observation(), reward, terminated, False, self._info()

    def action_masks(self) -> np.ndarray:
        """Returns the legal actions for the current state."""
        return self._action_mask()

    def _build_observation_space(self) -> spaces.Tuple:
        hand_spaces: list[spaces.Space] = []
        for _ in range(self.rules.max_hands):
            hand_spaces.extend(
                [
                    spaces.Discrete(32),
                    spaces.Discrete(2),
                    spaces.Discrete(2),
                    spaces.Discrete(2),
                ]
            )

        return spaces.Tuple(
            (
                spaces.Discrete(11),
                spaces.Discrete(self.rules.max_hands + 1),
                spaces.Discrete(self.rules.max_hands + 1),
                *hand_spaces,
                spaces.Discrete(2),
                spaces.Discrete(2),
            )
        )

    def _draw_card(self) -> int:
        if self.card_source is not None:
            return int(self.card_source())
        return draw_card(self.np_random)

    def _set_dealer_display(self) -> None:
        dealer_card_value = card_value(self.dealer[0])
        suits = ["C", "D", "H", "S"]
        self.dealer_top_card_suit = str(self.np_random.choice(suits))

        if dealer_card_value == 1:
            self.dealer_top_card_value_str = "A"
        elif dealer_card_value == 10:
            self.dealer_top_card_value_str = str(
                self.np_random.choice(["J", "Q", "K"])
            )
        else:
            self.dealer_top_card_value_str = str(dealer_card_value)

    def _resolve_initial_naturals(self) -> None:
        player_hand = self.hands[0]
        player_natural = is_natural(player_hand.cards)
        self.dealer_natural = is_natural(self.dealer)

        if player_natural and self.dealer_natural:
            self._queue_pending_terminal(0.0, "push")
        elif player_natural:
            self._queue_pending_terminal(
                self.rules.natural_payout,
                "blackjack",
            )
        elif self.dealer_natural and self.rules.dealer_peek:
            self._queue_pending_terminal(-float(player_hand.bet), "loss")

    def _queue_pending_terminal(self, reward: float, outcome: str) -> None:
        self.hands[0].done = True
        self.pending_terminal = True
        self.player = self.hands[0].cards
        self._pending_reward = reward
        self.dealer_sum = self._dealer_total_for_results()
        self._pending_results = [
            self._hand_result(
                self.hands[0],
                outcome,
                reward,
                self.dealer_sum,
            )
        ]

    def _stick(self) -> None:
        self.hands[self.active_index].done = True

    def _hit(self) -> None:
        hand = self.hands[self.active_index]
        hand.cards.append(self._draw_card())
        if self._hand_total(hand) > 21:
            hand.done = True

    def _double(self) -> None:
        hand = self.hands[self.active_index]
        hand.bet = 2
        hand.doubled = True
        hand.cards.append(self._draw_card())
        hand.done = True

    def _split(self) -> None:
        hand = self.hands[self.active_index]
        splitting_aces = card_value(hand.cards[0]) == 1

        new_hand = Hand(cards=[hand.cards.pop()], from_split=True)
        hand.cards.append(self._draw_card())
        new_hand.cards.append(self._draw_card())

        hand.from_split = True
        self.hands.append(new_hand)

        if splitting_aces:
            hand.split_aces = True
            new_hand.split_aces = True
            hand.done = True
            new_hand.done = True

    def _advance(self) -> None:
        for index, hand in enumerate(self.hands):
            if not hand.done:
                self.active_index = index
                self.player = hand.cards
                return

        self.player = self.hands[-1].cards
        self._settle()

    def _settle(self) -> None:
        all_busted = all(self._hand_total(hand) > 21 for hand in self.hands)

        if self.dealer_natural:
            self.dealer_sum = 21
        elif all_busted:
            self.dealer_sum = sum_hand(self.dealer)
        else:
            while self._dealer_should_hit():
                self.dealer.append(self._draw_card())
            self.dealer_sum = sum_hand(self.dealer)

        results = []
        total_reward = 0.0

        for hand in self.hands:
            player_total = self._hand_total(hand)

            if self.dealer_natural:
                reward = -float(hand.bet)
                outcome = "loss"
            elif player_total > 21:
                reward = -float(hand.bet)
                outcome = "bust"
            elif self.dealer_sum > 21:
                reward = float(hand.bet)
                outcome = "win"
            elif player_total > self.dealer_sum:
                reward = float(hand.bet)
                outcome = "win"
            elif player_total < self.dealer_sum:
                reward = -float(hand.bet)
                outcome = "loss"
            else:
                reward = 0.0
                outcome = "push"

            total_reward += reward
            results.append(
                self._hand_result(hand, outcome, reward, self.dealer_sum)
            )

        self._last_reward = total_reward
        self._last_results = results
        self.phase = "terminal"
        self.active_index = self.rules.max_hands

    def _dealer_should_hit(self) -> bool:
        dealer_total = sum_hand(self.dealer)
        if dealer_total < 17:
            return True
        return (
            dealer_total == 17
            and usable_ace(self.dealer)
            and not self.rules.dealer_stands_soft_17
        )

    def _hand_total(self, hand: Hand) -> int:
        return sum_hand(hand.cards)

    def _dealer_total_for_results(self) -> int:
        return sum_hand(self.dealer)

    def _can_hit(self) -> bool:
        if self.pending_terminal or self.phase == "terminal":
            return False
        hand = self.hands[self.active_index]
        return not hand.done and not hand.split_aces

    def _can_double(self) -> bool:
        if self.pending_terminal or self.phase == "terminal":
            return False

        hand = self.hands[self.active_index]
        if hand.done or hand.split_aces or len(hand.cards) != 2:
            return False
        if hand.from_split and not self.rules.double_after_split:
            return False
        return True

    def _can_split(self) -> bool:
        if self.pending_terminal or self.phase == "terminal":
            return False

        hand = self.hands[self.active_index]
        if hand.done or hand.split_aces or len(hand.cards) != 2:
            return False
        if len(self.hands) >= self.rules.max_hands:
            return False
        return card_value(hand.cards[0]) == card_value(hand.cards[1])

    def _action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_space.n, dtype=bool)

        if self.pending_terminal:
            mask[STICK] = True
            return mask

        if self.phase == "terminal":
            return mask

        mask[STICK] = True
        mask[HIT] = self._can_hit()
        mask[DOUBLE] = self._can_double()
        mask[SPLIT] = self._can_split()
        return mask

    def _observation(self) -> tuple[int, ...]:
        active_index = (
            self.rules.max_hands
            if self.phase == "terminal"
            else self.active_index
        )
        observation: list[int] = [
            card_value(self.dealer[0]),
            active_index,
            len(self.hands),
        ]

        for index in range(self.rules.max_hands):
            if index < len(self.hands):
                hand = self.hands[index]
                observation.extend(
                    [
                        self._hand_total(hand),
                        int(usable_ace(hand.cards)),
                        int(hand.done),
                        int(hand.doubled),
                    ]
                )
            else:
                observation.extend([0, 0, 0, 0])

        action_mask = self._action_mask()
        observation.extend([int(action_mask[DOUBLE]), int(action_mask[SPLIT])])
        return tuple(int(value) for value in observation)

    def _info(self) -> dict:
        info = {"action_mask": self._action_mask()}

        if self.phase == "terminal":
            info["hand_results"] = list(self._last_results)
            info["dealer_sum"] = self.dealer_sum

        return info

    def _hand_result(
        self,
        hand: Hand,
        outcome: str,
        reward: float,
        dealer_sum: int,
    ) -> dict:
        return {
            "player_sum": self._hand_total(hand),
            "dealer_sum": dealer_sum,
            "bet": hand.bet,
            "doubled": hand.doubled,
            "outcome": outcome,
            "reward": reward,
        }

    def _get_obs(self) -> tuple[int, int, int]:
        return (
            sum_hand(self.player),
            card_value(self.dealer[0]),
            int(usable_ace(self.player)),
        )
