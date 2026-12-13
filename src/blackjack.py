"""
This module contains the blackjack game environment factories.
"""

import gymnasium as gym

from src.casino_blackjack import CasinoBlackjackEnv, CasinoRules


def create_env(render_mode: str | None = None):
    """
    Creates the classic Gymnasium blackjack environment.
    """
    game_env = gym.make("Blackjack-v1", sab=True, render_mode=render_mode)
    return game_env


def create_casino_env(
    render_mode: str | None = None,
    rules: CasinoRules | None = None,
):
    """
    Creates the casino-style blackjack environment with double and split.
    """
    return CasinoBlackjackEnv(render_mode=render_mode, rules=rules)


def create_game_env(
    env_variant: str = "casino",
    render_mode: str | None = None,
    rules: CasinoRules | None = None,
):
    """
    Creates the requested blackjack environment variant.
    """
    if env_variant == "casino":
        return create_casino_env(render_mode=render_mode, rules=rules)
    if env_variant == "classic":
        if rules is not None:
            raise ValueError("Casino rules are only supported by the casino variant")
        return create_env(render_mode=render_mode)
    raise ValueError(f"Unknown environment variant: {env_variant}")


def activate_env(env, seed: int | None = None):
    """
    Starts a new episode of the environment.
    """
    return env.reset(seed=seed)
