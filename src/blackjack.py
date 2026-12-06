"""
This module contains the blackjack game environment.
"""

import gymnasium as gym


def create_env(render_mode: str | None = None):
    """
    Creates the environment for blackjack.
    """
    game_env = gym.make("Blackjack-v1", sab=True, render_mode=render_mode)
    return game_env


def activate_env(env):
    """
    Starts a new episode of the environment.
    """
    return env.reset()
