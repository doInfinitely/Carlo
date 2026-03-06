"""Global settings with all user knobs for the Carlo MCTS chess system."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- MCTS ---
    mcts_iterations: int = 200
    branch_factor: int = 4
    ucb_c: float = 1.25
    backup_rule: Literal["max", "mean", "softmax"] = "max"

    # --- Virtual loss ---
    vl_n: float = 1.0
    vl_w: float = 1.0

    # --- Mutation ---
    arch_mutation_prob: float = 0.3
    weight_noise_std: float = 0.01
    weight_delta_rank: int = 8

    # --- Evaluation ---
    concurrent_games: int = 8
    games_per_eval: int = 4
    num_cpu_workers: int = 14
    opponent_policy: Literal["mixed", "root", "parent", "random"] = "mixed"

    # --- Model architecture defaults ---
    trunk_channels: int = 64
    trunk_blocks: int = 4

    # --- Game play ---
    softmax_temperature: float = 1.0
    max_game_moves: int = 200

    # --- Elo ---
    elo_k_factor: float = 32.0
    elo_initial: float = 1200.0

    model_config = {"env_prefix": "CARLO_"}


settings = Settings()
