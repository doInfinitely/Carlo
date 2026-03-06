"""Standalone game worker for ProcessPoolExecutor.

Uses absolute imports so it works correctly in subprocesses.
"""

from __future__ import annotations


def play_game_worker(
    white_dict: dict,
    black_dict: dict,
    temperature: float,
    max_moves: int,
) -> dict:
    """Play a single game between two model variants in a worker process."""
    from src.core.models import ModelVariant
    from src.chess.engine import play_game

    white = ModelVariant(**white_dict)
    black = ModelVariant(**black_dict)
    result = play_game(white, black, temperature, max_moves)
    return result.model_dump()
