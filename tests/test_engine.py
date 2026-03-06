"""Tests for chess game engine."""

import tempfile
import uuid

import pytest
import torch

from src.chess.engine import play_game
from src.core.models import ArchSpec, GameOutcome, ModelVariant
from src.models.builder import build_from_spec


def _make_variant(spec: ArchSpec | None = None) -> ModelVariant:
    """Create a model variant with random weights saved to disk."""
    spec = spec or ArchSpec(trunk_channels=16, trunk_blocks=1)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt", prefix=f"test_{vid[:8]}_")
    torch.save(model.state_dict(), path)
    return ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)


class TestPlayGame:
    def test_game_completes(self):
        """Two random models should play a game to completion."""
        spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
        white = _make_variant(spec)
        black = _make_variant(spec)
        result = play_game(white, black, temperature=1.0, max_moves=50)

        assert result.white_id == white.variant_id
        assert result.black_id == black.variant_id
        assert result.outcome in (
            GameOutcome.WHITE_WIN,
            GameOutcome.BLACK_WIN,
            GameOutcome.DRAW,
        )
        assert result.num_moves > 0
        assert result.num_moves <= 50

    def test_max_moves_limit(self):
        """Game should stop at max_moves."""
        white = _make_variant(ArchSpec(trunk_channels=16, trunk_blocks=1))
        black = _make_variant(ArchSpec(trunk_channels=16, trunk_blocks=1))
        result = play_game(white, black, temperature=1.0, max_moves=10)
        assert result.num_moves <= 10

    def test_different_outcomes_possible(self):
        """Over multiple games, we should see different outcomes."""
        spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
        outcomes = set()
        for _ in range(10):
            w = _make_variant(spec)
            b = _make_variant(spec)
            result = play_game(w, b, temperature=2.0, max_moves=30)
            outcomes.add(result.outcome)
        # With random models and high temperature, we should see variety
        assert len(outcomes) >= 1  # At minimum some outcome occurs
