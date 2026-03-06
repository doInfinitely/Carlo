"""Tests for ParallelEvaluator."""

import tempfile
import uuid

import pytest
import torch

from src.chess.elo import EloTracker
from src.core.models import ArchSpec, GameOutcome, ModelVariant
from src.models.builder import build_from_spec
from src.pipeline.evaluator import ParallelEvaluator


def _make_variant(spec: ArchSpec | None = None) -> ModelVariant:
    spec = spec or ArchSpec(trunk_channels=16, trunk_blocks=1)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt")
    torch.save(model.state_dict(), path)
    return ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)


class TestParallelEvaluator:
    def test_evaluate_plays_games(self):
        """Evaluator should play games and return results."""
        spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
        candidate = _make_variant(spec)
        opponents = [_make_variant(spec) for _ in range(2)]
        elo_tracker = EloTracker()

        evaluator = ParallelEvaluator(
            elo_tracker=elo_tracker,
            num_workers=2,
            games_per_eval=2,
            max_moves=30,
        )

        result = evaluator.evaluate(candidate, opponents)
        assert result.variant_id == candidate.variant_id
        assert result.games_played == 2
        assert result.wins + result.draws + result.losses == 2

    def test_elo_updates(self):
        """Elo tracker should be updated after evaluation."""
        spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
        candidate = _make_variant(spec)
        opponents = [_make_variant(spec)]
        elo_tracker = EloTracker()

        evaluator = ParallelEvaluator(
            elo_tracker=elo_tracker,
            num_workers=2,
            games_per_eval=2,
            max_moves=30,
        )

        evaluator.evaluate(candidate, opponents)
        # Both players should now have ratings
        assert candidate.variant_id in elo_tracker.state.ratings
        assert opponents[0].variant_id in elo_tracker.state.ratings

    def test_empty_opponents(self):
        candidate = _make_variant()
        elo_tracker = EloTracker()
        evaluator = ParallelEvaluator(elo_tracker=elo_tracker, num_workers=1, games_per_eval=2)
        result = evaluator.evaluate(candidate, [])
        assert result.games_played == 0
