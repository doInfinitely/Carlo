"""Tests for the orchestrator run_flow."""

import pytest

from src.core.models import ArchSpec
from src.pipeline.orchestrator import run_flow


class TestRunFlow:
    def test_small_run_completes(self):
        """run_flow with minimal settings should complete and return RunResult."""
        spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
        result = run_flow(
            arch_spec=spec,
            iterations=3,
            branch_factor=2,
            games_per_eval=2,
            num_workers=2,
        )

        assert result.completed is True
        assert result.iterations_done == 3
        assert result.tree_size > 1
        assert result.run_id is not None
        assert result.elo_state is not None

    def test_elo_state_populated(self):
        """Elo state should have ratings for the models that played."""
        result = run_flow(
            arch_spec=ArchSpec(trunk_channels=16, trunk_blocks=1),
            iterations=2,
            branch_factor=2,
            games_per_eval=2,
            num_workers=2,
        )
        assert len(result.elo_state.ratings) > 0

    def test_returns_best_variant(self):
        result = run_flow(
            arch_spec=ArchSpec(trunk_channels=16, trunk_blocks=1),
            iterations=3,
            branch_factor=2,
            games_per_eval=2,
            num_workers=2,
        )
        # Should identify a best variant
        assert result.best_variant_id is not None
