"""Tests for core Pydantic models and config."""

import pytest

from src.core.config import Settings, settings
from src.core.models import (
    ArchSpec,
    BackupRule,
    EloState,
    EvaluationResult,
    GameOutcome,
    GameResult,
    ModelVariant,
    RunResult,
)
from src.core.schema import ensure_valid_arch_spec, validate_arch_spec


class TestSettings:
    def test_defaults_load(self):
        s = Settings()
        assert s.mcts_iterations == 200
        assert s.ucb_c == 1.25
        assert s.branch_factor == 4
        assert s.num_cpu_workers == 14
        assert s.backup_rule == "max"

    def test_singleton(self):
        assert settings.mcts_iterations == 200


class TestArchSpec:
    def test_defaults(self):
        spec = ArchSpec()
        assert spec.in_channels == 18
        assert spec.trunk_channels == 64
        assert spec.trunk_blocks == 4
        assert spec.value_head is False

    def test_custom(self):
        spec = ArchSpec(trunk_channels=128, trunk_blocks=8, value_head=True)
        assert spec.trunk_channels == 128
        assert spec.value_head is True


class TestModelVariant:
    def test_create(self):
        v = ModelVariant(variant_id="test-1")
        assert v.variant_id == "test-1"
        assert v.arch_spec.in_channels == 18
        assert v.weights_path is None
        assert v.parent_id is None

    def test_with_parent(self):
        v = ModelVariant(
            variant_id="child-1",
            parent_id="parent-1",
            mutation_type="gaussian_weight",
        )
        assert v.parent_id == "parent-1"
        assert v.mutation_type == "gaussian_weight"


class TestGameResult:
    def test_create(self):
        gr = GameResult(
            white_id="w1",
            black_id="b1",
            outcome=GameOutcome.WHITE_WIN,
            num_moves=40,
        )
        assert gr.outcome == GameOutcome.WHITE_WIN
        assert gr.num_moves == 40


class TestEloState:
    def test_empty(self):
        state = EloState()
        assert state.get_rating("nonexistent") == 1200.0

    def test_with_ratings(self):
        state = EloState(ratings={"a": 1300.0, "b": 1100.0})
        assert state.get_rating("a") == 1300.0


class TestEvaluationResult:
    def test_score(self):
        er = EvaluationResult(
            variant_id="v1", games_played=4, wins=2, draws=1, losses=1
        )
        assert er.score == pytest.approx(0.625)

    def test_score_no_games(self):
        er = EvaluationResult(variant_id="v1")
        assert er.score == 0.0


class TestRunResult:
    def test_defaults(self):
        rr = RunResult(run_id="test-run")
        assert rr.completed is False
        assert rr.iterations_done == 0
        assert rr.error is None


class TestSchema:
    def test_valid_spec(self):
        spec = ArchSpec()
        errors = validate_arch_spec(spec)
        assert len(errors) == 0

    def test_invalid_spec(self):
        spec = ArchSpec(in_channels=0, trunk_channels=-1)
        errors = validate_arch_spec(spec)
        assert len(errors) == 2

    def test_ensure_valid(self):
        spec = ArchSpec(in_channels=0, trunk_channels=0, trunk_blocks=-1)
        fixed = ensure_valid_arch_spec(spec)
        assert fixed.in_channels >= 1
        assert fixed.trunk_channels >= 1
        assert fixed.trunk_blocks >= 0
