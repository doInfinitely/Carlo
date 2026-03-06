"""Tests for MCTS runner."""

import tempfile
import uuid

import pytest
import torch

from src.core.models import ArchSpec, BackupRule, EvaluationResult, ModelVariant
from src.mcts.parallel import ParallelExpander
from src.mcts.runner import MCTSRunner, _backpropagate
from src.mcts.tree import MCTSNode, MCTSTree
from src.mutation.base import MutationRegistry
from src.mutation.weight_mutation import GaussianWeightMutation
from src.models.builder import build_from_spec


def _make_root_variant() -> ModelVariant:
    spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt")
    torch.save(model.state_dict(), path)
    return ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)


class TestBackpropagate:
    def test_max_backup(self):
        root = MCTSNode(variant=ModelVariant(variant_id="root"))
        c1 = root.add_child(ModelVariant(variant_id="c1"))
        c2 = root.add_child(ModelVariant(variant_id="c2"))

        _backpropagate(c1, 0.8, BackupRule.MAX)
        _backpropagate(c2, 0.3, BackupRule.MAX)

        assert root.visit_count == 2
        assert c1.visit_count == 1
        assert c2.visit_count == 1

    def test_mean_backup(self):
        root = MCTSNode(variant=ModelVariant(variant_id="root"))
        child = root.add_child(ModelVariant(variant_id="c"))
        _backpropagate(child, 0.6, BackupRule.MEAN)
        assert child.visit_count == 1
        assert root.visit_count == 1


class TestMCTSRunner:
    def test_small_run(self):
        """Run a small MCTS search and verify tree grows."""
        root_var = _make_root_variant()
        tree = MCTSTree(root_var)

        registry = MutationRegistry()
        registry.register(GaussianWeightMutation(std=0.01))

        expander = ParallelExpander(
            registry=registry, branch_factor=2, arch_mutation_prob=0.0
        )

        # Simple mock evaluator that returns fixed Elo
        call_count = [0]

        def mock_evaluate(candidate, opponents):
            call_count[0] += 1
            return EvaluationResult(
                variant_id=candidate.variant_id,
                games_played=2,
                wins=1,
                elo_after=1200.0 + call_count[0] * 10,
            )

        runner = MCTSRunner(
            tree=tree,
            expander=expander,
            evaluate_fn=mock_evaluate,
            ucb_c=1.25,
        )

        runner.run(iterations=3)
        assert tree.size > 1
        assert call_count[0] == 3

    def test_iteration_callback(self):
        root_var = _make_root_variant()
        tree = MCTSTree(root_var)
        registry = MutationRegistry()
        registry.register(GaussianWeightMutation(std=0.01))
        expander = ParallelExpander(registry=registry, branch_factor=2, arch_mutation_prob=0.0)

        def mock_evaluate(candidate, opponents):
            return EvaluationResult(variant_id=candidate.variant_id, elo_after=1200.0)

        runner = MCTSRunner(tree=tree, expander=expander, evaluate_fn=mock_evaluate)

        iterations_seen = []
        def cb(i, result):
            iterations_seen.append(i)

        runner.run(iterations=5, callback=cb)
        assert iterations_seen == [0, 1, 2, 3, 4]
