"""Tests for parallel MCTS expansion."""

import pytest

from src.core.models import ArchSpec, ModelVariant
from src.mcts.parallel import ParallelExpander, VirtualLossManager, _get_path_to_root
from src.mcts.tree import MCTSNode
from src.mutation.base import MutationRegistry
from src.mutation.weight_mutation import GaussianWeightMutation

import tempfile
import torch
import uuid

from src.models.builder import build_from_spec


def _make_leaf_with_weights() -> MCTSNode:
    """Create a leaf node with actual saved weights."""
    spec = ArchSpec(trunk_channels=16, trunk_blocks=1)
    model = build_from_spec(spec)
    vid = str(uuid.uuid4())
    path = tempfile.mktemp(suffix=".pt")
    torch.save(model.state_dict(), path)
    variant = ModelVariant(variant_id=vid, arch_spec=spec, weights_path=path)
    return MCTSNode(variant=variant)


class TestVirtualLossManager:
    def test_apply_and_remove(self):
        root = MCTSNode(variant=ModelVariant(variant_id="root"))
        child = root.add_child(ModelVariant(variant_id="child"))
        path = [child, root]

        vlm = VirtualLossManager(path, vl_n=1.0)
        vlm.apply()
        assert root.virtual_loss == 1.0
        assert child.virtual_loss == 1.0

        vlm.remove()
        assert root.virtual_loss == 0.0
        assert child.virtual_loss == 0.0

    def test_context_manager(self):
        node = MCTSNode(variant=ModelVariant(variant_id="n"))
        with VirtualLossManager([node], vl_n=2.0):
            assert node.virtual_loss == 2.0
        assert node.virtual_loss == 0.0


class TestGetPathToRoot:
    def test_single_node(self):
        node = MCTSNode(variant=ModelVariant(variant_id="root"))
        path = _get_path_to_root(node)
        assert len(path) == 1

    def test_chain(self):
        root = MCTSNode(variant=ModelVariant(variant_id="root"))
        child = root.add_child(ModelVariant(variant_id="child"))
        grandchild = child.add_child(ModelVariant(variant_id="gc"))
        path = _get_path_to_root(grandchild)
        assert len(path) == 3
        assert path[0].variant.variant_id == "gc"
        assert path[-1].variant.variant_id == "root"


class TestParallelExpander:
    def test_expand_produces_children(self):
        registry = MutationRegistry()
        registry.register(GaussianWeightMutation(std=0.01), weight=1.0)

        expander = ParallelExpander(
            registry=registry,
            branch_factor=3,
            arch_mutation_prob=0.0,  # all weight mutations
        )

        leaf = _make_leaf_with_weights()
        new_nodes = expander.expand(leaf)

        assert len(new_nodes) == 3
        assert not leaf.is_leaf
        for node in new_nodes:
            assert node.parent is leaf
            assert node.variant.weights_path is not None

    def test_expand_with_arch_prob(self):
        """Even with arch_mutation_prob=1.0, should fall back to weight ops."""
        registry = MutationRegistry()
        registry.register(GaussianWeightMutation(std=0.01), weight=1.0)

        expander = ParallelExpander(
            registry=registry,
            branch_factor=2,
            arch_mutation_prob=1.0,  # wants arch but only weight available
        )

        leaf = _make_leaf_with_weights()
        new_nodes = expander.expand(leaf)
        assert len(new_nodes) == 2  # falls back to weight mutations
