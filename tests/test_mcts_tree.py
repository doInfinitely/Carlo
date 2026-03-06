"""Tests for MCTS tree data structure."""

import pytest

from src.core.models import ModelVariant
from src.mcts.tree import MCTSNode, MCTSTree


def _variant(vid: str = "v1") -> ModelVariant:
    return ModelVariant(variant_id=vid)


class TestMCTSNode:
    def test_create_root(self):
        node = MCTSNode(variant=_variant("root"))
        assert node.is_root
        assert node.is_leaf
        assert node.visit_count == 0
        assert node.q_value == 0.0
        assert node.depth == 0

    def test_add_child(self):
        root = MCTSNode(variant=_variant("root"))
        child = root.add_child(_variant("c1"), prior=0.5)
        assert not root.is_leaf
        assert child.parent is root
        assert child.prior == 0.5
        assert child.depth == 1
        assert len(root.children) == 1

    def test_update_q_value(self):
        node = MCTSNode(variant=_variant())
        node.update(0.8)
        node.update(0.6)
        assert node.visit_count == 2
        assert node.q_value == pytest.approx(0.7)

    def test_virtual_loss(self):
        node = MCTSNode(variant=_variant())
        node.update(1.0)  # N=1, W=1.0 -> Q=1.0
        node.apply_virtual_loss(vl_n=1.0)
        # Q = (1.0 - 1.0) / (1 + 1) = 0.0
        assert node.q_value == pytest.approx(0.0)
        node.remove_virtual_loss(vl_n=1.0)
        assert node.q_value == pytest.approx(1.0)

    def test_virtual_loss_discourages(self):
        """Virtual loss should make Q negative when no real visits."""
        node = MCTSNode(variant=_variant())
        node.apply_virtual_loss(vl_n=1.0)
        # Q = (0 - 1) / (0 + 1) = -1.0
        assert node.q_value < 0


class TestMCTSTree:
    def test_create(self):
        tree = MCTSTree(root_variant=_variant("root"))
        assert tree.size == 1
        assert tree.root.variant.variant_id == "root"

    def test_add_and_get(self):
        tree = MCTSTree(root_variant=_variant("root"))
        child_var = _variant("child")
        child_node = tree.root.add_child(child_var)
        tree.add_node(child_node)
        assert tree.size == 2
        assert tree.get_node("child") is child_node

    def test_best_child_of_root(self):
        tree = MCTSTree(root_variant=_variant("root"))
        c1 = tree.root.add_child(_variant("c1"))
        c2 = tree.root.add_child(_variant("c2"))
        c1.update(0.5)
        c2.update(0.8)
        c2.update(0.8)  # c2 has more visits
        best = tree.best_child_of_root()
        assert best is c2

    def test_best_by_value(self):
        tree = MCTSTree(root_variant=_variant("root"))
        c1 = tree.root.add_child(_variant("c1"))
        c2 = tree.root.add_child(_variant("c2"))
        tree.add_node(c1)
        tree.add_node(c2)
        c1.update(0.9)
        c2.update(0.3)
        best = tree.best_by_value()
        assert best is c1

    def test_all_nodes(self):
        tree = MCTSTree(root_variant=_variant("root"))
        c1 = tree.root.add_child(_variant("c1"))
        tree.add_node(c1)
        nodes = tree.all_nodes()
        assert len(nodes) == 2
