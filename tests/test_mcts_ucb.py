"""Tests for UCB/PUCT selection."""

import pytest

from src.core.models import ModelVariant
from src.mcts.tree import MCTSNode
from src.mcts.ucb import puct_score, select_child, select_leaf


def _variant(vid: str = "v") -> ModelVariant:
    return ModelVariant(variant_id=vid)


class TestPUCTScore:
    def test_unexplored_child_high_score(self):
        """Unexplored children should get high exploration bonus."""
        child = MCTSNode(variant=_variant(), prior=1.0)
        score = puct_score(child, parent_visits=10, c=1.25)
        # Q=0, exploration = 1.25 * 1.0 * sqrt(10) / 1 ≈ 3.95
        assert score > 3.0

    def test_visited_child_lower_exploration(self):
        child = MCTSNode(variant=_variant(), prior=1.0)
        child.update(0.5)
        score = puct_score(child, parent_visits=10, c=1.25)
        # Q=0.5, exploration = 1.25 * 1.0 * sqrt(10) / 2 ≈ 1.98
        assert score < 3.0

    def test_virtual_loss_reduces_score(self):
        child = MCTSNode(variant=_variant(), prior=1.0)
        child.update(1.0)
        score_before = puct_score(child, parent_visits=10, c=1.25)
        child.apply_virtual_loss(vl_n=1.0)
        score_after = puct_score(child, parent_visits=10, c=1.25)
        assert score_after < score_before


class TestSelectChild:
    def test_selects_unexplored(self):
        """Should prefer unexplored children."""
        root = MCTSNode(variant=_variant("root"))
        c1 = root.add_child(_variant("c1"), prior=1.0)
        c1.update(0.5)
        c1.update(0.5)
        c2 = root.add_child(_variant("c2"), prior=1.0)  # unexplored
        root.update(0.0)  # parent needs visits for exploration term

        selected = select_child(root, c=1.25)
        assert selected is c2  # unexplored gets higher score

    def test_returns_none_for_leaf(self):
        node = MCTSNode(variant=_variant())
        assert select_child(node) is None


class TestSelectLeaf:
    def test_returns_root_when_leaf(self):
        root = MCTSNode(variant=_variant("root"))
        assert select_leaf(root) is root

    def test_traverses_to_leaf(self):
        root = MCTSNode(variant=_variant("root"))
        c1 = root.add_child(_variant("c1"))
        c1_1 = c1.add_child(_variant("c1_1"))
        root.update(0.0)
        c1.update(0.0)

        leaf = select_leaf(root)
        assert leaf.is_leaf
