"""PUCT selection: Q + c * P * sqrt(N_parent) / (1 + N_child)."""

from __future__ import annotations

import math
from typing import Optional

from .tree import MCTSNode


def puct_score(child: MCTSNode, parent_visits: int, c: float = 1.25) -> float:
    """Compute PUCT score for a child node.

    Score = Q(child) + c * P(child) * sqrt(N_parent) / (1 + N_child)

    Where N_child includes virtual loss visits.
    """
    n_child = child.visit_count + child.virtual_loss
    exploration = c * child.prior * math.sqrt(parent_visits) / (1.0 + n_child)
    return child.q_value + exploration


def select_child(node: MCTSNode, c: float = 1.25) -> Optional[MCTSNode]:
    """Select the child with highest PUCT score."""
    if not node.children:
        return None

    parent_visits = node.visit_count
    best_score = -float("inf")
    best_child = None

    for child in node.children:
        score = puct_score(child, parent_visits, c)
        if score > best_score:
            best_score = score
            best_child = child

    return best_child


def select_leaf(root: MCTSNode, c: float = 1.25) -> MCTSNode:
    """Traverse from root to leaf using PUCT selection."""
    node = root
    while not node.is_leaf:
        child = select_child(node, c)
        if child is None:
            break
        node = child
    return node
