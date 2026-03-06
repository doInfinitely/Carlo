"""MCTS tree: MCTSNode with virtual loss + lock, and MCTSTree container."""

from __future__ import annotations

import threading
from typing import Dict, List, Optional

from ..core.models import ModelVariant


class MCTSNode:
    """A single node in the MCTS tree. Each node is a model variant."""

    # Class-level virtual loss W multiplier — tunable at runtime.
    # Controls how strongly VL penalises the reward (W) component.
    # vl_n inflates visit count (applied per apply_virtual_loss call),
    # vl_w deflates total reward.  Both default to 1.0.
    vl_w: float = 1.0

    def __init__(
        self,
        variant: ModelVariant,
        parent: Optional[MCTSNode] = None,
        prior: float = 1.0,
    ):
        self.variant = variant
        self.parent = parent
        self.prior = prior
        self.children: List[MCTSNode] = []

        # MCTS statistics
        self.visit_count: int = 0
        self.total_value: float = 0.0

        # Virtual loss
        self.virtual_loss: float = 0.0

        self._lock = threading.Lock()

    @property
    def q_value(self) -> float:
        """Mean value including virtual loss adjustment.

        N_eff = N + VL  (VL count inflates visits)
        W_eff = W - vl_w * VL  (vl_w controls how hard VL penalises reward)
        Q_eff = W_eff / N_eff
        """
        n = self.visit_count + self.virtual_loss
        if n == 0:
            return 0.0
        w = self.total_value - MCTSNode.vl_w * self.virtual_loss
        return w / n

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def depth(self) -> int:
        d = 0
        node = self.parent
        while node is not None:
            d += 1
            node = node.parent
        return d

    def add_child(self, variant: ModelVariant, prior: float = 1.0) -> MCTSNode:
        child = MCTSNode(variant=variant, parent=self, prior=prior)
        self.children.append(child)
        return child

    def apply_virtual_loss(self, vl_n: float = 1.0, vl_w: float = 1.0) -> None:
        """Apply virtual loss to discourage parallel selection of same path."""
        with self._lock:
            self.virtual_loss += vl_n

    def remove_virtual_loss(self, vl_n: float = 1.0, vl_w: float = 1.0) -> None:
        """Remove virtual loss after backpropagation."""
        with self._lock:
            self.virtual_loss = max(0.0, self.virtual_loss - vl_n)

    def update(self, value: float) -> None:
        """Update visit count and total value."""
        with self._lock:
            self.visit_count += 1
            self.total_value += value

    def __repr__(self) -> str:
        return (
            f"MCTSNode(id={self.variant.variant_id[:8]}, "
            f"N={self.visit_count}, Q={self.q_value:.3f}, "
            f"children={len(self.children)})"
        )


class MCTSTree:
    """Container for the full MCTS tree."""

    def __init__(self, root_variant: ModelVariant):
        self.root = MCTSNode(variant=root_variant)
        self._nodes: Dict[str, MCTSNode] = {root_variant.variant_id: self.root}
        self._lock = threading.Lock()

    def add_node(self, node: MCTSNode) -> None:
        with self._lock:
            self._nodes[node.variant.variant_id] = node

    def get_node(self, variant_id: str) -> Optional[MCTSNode]:
        return self._nodes.get(variant_id)

    @property
    def size(self) -> int:
        return len(self._nodes)

    def best_child_of_root(self) -> Optional[MCTSNode]:
        """Return the root's child with highest visit count."""
        if not self.root.children:
            return None
        return max(self.root.children, key=lambda c: c.visit_count)

    def best_by_value(self) -> Optional[MCTSNode]:
        """Return the node with highest Q-value across entire tree."""
        if not self._nodes:
            return None
        return max(self._nodes.values(), key=lambda n: n.q_value)

    def all_nodes(self) -> List[MCTSNode]:
        return list(self._nodes.values())

    def serialize(self, ucb_c: float = 1.25) -> Dict:
        """Serialize full tree for visualization.

        Each node includes Q, N, W, VL, PUCT score, UCB components,
        depth, mutation type, and recursively serialized children.
        """
        import math

        def _puct_components(node: MCTSNode, parent_visits: int):
            """Return (q_eff, exploration, puct_total) for a node."""
            n_eff = node.visit_count + node.virtual_loss
            q_eff = node.q_value
            exploration = ucb_c * node.prior * math.sqrt(parent_visits) / (1.0 + n_eff)
            return q_eff, exploration, q_eff + exploration

        def _serialize_node(node: MCTSNode) -> Dict:
            parent_n = node.parent.visit_count if node.parent else node.visit_count
            q_eff, exploration, puct = _puct_components(node, parent_n)

            return {
                "id": node.variant.variant_id,
                "short_id": node.variant.variant_id[:8],
                "q": round(node.q_value, 5),
                "n": node.visit_count,
                "w": round(node.total_value, 5),
                "vl": node.virtual_loss,
                "prior": round(node.prior, 4),
                "puct": round(puct, 5) if not node.is_root else None,
                "q_component": round(q_eff, 5) if not node.is_root else None,
                "exploration_component": round(exploration, 5) if not node.is_root else None,
                "depth": node.depth,
                "is_leaf": node.is_leaf,
                "mutation": node.variant.mutation_type,
                "children": [_serialize_node(c) for c in node.children],
            }

        return _serialize_node(self.root)
