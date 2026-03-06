"""MCTSRunner: select -> expand -> evaluate -> backprop loop."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..core.config import settings
from ..core.models import BackupRule, EvaluationResult, ModelVariant
from .parallel import ParallelExpander, VirtualLossManager, _get_path_to_root
from .tree import MCTSNode, MCTSTree
from .ucb import select_leaf

logger = logging.getLogger(__name__)


@dataclass
class MCTSEvent:
    """A single logged event from the MCTS loop."""
    timestamp: float
    event_type: str  # select, expand, eval_start, eval_end, backprop, vl_apply, vl_release
    iteration: int
    node_id: str
    data: Dict[str, Any] = field(default_factory=dict)


def _backpropagate(
    node: MCTSNode,
    value: float,
    rule: BackupRule = BackupRule.MAX,
) -> None:
    """Backpropagate evaluation result from leaf to root."""
    current: Optional[MCTSNode] = node
    while current is not None:
        current.update(value)

        # For max backup, propagate the best child value upward
        if rule == BackupRule.MAX and current.children:
            child_values = [c.q_value for c in current.children if c.visit_count > 0]
            if child_values:
                value = max(child_values)
        elif rule == BackupRule.SOFTMAX and current.children:
            child_values = [c.q_value for c in current.children if c.visit_count > 0]
            if child_values:
                max_v = max(child_values)
                exps = [math.exp(v - max_v) for v in child_values]
                total = sum(exps)
                value = sum(v * e / total for v, e in zip(child_values, exps))
        # For mean, value stays the same (just propagates the leaf value)

        current = current.parent


class MCTSRunner:
    """Runs the MCTS search loop.

    Each iteration: select leaf -> apply virtual loss -> expand ->
    evaluate children -> backpropagate -> remove virtual loss.
    """

    def __init__(
        self,
        tree: MCTSTree,
        expander: ParallelExpander,
        evaluate_fn: Callable[[ModelVariant, List[ModelVariant]], EvaluationResult],
        opponent_selector: Callable[[MCTSTree], List[ModelVariant]] | None = None,
        ucb_c: float | None = None,
        backup_rule: BackupRule | None = None,
        vl_n: float | None = None,
    ):
        self.tree = tree
        self.expander = expander
        self.evaluate_fn = evaluate_fn
        self.opponent_selector = opponent_selector or self._default_opponents
        self.ucb_c = ucb_c or settings.ucb_c
        self.backup_rule = backup_rule or BackupRule(settings.backup_rule)
        self.vl_n = vl_n or settings.vl_n
        self.events: List[MCTSEvent] = []
        self._iteration: int = 0
        self.iteration_timings: List[Dict[str, Any]] = []

    def _log(self, event_type: str, node_id: str, **data: Any) -> None:
        self.events.append(MCTSEvent(
            timestamp=time.time(),
            event_type=event_type,
            iteration=self._iteration,
            node_id=node_id,
            data=data,
        ))

    def get_recent_events(self, n: int = 200) -> List[Dict[str, Any]]:
        """Return the last N events as dicts."""
        return [
            {
                "timestamp": e.timestamp,
                "event_type": e.event_type,
                "iteration": e.iteration,
                "node_id": e.node_id[:8],
                "data": e.data,
            }
            for e in self.events[-n:]
        ]

    def _default_opponents(self, tree: MCTSTree) -> List[ModelVariant]:
        """Select opponents: mix of root + recently visited nodes."""
        opponents = [tree.root.variant]
        nodes = tree.all_nodes()
        # Add up to 3 most-visited non-root nodes
        visited = sorted(
            [n for n in nodes if n is not tree.root and n.visit_count > 0],
            key=lambda n: n.visit_count,
            reverse=True,
        )
        for n in visited[:3]:
            opponents.append(n.variant)
        return opponents

    def run_iteration(self) -> Optional[EvaluationResult]:
        """Execute a single MCTS iteration. Returns evaluation result or None."""
        t_start = time.time()
        timings: Dict[str, float] = {"iteration": self._iteration}

        # 1. Select leaf
        t0 = time.time()
        leaf = select_leaf(self.tree.root, self.ucb_c)
        timings["select_ms"] = round((time.time() - t0) * 1000, 1)
        self._log("select", leaf.variant.variant_id,
                  depth=leaf.depth, path_len=leaf.depth + 1)

        # 2. Apply virtual loss along path
        path = _get_path_to_root(leaf)
        vl_manager = VirtualLossManager(path, self.vl_n)
        vl_manager.apply()
        self._log("vl_apply", leaf.variant.variant_id,
                  path_ids=[n.variant.variant_id[:8] for n in path],
                  vl_n=self.vl_n)

        try:
            # 3. Expand leaf
            t0 = time.time()
            new_nodes = self.expander.expand(leaf)
            timings["expand_ms"] = round((time.time() - t0) * 1000, 1)
            if not new_nodes:
                logger.warning("Expansion produced no children")
                return None

            self._log("expand", leaf.variant.variant_id,
                      num_children=len(new_nodes),
                      child_ids=[n.variant.variant_id[:8] for n in new_nodes])

            # Register new nodes in tree
            for node in new_nodes:
                self.tree.add_node(node)

            # 4. Evaluate first child (or best by some heuristic)
            eval_node = new_nodes[0]
            opponents = self.opponent_selector(self.tree)
            self._log("eval_start", eval_node.variant.variant_id,
                      num_opponents=len(opponents))

            t0 = time.time()
            eval_result = self.evaluate_fn(eval_node.variant, opponents)
            timings["eval_ms"] = round((time.time() - t0) * 1000, 1)

            self._log("eval_end", eval_node.variant.variant_id,
                      elo_after=eval_result.elo_after,
                      wins=eval_result.wins, draws=eval_result.draws,
                      losses=eval_result.losses,
                      duration_ms=timings["eval_ms"])

            # 5. Backpropagate
            value = eval_result.elo_after
            # Normalise Elo to [0,1] range for MCTS
            normalised_value = 1.0 / (1.0 + math.exp(-(value - 1200.0) / 200.0))
            _backpropagate(eval_node, normalised_value, self.backup_rule)
            self._log("backprop", eval_node.variant.variant_id,
                      raw_value=value, normalised=round(normalised_value, 5))

            timings["total_ms"] = round((time.time() - t_start) * 1000, 1)
            self.iteration_timings.append(timings)

            return eval_result

        finally:
            # 6. Remove virtual loss
            vl_manager.remove()
            self._log("vl_release", leaf.variant.variant_id)

    def run(
        self,
        iterations: int | None = None,
        callback: Callable[[int, Optional[EvaluationResult]], None] | None = None,
    ) -> MCTSTree:
        """Run the full MCTS search for N iterations."""
        n = iterations or settings.mcts_iterations
        for i in range(n):
            self._iteration = i
            result = self.run_iteration()
            if callback:
                callback(i, result)
            logger.info(
                "Iteration %d/%d: tree_size=%d",
                i + 1,
                n,
                self.tree.size,
            )
        return self.tree
