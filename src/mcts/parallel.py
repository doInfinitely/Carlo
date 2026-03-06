"""ParallelExpander and VirtualLossManager for concurrent MCTS expansion."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from ..core.config import settings
from ..core.models import ModelVariant
from ..mutation.base import MutationRegistry
from .tree import MCTSNode

logger = logging.getLogger(__name__)


class VirtualLossManager:
    """Context manager for applying and removing virtual loss along a path."""

    def __init__(self, path: List[MCTSNode], vl_n: float | None = None):
        self.path = path
        self.vl_n = vl_n or settings.vl_n

    def apply(self) -> None:
        for node in self.path:
            node.apply_virtual_loss(self.vl_n)

    def remove(self) -> None:
        for node in self.path:
            node.remove_virtual_loss(self.vl_n)

    def __enter__(self):
        self.apply()
        return self

    def __exit__(self, *args):
        self.remove()


def _get_path_to_root(node: MCTSNode) -> List[MCTSNode]:
    """Collect nodes from leaf to root."""
    path = []
    current = node
    while current is not None:
        path.append(current)
        current = current.parent
    return path


class ParallelExpander:
    """Expand an MCTS leaf by running arch and weight mutations in parallel.

    Uses separate ThreadPoolExecutors for arch and weight mutations since
    PyTorch/CUDA releases the GIL, making threads effective for GPU work.
    """

    def __init__(
        self,
        registry: MutationRegistry,
        branch_factor: int | None = None,
        arch_mutation_prob: float | None = None,
    ):
        self.registry = registry
        self.branch_factor = branch_factor or settings.branch_factor
        self.arch_prob = arch_mutation_prob or settings.arch_mutation_prob

    def expand(self, leaf: MCTSNode) -> List[MCTSNode]:
        """Generate branch_factor children for the given leaf node.

        Arch and weight mutations run in parallel via ThreadPool.
        Returns the list of new child nodes.
        """
        parent_variant = leaf.variant
        import random

        # Decide which children are arch vs weight mutations
        n_arch = sum(
            1 for _ in range(self.branch_factor)
            if random.random() < self.arch_prob
        )
        n_weight = self.branch_factor - n_arch

        children: List[ModelVariant] = []
        futures = []

        # Use thread pools for parallel mutation
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="arch") as arch_pool, \
             ThreadPoolExecutor(max_workers=2, thread_name_prefix="weight") as weight_pool:

            # Submit arch mutations
            for _ in range(n_arch):
                # Try to find an arch operator, fall back to any
                arch_ops = [
                    op for op in self.registry.operators
                    if "arch" in op.name.lower()
                ]
                if arch_ops:
                    op = random.choice(arch_ops)
                else:
                    op = self.registry.sample()
                futures.append(arch_pool.submit(op.mutate, parent_variant))

            # Submit weight mutations
            for _ in range(n_weight):
                weight_ops = [
                    op for op in self.registry.operators
                    if "weight" in op.name.lower()
                ]
                if weight_ops:
                    op = random.choice(weight_ops)
                else:
                    op = self.registry.sample()
                futures.append(weight_pool.submit(op.mutate, parent_variant))

            # Collect results
            for future in as_completed(futures):
                try:
                    child_variant = future.result()
                    children.append(child_variant)
                except Exception:
                    logger.exception("Mutation failed")

        # Add children to tree
        new_nodes = []
        prior = 1.0 / max(len(children), 1)
        for variant in children:
            node = leaf.add_child(variant, prior=prior)
            new_nodes.append(node)

        return new_nodes
