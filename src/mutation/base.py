"""MutationRegistry: weighted sampling of mutation operators."""

from __future__ import annotations

import random
from typing import Dict, List

from ..core.interfaces import MutationOperator
from ..core.models import ModelVariant


class MutationRegistry:
    """Registry of weighted mutation operators for sampling."""

    def __init__(self) -> None:
        self._operators: List[MutationOperator] = []
        self._weights: List[float] = []

    def register(self, operator: MutationOperator, weight: float = 1.0) -> None:
        self._operators.append(operator)
        self._weights.append(weight)

    def sample(self) -> MutationOperator:
        """Sample a single operator according to weights."""
        if not self._operators:
            raise RuntimeError("No mutation operators registered")
        return random.choices(self._operators, weights=self._weights, k=1)[0]

    def mutate(self, parent: ModelVariant) -> ModelVariant:
        """Sample an operator and apply it."""
        op = self.sample()
        return op.mutate(parent)

    @property
    def operators(self) -> List[MutationOperator]:
        return list(self._operators)

    @property
    def weights(self) -> Dict[str, float]:
        return {op.name: w for op, w in zip(self._operators, self._weights)}
