"""Protocol interfaces for pluggable components.

All runtime dependencies are coded against these protocols so concrete
implementations can be swapped without changing pipeline code.
"""

from __future__ import annotations

from typing import Dict, List, Protocol, Tuple

import torch

from .models import EloState, EvaluationResult, GameResult, ModelVariant


class PreferenceModel(Protocol):
    """Scores chess positions represented as (18, 8, 8) tensors."""

    def score_neighbors(self, boards: torch.Tensor) -> torch.Tensor:
        """Score a batch of board tensors. Returns raw utility scalars."""
        ...

    def state_dict(self) -> Dict[str, torch.Tensor]:
        ...

    def load_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        ...


class GameEngine(Protocol):
    """Plays a single chess game between two preference models."""

    def play_game(
        self,
        white: ModelVariant,
        black: ModelVariant,
        temperature: float,
        max_moves: int,
    ) -> GameResult:
        ...


class MutationOperator(Protocol):
    """Produces a child ModelVariant from a parent."""

    @property
    def name(self) -> str:
        ...

    def mutate(self, parent: ModelVariant) -> ModelVariant:
        ...


class Evaluator(Protocol):
    """Evaluates a model variant by playing games, returning Elo delta."""

    def evaluate(
        self,
        candidate: ModelVariant,
        opponents: List[ModelVariant],
        elo_state: EloState,
    ) -> EvaluationResult:
        ...
