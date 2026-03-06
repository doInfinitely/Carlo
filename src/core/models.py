"""Core Pydantic models and data containers for Carlo."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Architecture specification
# ---------------------------------------------------------------------------


class ArchSpec(BaseModel):
    """Describes a PreferenceNet architecture."""

    in_channels: int = 18
    trunk_channels: int = 64
    trunk_blocks: int = 4
    utility_hidden: int = 128
    value_head: bool = False


# ---------------------------------------------------------------------------
# Model variant
# ---------------------------------------------------------------------------


class ModelVariant(BaseModel):
    """A node in the MCTS tree: an architecture + serialised weights."""

    model_config = {"arbitrary_types_allowed": True}

    variant_id: str
    arch_spec: ArchSpec = Field(default_factory=ArchSpec)
    weights_path: Optional[str] = None
    parent_id: Optional[str] = None
    mutation_type: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Game result
# ---------------------------------------------------------------------------


class GameOutcome(str, Enum):
    WHITE_WIN = "white_win"
    BLACK_WIN = "black_win"
    DRAW = "draw"


class GameResult(BaseModel):
    white_id: str
    black_id: str
    outcome: GameOutcome
    num_moves: int = 0
    termination: str = "normal"
    pgn: Optional[str] = None


# ---------------------------------------------------------------------------
# Elo tracking
# ---------------------------------------------------------------------------


class EloState(BaseModel):
    """Thread-safe Elo ratings container (lock managed externally)."""

    ratings: Dict[str, float] = Field(default_factory=dict)
    game_counts: Dict[str, int] = Field(default_factory=dict)
    history: List[Dict[str, Any]] = Field(default_factory=list)

    def get_rating(self, variant_id: str, default: float = 1200.0) -> float:
        return self.ratings.get(variant_id, default)


# ---------------------------------------------------------------------------
# Evaluation result
# ---------------------------------------------------------------------------


class EvaluationResult(BaseModel):
    variant_id: str
    games_played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    elo_after: float = 1200.0
    game_results: List[GameResult] = Field(default_factory=list)

    @property
    def score(self) -> float:
        if self.games_played == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games_played


# ---------------------------------------------------------------------------
# Backup rule
# ---------------------------------------------------------------------------


class BackupRule(str, Enum):
    MAX = "max"
    MEAN = "mean"
    SOFTMAX = "softmax"


# ---------------------------------------------------------------------------
# Top-level run result
# ---------------------------------------------------------------------------


class RunResult(BaseModel):
    run_id: str
    completed: bool = False
    iterations_done: int = 0
    best_variant_id: Optional[str] = None
    best_elo: Optional[float] = None
    elo_state: EloState = Field(default_factory=EloState)
    tree_size: int = 0
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
