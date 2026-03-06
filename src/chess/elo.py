"""Thread-safe Elo tracker with configurable K-factor."""

from __future__ import annotations

import threading

from ..core.config import settings
from ..core.models import EloState, GameOutcome, GameResult


class EloTracker:
    """Thread-safe wrapper around EloState."""

    def __init__(
        self,
        k_factor: float | None = None,
        initial_rating: float | None = None,
    ):
        self.k_factor = k_factor or settings.elo_k_factor
        self.initial_rating = initial_rating or settings.elo_initial
        self.state = EloState()
        self._lock = threading.Lock()

    def _ensure_player(self, variant_id: str) -> None:
        if variant_id not in self.state.ratings:
            self.state.ratings[variant_id] = self.initial_rating
            self.state.game_counts[variant_id] = 0

    def _expected(self, ra: float, rb: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def update(self, result: GameResult) -> tuple[float, float]:
        """Update Elo ratings from a game result. Returns (new_white, new_black)."""
        with self._lock:
            self._ensure_player(result.white_id)
            self._ensure_player(result.black_id)

            rw = self.state.ratings[result.white_id]
            rb = self.state.ratings[result.black_id]

            ew = self._expected(rw, rb)
            eb = self._expected(rb, rw)

            if result.outcome == GameOutcome.WHITE_WIN:
                sw, sb = 1.0, 0.0
            elif result.outcome == GameOutcome.BLACK_WIN:
                sw, sb = 0.0, 1.0
            else:
                sw, sb = 0.5, 0.5

            new_rw = rw + self.k_factor * (sw - ew)
            new_rb = rb + self.k_factor * (sb - eb)

            self.state.ratings[result.white_id] = new_rw
            self.state.ratings[result.black_id] = new_rb
            self.state.game_counts[result.white_id] += 1
            self.state.game_counts[result.black_id] += 1
            self.state.history.append(
                {
                    "white_id": result.white_id,
                    "black_id": result.black_id,
                    "outcome": result.outcome.value,
                    "white_elo": new_rw,
                    "black_elo": new_rb,
                }
            )

            return new_rw, new_rb

    def get_rating(self, variant_id: str) -> float:
        with self._lock:
            return self.state.ratings.get(variant_id, self.initial_rating)

    def get_snapshot(self) -> EloState:
        with self._lock:
            return self.state.model_copy(deep=True)
