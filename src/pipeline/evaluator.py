"""ParallelEvaluator: ProcessPoolExecutor for CPU-bound chess games."""

from __future__ import annotations

import logging
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List

from ..core.config import settings
from ..core.models import EvaluationResult, GameOutcome, GameResult, ModelVariant
from ..chess.elo import EloTracker

logger = logging.getLogger(__name__)

# Use 'spawn' context to avoid fork-related deadlocks with CUDA/threads
_mp_ctx = multiprocessing.get_context("spawn")


class ParallelEvaluator:
    """Evaluate model variants by playing chess games in parallel.

    Uses ProcessPoolExecutor since python-chess is CPU-bound pure Python
    under the GIL — process parallelism gives true concurrency on 16 cores.
    """

    def __init__(
        self,
        elo_tracker: EloTracker,
        num_workers: int | None = None,
        games_per_eval: int | None = None,
        temperature: float | None = None,
        max_moves: int | None = None,
    ):
        self.elo_tracker = elo_tracker
        self.num_workers = num_workers or settings.num_cpu_workers
        self.games_per_eval = games_per_eval or settings.games_per_eval
        self.temperature = temperature or settings.softmax_temperature
        self.max_moves = max_moves or settings.max_game_moves

    def evaluate(
        self,
        candidate: ModelVariant,
        opponents: List[ModelVariant],
    ) -> EvaluationResult:
        """Play games_per_eval games (half as white, half as black) and update Elo."""
        if not opponents:
            return EvaluationResult(variant_id=candidate.variant_id)

        # Build game pairings: alternate white/black
        pairings = []
        for i in range(self.games_per_eval):
            opp = opponents[i % len(opponents)]
            if i % 2 == 0:
                pairings.append((candidate, opp))  # candidate is white
            else:
                pairings.append((opp, candidate))  # candidate is black

        game_results: List[GameResult] = []

        # Import worker from standalone module (absolute imports for subprocess)
        from src.pipeline._game_worker import play_game_worker

        with ProcessPoolExecutor(
            max_workers=min(self.num_workers, len(pairings)),
            mp_context=_mp_ctx,
        ) as pool:
            futures = {}
            for white, black in pairings:
                f = pool.submit(
                    play_game_worker,
                    white.model_dump(),
                    black.model_dump(),
                    self.temperature,
                    self.max_moves,
                )
                futures[f] = (white.variant_id, black.variant_id)

            for future in as_completed(futures):
                try:
                    result_dict = future.result()
                    result = GameResult(**result_dict)
                    game_results.append(result)
                    self.elo_tracker.update(result)
                except Exception:
                    logger.exception("Game failed")

        # Tally results for candidate
        wins = draws = losses = 0
        for gr in game_results:
            if gr.outcome == GameOutcome.WHITE_WIN:
                if gr.white_id == candidate.variant_id:
                    wins += 1
                else:
                    losses += 1
            elif gr.outcome == GameOutcome.BLACK_WIN:
                if gr.black_id == candidate.variant_id:
                    wins += 1
                else:
                    losses += 1
            else:
                draws += 1

        return EvaluationResult(
            variant_id=candidate.variant_id,
            games_played=len(game_results),
            wins=wins,
            draws=draws,
            losses=losses,
            elo_after=self.elo_tracker.get_rating(candidate.variant_id),
            game_results=game_results,
        )
