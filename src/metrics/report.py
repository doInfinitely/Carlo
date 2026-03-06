"""Summary statistics from MCTS runs."""

from __future__ import annotations

from typing import Any, Dict, List

from ..core.models import EloState, RunResult


def summarise_run(result: RunResult) -> Dict[str, Any]:
    """Generate summary stats from a RunResult."""
    elo = result.elo_state
    ratings = list(elo.ratings.values())

    summary: Dict[str, Any] = {
        "run_id": result.run_id,
        "completed": result.completed,
        "iterations": result.iterations_done,
        "tree_size": result.tree_size,
        "best_variant_id": result.best_variant_id,
        "best_elo": result.best_elo,
        "num_variants_rated": len(ratings),
    }

    if ratings:
        summary["mean_elo"] = round(sum(ratings) / len(ratings), 1)
        summary["max_elo"] = round(max(ratings), 1)
        summary["min_elo"] = round(min(ratings), 1)
        summary["elo_spread"] = round(max(ratings) - min(ratings), 1)

    total_games = sum(elo.game_counts.values()) // 2  # each game counted twice
    summary["total_games"] = total_games

    return summary


def format_leaderboard(elo_state: EloState, top_n: int = 10) -> str:
    """Format a text leaderboard of top variants by Elo."""
    sorted_ratings = sorted(
        elo_state.ratings.items(), key=lambda x: x[1], reverse=True
    )[:top_n]

    lines = ["Rank  Variant ID        Elo    Games"]
    lines.append("-" * 50)
    for i, (vid, elo) in enumerate(sorted_ratings, 1):
        games = elo_state.game_counts.get(vid, 0)
        lines.append(f"{i:4d}  {vid[:16]:16s}  {elo:7.1f}  {games:5d}")

    return "\n".join(lines)
