"""Visualization utilities for Elo trajectories and tree heatmaps."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.models import EloState


def elo_trajectory_data(elo_state: EloState) -> Dict[str, List[float]]:
    """Extract per-variant Elo trajectories from history.

    Returns dict mapping variant_id -> list of Elo values over time.
    """
    trajectories: Dict[str, List[float]] = {}
    for entry in elo_state.history:
        for key in ("white_id", "black_id"):
            vid = entry[key]
            elo_key = "white_elo" if key == "white_id" else "black_elo"
            if vid not in trajectories:
                trajectories[vid] = []
            trajectories[vid].append(entry[elo_key])
    return trajectories


def plot_elo_trajectories(
    elo_state: EloState,
    output_path: str = "elo_trajectories.png",
    top_n: int = 10,
) -> Optional[str]:
    """Plot Elo trajectory for top-N variants. Returns path or None if matplotlib unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    data = elo_trajectory_data(elo_state)
    if not data:
        return None

    # Sort by final Elo, take top N
    final_elos = {vid: vals[-1] for vid, vals in data.items() if vals}
    top_ids = sorted(final_elos, key=final_elos.get, reverse=True)[:top_n]

    fig, ax = plt.subplots(figsize=(12, 6))
    for vid in top_ids:
        vals = data[vid]
        ax.plot(vals, label=vid[:8], alpha=0.7)

    ax.set_xlabel("Game #")
    ax.set_ylabel("Elo")
    ax.set_title("Elo Trajectories (Top Variants)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path
