"""Orchestrator: run_flow(ArchSpec?) -> RunResult.

Mirrors The_Monte's run_flow() exactly in interface shape.
"""

from __future__ import annotations

import logging
import math
import tempfile
import time
import uuid
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import torch

from ..core.config import settings
from ..core.models import (
    ArchSpec,
    BackupRule,
    EloState,
    EvaluationResult,
    ModelVariant,
    RunResult,
)
from ..chess.elo import EloTracker
from ..models.builder import build_from_spec
from ..mutation.base import MutationRegistry
from ..mutation.weight_mutation import GaussianWeightMutation, LowRankWeightMutation
from ..mcts.tree import MCTSNode, MCTSTree
from ..mcts.parallel import ParallelExpander
from ..mcts.runner import MCTSRunner
from ..pipeline.evaluator import ParallelEvaluator
from ..viz import elo_trajectory_data
from ..api.tuning_advisor import compute_advice
from ..api.app import dashboard_state

logger = logging.getLogger(__name__)


def _try_register_arch_mutation(registry: MutationRegistry) -> None:
    """Attempt to register arch mutation if nissl is available."""
    try:
        from ..mutation.arch_mutation import ArchLatentMutation

        registry.register(ArchLatentMutation(), weight=settings.arch_mutation_prob)
    except Exception:
        logger.info("nissl not available, skipping arch mutations")


def _compute_win_rates(elo_state: EloState) -> Dict[str, float]:
    """Compute win rates per variant from game history."""
    wins: Dict[str, int] = {}
    total: Dict[str, int] = {}
    for entry in elo_state.history:
        wid = entry["white_id"]
        bid = entry["black_id"]
        outcome = entry["outcome"]
        for vid in (wid, bid):
            total[vid] = total.get(vid, 0) + 1
        if outcome == "white_win":
            wins[wid] = wins.get(wid, 0) + 1
        elif outcome == "black_win":
            wins[bid] = wins.get(bid, 0) + 1
        else:  # draw
            wins[wid] = wins.get(wid, 0) + 0.5
            wins[bid] = wins.get(bid, 0) + 0.5
    return {vid: wins.get(vid, 0) / total[vid] for vid in total if total[vid] > 0}


def _build_elo_distribution(ratings: Dict[str, float]) -> List[Dict[str, Any]]:
    """Build histogram buckets for Elo distribution."""
    if not ratings:
        return []
    values = list(ratings.values())
    lo = int(min(values) // 50) * 50
    hi = int(max(values) // 50 + 1) * 50
    buckets = []
    for edge in range(lo, hi + 1, 50):
        count = sum(1 for v in values if edge <= v < edge + 50)
        buckets.append({"label": f"{edge}-{edge+50}", "count": count})
    return buckets


def _build_tree_depth_histogram(tree: MCTSTree) -> List[Dict[str, Any]]:
    """Build depth histogram from tree nodes."""
    depths = Counter(node.depth for node in tree.all_nodes())
    if not depths:
        return []
    max_depth = max(depths.keys())
    return [{"depth": d, "count": depths.get(d, 0)} for d in range(max_depth + 1)]


def _compute_exploration_diagnostics(tree: MCTSTree, runner: MCTSRunner) -> Dict[str, Any]:
    """Compute exploration vs exploitation diagnostics for tuning."""
    nodes = tree.all_nodes()
    if not nodes:
        return {}

    # Exploration ratio: for each non-root node with visits, compute
    # what fraction of the PUCT score is exploration vs Q
    ucb_c = runner.ucb_c
    explore_ratios = []
    for node in nodes:
        if node.is_root or node.visit_count == 0:
            continue
        parent_n = node.parent.visit_count if node.parent else 1
        n_eff = node.visit_count + node.virtual_loss
        q_eff = node.q_value
        exploration = ucb_c * node.prior * math.sqrt(parent_n) / (1.0 + n_eff)
        total = abs(q_eff) + exploration
        if total > 0:
            explore_ratios.append(exploration / total)

    avg_explore_ratio = sum(explore_ratios) / len(explore_ratios) if explore_ratios else 0

    # Selection spread: Shannon entropy over depth-1 subtree roots
    # (which direct children of root are being visited?)
    if tree.root.children:
        child_visits = [c.visit_count for c in tree.root.children]
        total_visits = sum(child_visits) or 1
        probs = [v / total_visits for v in child_visits if v > 0]
        entropy = -sum(p * math.log2(p) for p in probs) if probs else 0
        max_entropy = math.log2(len(tree.root.children)) if len(tree.root.children) > 1 else 1
        normalised_entropy = entropy / max_entropy if max_entropy > 0 else 0
    else:
        entropy = 0
        normalised_entropy = 0

    # Visit concentration: what fraction of all visits go to the most-visited node
    all_visits = [n.visit_count for n in nodes if n.visit_count > 0]
    total_v = sum(all_visits) or 1
    max_v = max(all_visits) if all_visits else 0
    concentration = max_v / total_v

    # Per-iteration: recent events show which subtree was selected
    # Count distinct depth-1 ancestors selected in recent events
    recent_selections = set()
    for evt in runner.events[-20:]:
        if evt.event_type == "select":
            # Find depth-1 ancestor of selected node
            node = tree.get_node(evt.node_id)
            if node:
                ancestor = node
                while ancestor.parent and ancestor.parent.parent:
                    ancestor = ancestor.parent
                recent_selections.add(ancestor.variant.variant_id[:8])

    return {
        "avg_explore_ratio": round(avg_explore_ratio, 4),
        "subtree_entropy": round(entropy, 4),
        "normalised_entropy": round(normalised_entropy, 4),
        "visit_concentration": round(concentration, 4),
        "recent_distinct_subtrees": len(recent_selections),
        "total_subtrees": len(tree.root.children),
    }


def _push_dashboard_state(
    *,
    iteration: int,
    total_iterations: int,
    tree: MCTSTree,
    elo_tracker: EloTracker,
    runner: MCTSRunner,
    start_time: float,
    last_eval: Optional[EvaluationResult],
    variant_map: Dict[str, ModelVariant],
    status: str = "running",
    callback: Callable[[Dict[str, Any]], None],
) -> None:
    """Compute per-iteration snapshot and push to dashboard callback."""
    elo_snap = elo_tracker.get_snapshot()
    ratings = elo_snap.ratings
    game_counts = elo_snap.game_counts

    # Top 10 by Elo
    sorted_ratings = sorted(ratings.items(), key=lambda x: x[1], reverse=True)[:10]
    win_rates = _compute_win_rates(elo_snap)

    leaderboard = []
    for vid, elo in sorted_ratings:
        variant = variant_map.get(vid)
        leaderboard.append({
            "variant_id": vid,
            "elo": round(elo, 1),
            "games": game_counts.get(vid, 0),
            "win_rate": round(win_rates.get(vid, 0), 3),
            "mutation_type": variant.mutation_type if variant else None,
        })

    # Elo trajectories for top 10
    all_traj = elo_trajectory_data(elo_snap)
    top_ids = {vid for vid, _ in sorted_ratings}
    trajectories = {vid: vals for vid, vals in all_traj.items() if vid in top_ids}

    # Best variant
    best_elo = sorted_ratings[0][1] if sorted_ratings else None
    best_vid = sorted_ratings[0][0] if sorted_ratings else None

    # Last eval summary
    eval_summary = None
    if last_eval:
        eval_summary = {
            "variant_id": last_eval.variant_id,
            "elo_after": round(last_eval.elo_after, 1),
            "wins": last_eval.wins,
            "draws": last_eval.draws,
            "losses": last_eval.losses,
        }

    total_games = sum(game_counts.values()) // 2

    # Tree structure for visualization
    tree_data = tree.serialize(ucb_c=runner.ucb_c)

    # Recent events and iteration timings
    recent_events = runner.get_recent_events(200)
    iteration_timings = runner.iteration_timings[-50:]

    # Q vs N scatter data for all nodes
    q_vs_n = []
    for node in tree.all_nodes():
        q_vs_n.append({
            "id": node.variant.variant_id[:8],
            "q": round(node.q_value, 5),
            "n": node.visit_count,
            "depth": node.depth,
            "mutation": node.variant.mutation_type,
        })

    # Config snapshot for tuning context
    tuning_config = {
        "ucb_c": runner.ucb_c,
        "vl_n": runner.vl_n,
        "vl_w": MCTSNode.vl_w,
        "backup_rule": runner.backup_rule.value,
        "branch_factor": runner.expander.branch_factor,
    }

    # Exploration diagnostics
    exploration_diag = _compute_exploration_diagnostics(tree, runner)

    # Tuning advisor
    tuning_advice = compute_advice(
        exploration_diag=exploration_diag,
        tuning_config=tuning_config,
        q_vs_n=q_vs_n,
        iteration_timings=runner.iteration_timings[-50:],
        tree_size=tree.size,
        iteration=iteration,
        total_iterations=total_iterations,
    )

    callback({
        "status": status,
        "iteration": iteration,
        "total_iterations": total_iterations,
        "tree_size": tree.size,
        "total_games": total_games,
        "elapsed": round(time.time() - start_time, 1),
        "best_elo": best_elo,
        "best_variant_id": best_vid,
        "leaderboard": leaderboard,
        "elo_trajectories": trajectories,
        "elo_distribution": _build_elo_distribution(ratings),
        "tree_depth_histogram": _build_tree_depth_histogram(tree),
        "last_eval_summary": eval_summary,
        "tree_data": tree_data,
        "recent_events": recent_events,
        "iteration_timings": iteration_timings,
        "q_vs_n": q_vs_n,
        "tuning_config": tuning_config,
        "exploration_diag": exploration_diag,
        "tuning_advice": tuning_advice,
    })


def run_flow(
    arch_spec: ArchSpec | None = None,
    iterations: int | None = None,
    branch_factor: int | None = None,
    games_per_eval: int | None = None,
    num_workers: int | None = None,
    on_dashboard_update: Callable[[Dict[str, Any]], None] | None = None,
    get_tunable_config: Callable[[], Dict[str, float]] | None = None,
) -> RunResult:
    """Main entry point: run MCTS search over model variants.

    Args:
        arch_spec: Starting architecture. Uses defaults if None.
        iterations: Override mcts_iterations setting.
        branch_factor: Override branch_factor setting.
        games_per_eval: Override games_per_eval setting.
        num_workers: Override num_cpu_workers setting.
        on_dashboard_update: Optional callback receiving dashboard state dicts.
        get_tunable_config: Optional callable returning live-tunable params
            (ucb_c, vl_n, vl_w). Read each iteration to apply slider changes.

    Returns:
        RunResult with final Elo state and best variant.
    """
    run_id = str(uuid.uuid4())
    spec = arch_spec or ArchSpec(
        trunk_channels=settings.trunk_channels,
        trunk_blocks=settings.trunk_blocks,
    )

    # Build root model and save weights
    root_model = build_from_spec(spec)
    root_id = str(uuid.uuid4())
    root_weights = tempfile.mktemp(suffix=".pt", prefix=f"carlo_root_{root_id[:8]}_")
    torch.save(root_model.state_dict(), root_weights)

    root_variant = ModelVariant(
        variant_id=root_id,
        arch_spec=spec,
        weights_path=root_weights,
    )

    # Set up Elo tracker
    elo_tracker = EloTracker()

    # Set up mutation registry
    registry = MutationRegistry()
    registry.register(GaussianWeightMutation(), weight=1.0 - settings.arch_mutation_prob)
    registry.register(LowRankWeightMutation(), weight=(1.0 - settings.arch_mutation_prob) * 0.3)
    _try_register_arch_mutation(registry)

    # Set up tree
    tree = MCTSTree(root_variant)

    # Track all variants for leaderboard metadata
    variant_map: Dict[str, ModelVariant] = {root_id: root_variant}

    # Set up expander
    expander = ParallelExpander(
        registry=registry,
        branch_factor=branch_factor or settings.branch_factor,
        arch_mutation_prob=settings.arch_mutation_prob,
    )

    # Set up evaluator
    evaluator = ParallelEvaluator(
        elo_tracker=elo_tracker,
        num_workers=num_workers or settings.num_cpu_workers,
        games_per_eval=games_per_eval or settings.games_per_eval,
    )

    # Evaluation function for MCTS runner
    def evaluate_fn(candidate, opponents):
        result = evaluator.evaluate(candidate, opponents)
        # Push game PGNs to dashboard for the live game viewer
        if result.game_results:
            dashboard_state.add_games(
                [gr.model_dump() for gr in result.game_results]
            )
        return result

    # Set up and run MCTS
    runner = MCTSRunner(
        tree=tree,
        expander=expander,
        evaluate_fn=evaluate_fn,
        ucb_c=settings.ucb_c,
        backup_rule=BackupRule(settings.backup_rule),
    )

    rr = RunResult(run_id=run_id)
    start_time = time.time()

    try:
        n_iters = iterations or settings.mcts_iterations

        def on_iteration(i: int, result: EvaluationResult | None) -> None:
            rr.iterations_done = i + 1
            rr.tree_size = tree.size

            # Apply live-tunable config from dashboard sliders
            if get_tunable_config is not None:
                try:
                    cfg = get_tunable_config()
                    runner.ucb_c = cfg.get("ucb_c", runner.ucb_c)
                    runner.vl_n = cfg.get("vl_n", runner.vl_n)
                    MCTSNode.vl_w = cfg.get("vl_w", MCTSNode.vl_w)
                except Exception:
                    pass

            # Track new variants
            for node in tree.all_nodes():
                vid = node.variant.variant_id
                if vid not in variant_map:
                    variant_map[vid] = node.variant

            if on_dashboard_update is not None:
                try:
                    _push_dashboard_state(
                        iteration=i + 1,
                        total_iterations=n_iters,
                        tree=tree,
                        elo_tracker=elo_tracker,
                        runner=runner,
                        start_time=start_time,
                        last_eval=result,
                        variant_map=variant_map,
                        status="running",
                        callback=on_dashboard_update,
                    )
                except Exception:
                    logger.debug("Dashboard update failed", exc_info=True)

        runner.run(iterations=n_iters, callback=on_iteration)

        # Find best variant
        best_node = tree.best_by_value()
        if best_node:
            rr.best_variant_id = best_node.variant.variant_id
            rr.best_elo = elo_tracker.get_rating(best_node.variant.variant_id)

        rr.elo_state = elo_tracker.get_snapshot()
        rr.tree_size = tree.size
        rr.completed = True

        # Push completed state
        if on_dashboard_update is not None:
            try:
                _push_dashboard_state(
                    iteration=n_iters,
                    total_iterations=n_iters,
                    tree=tree,
                    elo_tracker=elo_tracker,
                    runner=runner,
                    start_time=start_time,
                    last_eval=None,
                    variant_map=variant_map,
                    status="completed",
                    callback=on_dashboard_update,
                )
            except Exception:
                logger.debug("Dashboard completed update failed", exc_info=True)

    except Exception as e:
        logger.exception("MCTS run failed")
        rr.error = str(e)
        rr.elo_state = elo_tracker.get_snapshot()

    return rr
