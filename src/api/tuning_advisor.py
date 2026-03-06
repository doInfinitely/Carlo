"""Tuning advisor: analyzes MCTS diagnostics and produces actionable parameter guidance.

Reads exploration diagnostics, Q-vs-N distribution, iteration timings, and current
config to emit ranked recommendations with severity, direction, and rationale.
"""

from __future__ import annotations

from typing import Any, Dict, List


# Severity levels for recommendations
CRITICAL = "critical"  # Actively hurting search quality
WARNING = "warning"    # Suboptimal, should address soon
INFO = "info"          # Suggestion for marginal improvement
OK = "ok"              # Things that look good (shown for confidence)


def _rec(param: str, direction: str, severity: str, short: str, detail: str) -> Dict[str, str]:
    return {
        "param": param,
        "direction": direction,   # "increase", "decrease", "keep", or ""
        "severity": severity,
        "short": short,
        "detail": detail,
    }


def compute_advice(
    exploration_diag: Dict[str, Any],
    tuning_config: Dict[str, Any],
    q_vs_n: List[Dict[str, Any]],
    iteration_timings: List[Dict[str, Any]],
    tree_size: int = 0,
    iteration: int = 0,
    total_iterations: int = 0,
) -> List[Dict[str, str]]:
    """Analyze current MCTS state and return tuning recommendations.

    Returns a list of recommendation dicts sorted by severity (critical first).
    """
    recs: List[Dict[str, str]] = []

    if not exploration_diag or iteration < 2:
        recs.append(_rec("", "", INFO, "Collecting data",
                         "Need at least 2 iterations before tuning advice is meaningful."))
        return recs

    ucb_c = tuning_config.get("ucb_c", 1.25)
    vl_n = tuning_config.get("vl_n", 1.0)
    vl_w = tuning_config.get("vl_w", 1.0)

    explore_ratio = exploration_diag.get("avg_explore_ratio", 0.5)
    norm_entropy = exploration_diag.get("normalised_entropy", 0.5)
    concentration = exploration_diag.get("visit_concentration", 0.0)
    distinct_subtrees = exploration_diag.get("recent_distinct_subtrees", 0)
    total_subtrees = exploration_diag.get("total_subtrees", 0)

    # ── UCB_C: exploration vs exploitation balance ──────────────────────

    if explore_ratio > 0.80:
        recs.append(_rec("ucb_c", "decrease", CRITICAL,
            "Exploration dominates",
            f"Explore ratio is {explore_ratio:.0%} — the exploration bonus overwhelms Q values. "
            f"The search is essentially random. Reduce ucb_c (currently {ucb_c:.2f}) "
            f"to let proven branches receive more visits. Try {max(0.1, ucb_c * 0.5):.2f}."))
    elif explore_ratio > 0.65:
        recs.append(_rec("ucb_c", "decrease", WARNING,
            "Over-exploring",
            f"Explore ratio is {explore_ratio:.0%} — search leans toward breadth over depth. "
            f"Good early on, but if you're past iteration {iteration}/{total_iterations}, "
            f"consider reducing ucb_c from {ucb_c:.2f} to ~{max(0.1, ucb_c * 0.7):.2f}."))
    elif explore_ratio < 0.15:
        recs.append(_rec("ucb_c", "increase", CRITICAL,
            "Exploitation trap",
            f"Explore ratio is only {explore_ratio:.0%} — search is locked onto early winners "
            f"and ignoring alternatives. Increase ucb_c from {ucb_c:.2f} to ~{ucb_c * 2.0:.2f} "
            f"to force exploration of untested branches."))
    elif explore_ratio < 0.30:
        recs.append(_rec("ucb_c", "increase", WARNING,
            "Under-exploring",
            f"Explore ratio is {explore_ratio:.0%} — search may be converging prematurely. "
            f"Consider bumping ucb_c from {ucb_c:.2f} to ~{ucb_c * 1.5:.2f}."))
    else:
        recs.append(_rec("ucb_c", "keep", OK,
            "Balanced exploration",
            f"Explore ratio is {explore_ratio:.0%} — healthy balance between exploitation and exploration."))

    # ── Spread: are we dogpiling or too scattered? ─────────────────────

    if total_subtrees >= 2:
        if norm_entropy < 0.2 and concentration > 0.6:
            recs.append(_rec("ucb_c", "increase", CRITICAL,
                "Dogpiling",
                f"Normalised entropy is {norm_entropy:.2f} and {concentration:.0%} of visits go to one subtree. "
                f"Workers are piling into the same branch. Increase ucb_c or increase vl_w "
                f"to push selection toward undervisited regions."))
        elif norm_entropy < 0.4:
            recs.append(_rec("ucb_c", "increase", WARNING,
                "Low subtree spread",
                f"Normalised entropy is {norm_entropy:.2f} — search is concentrating on few subtrees. "
                f"This might be fine if one branch is clearly best, but check Q values to confirm."))
        elif norm_entropy > 0.95:
            recs.append(_rec("ucb_c", "decrease", INFO,
                "Very spread out",
                f"Normalised entropy is {norm_entropy:.2f} — visits are almost uniformly spread. "
                f"If this persists late in the run, reduce ucb_c to focus on winners."))
        else:
            recs.append(_rec("", "keep", OK,
                "Good subtree spread",
                f"Normalised entropy is {norm_entropy:.2f} — healthy distribution across subtrees."))

    # ── VL_W: virtual loss reward penalty ──────────────────────────────

    if vl_w < 0.1 and concentration > 0.5:
        recs.append(_rec("vl_w", "increase", WARNING,
            "VL too weak (W)",
            f"vl_w={vl_w:.1f} with high visit concentration ({concentration:.0%}). "
            f"Virtual loss isn't deterring repeat selection. Try vl_w={max(0.5, vl_w + 0.5):.1f}."))
    elif vl_w > 2.5 and norm_entropy > 0.9:
        recs.append(_rec("vl_w", "decrease", WARNING,
            "VL too strong (W)",
            f"vl_w={vl_w:.1f} with very high entropy ({norm_entropy:.2f}). "
            f"VL is scattering selection too much. Try vl_w={max(0.1, vl_w * 0.5):.1f}."))

    # ── VL_N: virtual loss visit inflation ─────────────────────────────

    if vl_n > 2.0 and explore_ratio < 0.2:
        recs.append(_rec("vl_n", "decrease", WARNING,
            "VL inflating N too much",
            f"vl_n={vl_n:.1f} is making visited nodes look over-explored, "
            f"suppressing the exploration bonus. Try vl_n={max(0.1, vl_n * 0.5):.1f}."))

    # ── Q vs N patterns ────────────────────────────────────────────────

    if q_vs_n and len(q_vs_n) >= 4:
        # Count nodes with N=1 and high Q (promising but abandoned)
        high_q_low_n = [p for p in q_vs_n if p["n"] <= 1 and p["q"] > 0.55]
        total_nonroot = [p for p in q_vs_n if p["n"] >= 0]
        frac_abandoned = len(high_q_low_n) / max(len(total_nonroot), 1)

        if frac_abandoned > 0.4:
            recs.append(_rec("ucb_c", "decrease", WARNING,
                "Winners not re-tested",
                f"{len(high_q_low_n)} nodes have Q>0.55 but only 1 visit — "
                f"promising variants are being abandoned for new exploration. "
                f"Reduce ucb_c to revisit them."))

        # Check if any node has disproportionate visits
        if total_nonroot:
            visits = sorted([p["n"] for p in total_nonroot], reverse=True)
            if len(visits) >= 2 and visits[0] > 0 and visits[1] > 0:
                top_ratio = visits[0] / visits[1]
                if top_ratio > 5 and visits[0] > 5:
                    recs.append(_rec("ucb_c", "increase", INFO,
                        "One node dominates visits",
                        f"Top node has {visits[0]} visits vs {visits[1]} for runner-up "
                        f"(ratio {top_ratio:.1f}x). This could be correct if it's the "
                        f"clear winner, or a sign ucb_c is too low."))

    # ── Timing analysis ────────────────────────────────────────────────

    if iteration_timings and len(iteration_timings) >= 2:
        recent = iteration_timings[-5:]
        avg_eval = sum(t.get("eval_ms", 0) for t in recent) / len(recent)
        avg_total = sum(t.get("total_ms", 0) for t in recent) / len(recent)
        eval_frac = avg_eval / max(avg_total, 1)

        if eval_frac > 0.95:
            recs.append(_rec("", "", INFO,
                "Eval-bound",
                f"Evaluation takes {eval_frac:.0%} of iteration time ({avg_eval:.0f}ms / {avg_total:.0f}ms). "
                f"Selection and expansion are fast — parameter changes take effect instantly. "
                f"To speed up overall: reduce games_per_eval or increase num_workers."))

    # ── Phase-based advice ─────────────────────────────────────────────

    if total_iterations > 0:
        progress = iteration / total_iterations
        if progress < 0.25:
            recs.append(_rec("", "", INFO,
                "Early phase",
                f"Run is {progress:.0%} complete. Higher exploration (ucb_c) is "
                f"appropriate now to map the search space. Don't optimize prematurely."))
        elif progress > 0.75:
            recs.append(_rec("", "", INFO,
                "Late phase",
                f"Run is {progress:.0%} complete. Consider reducing ucb_c to "
                f"concentrate remaining budget on the most promising branches."))

    # Sort: critical first, then warning, info, ok
    severity_order = {CRITICAL: 0, WARNING: 1, INFO: 2, OK: 3}
    recs.sort(key=lambda r: severity_order.get(r["severity"], 4))

    return recs
