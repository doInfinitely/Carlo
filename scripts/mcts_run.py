"""CLI entry point for Carlo MCTS chess runs."""

from __future__ import annotations

import argparse
import logging
import sys

from src.core.models import ArchSpec
from src.metrics.report import format_leaderboard, summarise_run
from src.pipeline.orchestrator import run_flow


def main():
    parser = argparse.ArgumentParser(description="Carlo: MCTS over chess preference models")
    parser.add_argument("--iterations", type=int, default=20, help="MCTS iterations")
    parser.add_argument("--branch-factor", type=int, default=4, help="Children per expansion")
    parser.add_argument("--games-per-eval", type=int, default=4, help="Games per evaluation")
    parser.add_argument("--trunk-channels", type=int, default=64, help="Model trunk width")
    parser.add_argument("--trunk-blocks", type=int, default=4, help="Residual block count")
    parser.add_argument("--num-workers", type=int, default=14, help="CPU workers for games")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    parser.add_argument("--dashboard", action="store_true", help="Launch web dashboard")
    parser.add_argument("--dashboard-port", type=int, default=8000, help="Dashboard port (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    spec = ArchSpec(
        trunk_channels=args.trunk_channels,
        trunk_blocks=args.trunk_blocks,
    )

    # Dashboard setup
    dashboard_callback = None
    config_reader = None
    if args.dashboard:
        try:
            from src.api.app import dashboard_state, start_server

            thread = start_server(host="0.0.0.0", port=args.dashboard_port)
            if thread is not None:
                url = f"http://localhost:{args.dashboard_port}"
                print(f"Dashboard running at {url}")
                print(f"  Tree view + tuning: {url}/tree")
                if not args.no_browser:
                    import webbrowser
                    webbrowser.open(url + "/tree")
                dashboard_callback = dashboard_state.push_update
                config_reader = dashboard_state.get_tunable
            else:
                print("Warning: Could not start dashboard (missing dependencies?)", file=sys.stderr)
        except ImportError:
            print("Warning: Dashboard requires fastapi, uvicorn, sse-starlette. "
                  "Install with: pip install fastapi uvicorn sse-starlette", file=sys.stderr)

    print(f"Starting Carlo MCTS run: {args.iterations} iterations, "
          f"branch_factor={args.branch_factor}, games_per_eval={args.games_per_eval}")

    result = run_flow(
        arch_spec=spec,
        iterations=args.iterations,
        branch_factor=args.branch_factor,
        games_per_eval=args.games_per_eval,
        num_workers=args.num_workers,
        on_dashboard_update=dashboard_callback,
        get_tunable_config=config_reader,
    )

    summary = summarise_run(result)
    print("\n=== Run Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    if result.elo_state.ratings:
        print(f"\n{format_leaderboard(result.elo_state)}")

    if result.error:
        print(f"\nError: {result.error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
