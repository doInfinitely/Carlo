"""Baseline: play random model variants against each other to establish Elo baseline."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import uuid

import torch

from src.chess.elo import EloTracker
from src.chess.engine import play_game
from src.core.models import ArchSpec, ModelVariant
from src.metrics.report import format_leaderboard
from src.models.builder import build_from_spec


def main():
    parser = argparse.ArgumentParser(description="Baseline random model Elo")
    parser.add_argument("--num-models", type=int, default=8, help="Number of random models")
    parser.add_argument("--games-per-pair", type=int, default=2, help="Games per pairing")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    spec = ArchSpec(trunk_channels=32, trunk_blocks=2)
    elo_tracker = EloTracker()

    # Create random models
    variants = []
    for i in range(args.num_models):
        model = build_from_spec(spec)
        vid = str(uuid.uuid4())
        path = tempfile.mktemp(suffix=".pt", prefix=f"baseline_{vid[:8]}_")
        torch.save(model.state_dict(), path)
        variants.append(ModelVariant(
            variant_id=vid, arch_spec=spec, weights_path=path,
        ))
        print(f"Model {i}: {vid[:8]}")

    # Round-robin games
    total = 0
    for i, white in enumerate(variants):
        for j, black in enumerate(variants):
            if i == j:
                continue
            for _ in range(args.games_per_pair):
                result = play_game(white, black, temperature=1.0, max_moves=100)
                elo_tracker.update(result)
                total += 1
                if total % 10 == 0:
                    print(f"  Played {total} games...")

    print(f"\n=== Baseline: {total} games played ===")
    print(format_leaderboard(elo_tracker.state))


if __name__ == "__main__":
    sys.exit(main() or 0)
