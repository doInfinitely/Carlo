"""Export collected game PGNs to docs/games.json for the web viewer."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def export_from_results(results_path: str, output: str = "docs/games.json") -> int:
    """Read a JSON file containing EvaluationResults and extract PGNs.

    The input can be:
    - A JSON array of EvaluationResult dicts
    - A JSON object with a "game_results" key
    - A JSON array of GameResult dicts (each with a "pgn" field)
    """
    data = json.loads(Path(results_path).read_text())

    pgns: list[str] = []

    if isinstance(data, list):
        for item in data:
            _collect_pgns(item, pgns)
    elif isinstance(data, dict):
        _collect_pgns(data, pgns)

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pgns, indent=2))
    print(f"Exported {len(pgns)} games to {out}")
    return len(pgns)


def _collect_pgns(obj: dict, pgns: list[str]) -> None:
    if "pgn" in obj and obj["pgn"]:
        pgns.append(obj["pgn"])
    for key in ("game_results", "results"):
        if key in obj and isinstance(obj[key], list):
            for item in obj[key]:
                _collect_pgns(item, pgns)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.export_games <results.json> [output.json]")
        print("       Extracts PGN strings from evaluation results into docs/games.json")
        sys.exit(1)
    out = sys.argv[2] if len(sys.argv) > 2 else "docs/games.json"
    export_from_results(sys.argv[1], out)
