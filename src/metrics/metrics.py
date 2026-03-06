"""JSONL per-iteration logging."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional


class IterationLogger:
    """Append JSONL records for each MCTS iteration."""

    def __init__(self, log_path: str | Path = "carlo_log.jsonl"):
        self.log_path = Path(log_path)
        self._start_time = time.time()

    def log(
        self,
        iteration: int,
        tree_size: int,
        best_elo: Optional[float] = None,
        best_variant_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        record = {
            "iteration": iteration,
            "elapsed_s": round(time.time() - self._start_time, 2),
            "tree_size": tree_size,
            "best_elo": best_elo,
            "best_variant_id": best_variant_id,
        }
        if extra:
            record.update(extra)

        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def read_log(self) -> list[Dict[str, Any]]:
        if not self.log_path.exists():
            return []
        records = []
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
