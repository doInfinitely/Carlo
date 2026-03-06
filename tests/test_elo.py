"""Tests for Elo tracker."""

import pytest

from src.chess.elo import EloTracker
from src.core.models import GameOutcome, GameResult


class TestEloTracker:
    def test_initial_rating(self):
        tracker = EloTracker(initial_rating=1200.0)
        assert tracker.get_rating("new_player") == 1200.0

    def test_white_win_updates(self):
        tracker = EloTracker(k_factor=32.0, initial_rating=1200.0)
        result = GameResult(
            white_id="w", black_id="b",
            outcome=GameOutcome.WHITE_WIN,
        )
        rw, rb = tracker.update(result)
        assert rw > 1200.0
        assert rb < 1200.0
        assert rw + rb == pytest.approx(2400.0)  # Zero-sum

    def test_black_win_updates(self):
        tracker = EloTracker(k_factor=32.0, initial_rating=1200.0)
        result = GameResult(
            white_id="w", black_id="b",
            outcome=GameOutcome.BLACK_WIN,
        )
        rw, rb = tracker.update(result)
        assert rw < 1200.0
        assert rb > 1200.0

    def test_draw_no_change(self):
        """Equal-rated players drawing should produce no Elo change."""
        tracker = EloTracker(k_factor=32.0, initial_rating=1200.0)
        result = GameResult(
            white_id="w", black_id="b",
            outcome=GameOutcome.DRAW,
        )
        rw, rb = tracker.update(result)
        assert rw == pytest.approx(1200.0)
        assert rb == pytest.approx(1200.0)

    def test_multiple_games_accumulate(self):
        tracker = EloTracker(k_factor=32.0)
        for _ in range(5):
            tracker.update(GameResult(
                white_id="strong", black_id="weak",
                outcome=GameOutcome.WHITE_WIN,
            ))
        assert tracker.get_rating("strong") > tracker.get_rating("weak")
        assert tracker.state.game_counts["strong"] == 5

    def test_history_recorded(self):
        tracker = EloTracker()
        tracker.update(GameResult(
            white_id="a", black_id="b", outcome=GameOutcome.WHITE_WIN
        ))
        assert len(tracker.state.history) == 1
        assert tracker.state.history[0]["outcome"] == "white_win"

    def test_snapshot_is_copy(self):
        tracker = EloTracker()
        tracker.update(GameResult(
            white_id="a", black_id="b", outcome=GameOutcome.WHITE_WIN
        ))
        snap = tracker.get_snapshot()
        # Modify snapshot, original should be unaffected
        snap.ratings["a"] = 9999.0
        assert tracker.state.ratings["a"] != 9999.0

    def test_thread_safety(self):
        """Concurrent updates should not corrupt state."""
        import threading

        tracker = EloTracker()
        errors = []

        def play_games():
            try:
                for _ in range(100):
                    tracker.update(GameResult(
                        white_id="p1", black_id="p2",
                        outcome=GameOutcome.WHITE_WIN,
                    ))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=play_games) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert tracker.state.game_counts["p1"] == 400
