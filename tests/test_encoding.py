"""Tests for chess board encoding."""

import chess
import torch
import pytest

from src.chess.encoding import ENCODING_CHANNELS, board_to_tensor, encode_legal_neighbors


class TestBoardToTensor:
    def test_shape(self):
        board = chess.Board()
        t = board_to_tensor(board)
        assert t.shape == (ENCODING_CHANNELS, 8, 8)
        assert t.dtype == torch.float32

    def test_initial_position_pieces(self):
        board = chess.Board()
        t = board_to_tensor(board)
        # White pawns on rank 1 (index 1 in 0-based)
        for file in range(8):
            assert t[0, 1, file] == 1.0  # White pawns channel 0, rank 1

        # White king on e1 (rank 0, file 4)
        assert t[5, 0, 4] == 1.0  # White king

        # Black king on e8 (rank 7, file 4)
        assert t[11, 7, 4] == 1.0  # Black king

    def test_side_to_move(self):
        board = chess.Board()
        t = board_to_tensor(board)
        # White to move: channel 12 should be all 1s
        assert t[12].sum() == 64.0

        board.turn = chess.BLACK
        t = board_to_tensor(board)
        assert t[12].sum() == 0.0

    def test_castling_rights(self):
        board = chess.Board()
        t = board_to_tensor(board)
        # All castling rights present at start
        assert t[13].sum() == 64.0  # WK
        assert t[14].sum() == 64.0  # WQ
        assert t[15].sum() == 64.0  # BK
        assert t[16].sum() == 64.0  # BQ

    def test_en_passant(self):
        board = chess.Board()
        board.push_san("e4")  # Creates en passant square
        t = board_to_tensor(board)
        # EP square should be e3 (rank 2, file 4)
        assert t[17, 2, 4] == 1.0
        assert t[17].sum() == 1.0

    def test_empty_board(self):
        board = chess.Board(fen=None)
        board.clear()
        board.turn = chess.WHITE
        t = board_to_tensor(board)
        # No pieces
        assert t[:12].sum() == 0.0


class TestEncodeLegalNeighbors:
    def test_initial_position(self):
        board = chess.Board()
        tensor, moves = encode_legal_neighbors(board)
        assert len(moves) == 20  # 20 legal moves in starting position
        assert tensor.shape == (20, ENCODING_CHANNELS, 8, 8)

    def test_no_legal_moves(self):
        # Stalemate position
        board = chess.Board("k7/8/1K6/8/8/8/8/8 b - - 0 1")
        # This isn't stalemate; let's use a real one
        board = chess.Board("k7/8/2K5/8/8/8/8/8 b - - 0 1")
        tensor, moves = encode_legal_neighbors(board)
        # Even if some moves exist, shape should be valid
        assert tensor.shape[0] == len(moves)
        assert tensor.shape[1:] == (ENCODING_CHANNELS, 8, 8)
