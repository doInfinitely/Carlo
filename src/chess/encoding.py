"""Board -> (18, 8, 8) tensor encoding via python-chess.

Channels 0-5:   White P, N, B, R, Q, K
Channels 6-11:  Black P, N, B, R, Q, K
Channel 12:     Side to move (1.0 = white)
Channels 13-16: Castling rights (WK, WQ, BK, BQ)
Channel 17:     En-passant target square
"""

from __future__ import annotations

import chess
import torch

ENCODING_CHANNELS = 18

# Piece type to channel offset: chess.PAWN=1 .. chess.KING=6
_PIECE_OFFSET = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """Encode a python-chess Board as an (18, 8, 8) float32 tensor."""
    tensor = torch.zeros(ENCODING_CHANNELS, 8, 8, dtype=torch.float32)

    # Channels 0-11: piece placement
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue
        rank = chess.square_rank(square)
        file = chess.square_file(square)
        offset = _PIECE_OFFSET[piece.piece_type]
        if piece.color == chess.WHITE:
            tensor[offset, rank, file] = 1.0
        else:
            tensor[6 + offset, rank, file] = 1.0

    # Channel 12: side to move
    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    # Channels 13-16: castling rights
    if board.has_kingside_castling_rights(chess.WHITE):
        tensor[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        tensor[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        tensor[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        tensor[16, :, :] = 1.0

    # Channel 17: en-passant square
    if board.ep_square is not None:
        rank = chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)
        tensor[17, rank, file] = 1.0

    return tensor


def encode_legal_neighbors(board: chess.Board) -> tuple[torch.Tensor, list[chess.Move]]:
    """Encode all legal next positions as a batch tensor.

    Returns (N, 18, 8, 8) tensor and the corresponding move list.
    """
    moves = list(board.legal_moves)
    if not moves:
        return torch.zeros(0, ENCODING_CHANNELS, 8, 8), moves

    tensors = []
    for move in moves:
        board.push(move)
        tensors.append(board_to_tensor(board))
        board.pop()

    return torch.stack(tensors), moves
