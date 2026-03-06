"""Game loop: encode neighbor positions, model scores, softmax sample, play to terminal."""

from __future__ import annotations

import chess
import chess.pgn
import torch
import torch.nn.functional as F

from ..core.models import GameOutcome, GameResult, ModelVariant
from .encoding import encode_legal_neighbors


def _load_model(variant: ModelVariant):
    """Load a PreferenceNet from a variant's weights path."""
    from ..models.builder import build_from_spec

    model = build_from_spec(variant.arch_spec)
    if variant.weights_path is not None:
        state = torch.load(variant.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    model.eval()
    return model


def _select_move(
    model: torch.nn.Module,
    board: chess.Board,
    temperature: float,
) -> chess.Move | None:
    """Select a move by scoring legal neighbors and sampling from softmax."""
    neighbor_tensor, moves = encode_legal_neighbors(board)
    if len(moves) == 0:
        return None

    with torch.no_grad():
        scores = model.score_neighbors(neighbor_tensor)  # (N,)

    if temperature <= 0:
        idx = scores.argmax().item()
    else:
        probs = F.softmax(scores / temperature, dim=0)
        idx = torch.multinomial(probs, 1).item()

    return moves[idx]


def play_game(
    white: ModelVariant,
    black: ModelVariant,
    temperature: float = 1.0,
    max_moves: int = 200,
) -> GameResult:
    """Play a full chess game between two model variants."""
    white_model = _load_model(white)
    black_model = _load_model(black)

    board = chess.Board()
    num_moves = 0

    while not board.is_game_over() and num_moves < max_moves:
        current_model = white_model if board.turn == chess.WHITE else black_model
        move = _select_move(current_model, board, temperature)
        if move is None:
            break
        board.push(move)
        num_moves += 1

    # Determine outcome
    result = board.result()
    if result == "1-0":
        outcome = GameOutcome.WHITE_WIN
    elif result == "0-1":
        outcome = GameOutcome.BLACK_WIN
    else:
        outcome = GameOutcome.DRAW

    termination = "normal"
    if board.is_checkmate():
        termination = "checkmate"
    elif board.is_stalemate():
        termination = "stalemate"
    elif board.is_insufficient_material():
        termination = "insufficient_material"
    elif board.can_claim_threefold_repetition():
        termination = "threefold_repetition"
    elif board.can_claim_fifty_moves():
        termination = "fifty_moves"
    elif num_moves >= max_moves:
        termination = "max_moves"

    # Build PGN string
    game_obj = chess.pgn.Game.from_board(board)
    game_obj.headers["White"] = white.variant_id
    game_obj.headers["Black"] = black.variant_id
    game_obj.headers["Result"] = board.result()
    game_obj.headers["Termination"] = termination
    pgn_str = str(game_obj)

    return GameResult(
        white_id=white.variant_id,
        black_id=black.variant_id,
        outcome=outcome,
        num_moves=num_moves,
        termination=termination,
        pgn=pgn_str,
    )
