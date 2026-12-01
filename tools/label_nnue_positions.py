"""Create a compact, Stockfish-labelled NNUE training dataset offline only."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_neural import FEATURE_COUNT  # noqa: E402

MAX_PIECES = 32
PADDING_FEATURE = FEATURE_COUNT


def feature_row(board: chess.Board) -> np.ndarray:
    """Encode the runtime sparse piece-square feature vector."""
    row = np.full(MAX_PIECES, PADDING_FEATURE, dtype=np.int64)
    for index, (square, piece) in enumerate(board.piece_map().items()):
        colour_offset = 6 if piece.color == chess.WHITE else 0
        row[index] = (colour_offset + piece.piece_type - 1) * 64 + square
    return row


def sample_fens(pgn_path: Path, max_games: int, seed: int) -> list[str]:
    """Select one reproducible non-terminal middlegame FEN per completed game."""
    random_source = random.Random(seed)
    fens: list[str] = []
    with pgn_path.open(encoding="utf-8", errors="replace") as handle:
        for _ in range(max_games):
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            if game.headers.get("Result") not in {"1-0", "0-1", "1/2-1/2"}:
                continue
            moves = list(game.mainline_moves())
            if len(moves) < 16:
                continue
            board = game.board()
            for move in moves[: random_source.randrange(8, min(len(moves) - 1, 80))]:
                board.push(move)
            if not board.is_game_over(claim_draw=True):
                fens.append(board.fen())
    return fens


def main() -> None:
    parser = argparse.ArgumentParser(description="Label Lichess positions with offline Stockfish")
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-games", type=int, default=10_000)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    arguments = parser.parse_args()
    if not arguments.pgn.is_file() or not arguments.stockfish.is_file():
        raise SystemExit("PGN or Stockfish executable not found")
    fens = sample_fens(arguments.pgn, arguments.max_games, arguments.seed)
    if not fens:
        raise SystemExit("no usable positions sampled")
    engine = chess.engine.SimpleEngine.popen_uci(str(arguments.stockfish))
    try:
        engine.configure({"Threads": 1, "Hash": 64})
        rows: list[np.ndarray] = []
        labels: list[int] = []
        for index, fen in enumerate(fens, start=1):
            board = chess.Board(fen)
            info = engine.analyse(board, chess.engine.Limit(depth=arguments.depth))
            score = info["score"].white().score(mate_score=1_000)
            if score is None:
                continue
            bounded = max(-1_000, min(1_000, score))
            rows.append(feature_row(board))
            labels.append(bounded)
            # Colour/rank mirroring makes the white-centric representation
            # anti-symmetric and removes game-result colour bias.
            rows.append(feature_row(board.mirror()))
            labels.append(-bounded)
            if index % 1_000 == 0:
                print(f"labelled {index}/{len(fens)} positions", flush=True)
    finally:
        engine.quit()
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        arguments.out,
        features=np.stack(rows),
        labels=np.asarray(labels, dtype=np.float32),
    )
    print(f"wrote {len(labels):,} labelled rows to {arguments.out}")


if __name__ == "__main__":
    main()
