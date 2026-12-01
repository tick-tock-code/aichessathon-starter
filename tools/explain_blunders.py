"""Print deeper Stockfish lines for selected rows from a rated-game analysis CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import chess
import chess.engine


def san_line(board: chess.Board, moves: list[chess.Move], limit: int = 8) -> str:
    copy = board.copy(stack=False)
    sans: list[str] = []
    for move in moves[:limit]:
        if move not in copy.legal_moves:
            break
        sans.append(copy.san(move))
        copy.push(move)
    return " ".join(sans)


def mover_score(info: dict[str, object], colour: chess.Color) -> int:
    score = info["score"]
    assert isinstance(score, chess.engine.PovScore)
    value = score.pov(colour).score(mate_score=100_000)
    return 0 if value is None else value


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain selected rated-game blunders")
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--positions", required=True, help="Comma-separated round:move pairs")
    parser.add_argument("--depth", type=int, default=16)
    arguments = parser.parse_args()
    wanted = {
        tuple(int(part) for part in item.split(":")) for item in arguments.positions.split(",")
    }
    with arguments.analysis.open(encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if (int(row["round"]), int(row["move_number"])) in wanted
        ]
    engine = chess.engine.SimpleEngine.popen_uci(str(arguments.stockfish))
    try:
        engine.configure({"Threads": 1, "Hash": 128})
        for row in rows:
            board = chess.Board(row["fen"])
            colour = board.turn
            played = chess.Move.from_uci(row["played"])
            print(
                f"\nR{row['round']} move {row['move_number']}: played {board.san(played)} "
                f"({row['think_seconds']}s)"
            )
            top = engine.analyse(
                board, chess.engine.Limit(depth=arguments.depth), multipv=2
            )
            assert isinstance(top, list)
            for index, info in enumerate(top, start=1):
                pv = info.get("pv", [])
                assert isinstance(pv, list)
                print(
                    f"  option {index}: {mover_score(info, colour):+d}  "
                    f"{san_line(board, pv)}"
                )
            board.push(played)
            reply = engine.analyse(board, chess.engine.Limit(depth=arguments.depth))
            assert isinstance(reply, dict)
            pv = reply.get("pv", [])
            assert isinstance(pv, list)
            print(
                f"  after played: {mover_score(reply, colour):+d}  "
                f"{san_line(board, pv)}"
            )
    finally:
        engine.quit()


if __name__ == "__main__":
    main()
