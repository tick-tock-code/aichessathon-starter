"""Analyse our moves in downloaded Chessathon PGNs with offline Stockfish."""

from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn

CLOCK_PATTERN = re.compile(r"%clk (\d+):(\d+):(\d+(?:\.\d+)?)")
ROUND_PATTERN = re.compile(r"round-(\d+)")


def clock_seconds(comment: str) -> float | None:
    match = CLOCK_PATTERN.search(comment)
    if match is None:
        return None
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def score_white(info: dict[str, object]) -> int:
    score = info["score"]
    assert isinstance(score, chess.engine.PovScore)
    value = score.white().score(mate_score=100_000)
    return 0 if value is None else value


def analyse_paths(
    paths: list[Path], stockfish: Path, depth: int, black_rounds: set[int]
) -> list[dict[str, object]]:
    """Analyse one worker's PGN partition with a single Stockfish process."""
    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish))
    rows: list[dict[str, object]] = []
    try:
        engine.configure({"Threads": 1, "Hash": 64})
        for path in paths:
            match = ROUND_PATTERN.search(path.name)
            if match is None:
                continue
            round_number = int(match.group(1))
            our_colour = chess.BLACK if round_number in black_rounds else chess.WHITE
            with path.open(encoding="utf-8") as handle:
                game = chess.pgn.read_game(handle)
            if game is None:
                continue
            board = game.board()
            previous_clock = 120.0
            for node in game.mainline():
                mover = board.turn
                after_clock = clock_seconds(node.comment)
                if mover != our_colour:
                    board.push(node.move)
                    continue
                before_fen = board.fen()
                before_info = engine.analyse(board, chess.engine.Limit(depth=depth))
                best_line = before_info.get("pv", [])
                best_move = best_line[0] if best_line else node.move
                best_score = score_white(before_info)
                played_info = engine.analyse(
                    board,
                    chess.engine.Limit(depth=depth),
                    root_moves=[node.move],
                )
                played_score = score_white(played_info)
                board.push(node.move)
                if our_colour == chess.WHITE:
                    centipawn_loss = max(0, best_score - played_score)
                else:
                    centipawn_loss = max(0, played_score - best_score)
                think_time = (
                    None
                    if after_clock is None
                    else max(0.0, previous_clock + 0.5 - after_clock)
                )
                if after_clock is not None:
                    previous_clock = after_clock
                rows.append(
                    {
                        "round": round_number,
                        "move_number": board.fullmove_number - int(our_colour == chess.BLACK),
                        "colour": "black" if our_colour == chess.BLACK else "white",
                        "played": node.move.uci(),
                        "stockfish": best_move.uci(),
                        "eval_before": best_score,
                        "eval_after": played_score,
                        "cp_loss": centipawn_loss,
                        "clock_before": (
                            ""
                            if after_clock is None
                            else round(previous_clock + think_time - 0.5, 3)
                        ),
                        "clock_after": "" if after_clock is None else round(after_clock, 3),
                        "think_seconds": "" if think_time is None else round(think_time, 3),
                        "fen": before_fen,
                    }
                )
            print(f"analysed round {round_number}", flush=True)
    finally:
        engine.quit()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score our downloaded rated-game moves")
    parser.add_argument("--games-dir", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--black-rounds", default="1,5,7")
    parser.add_argument(
        "--rounds",
        default="",
        help="Optional comma-separated round numbers to analyse",
    )
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--workers", type=int, default=1)
    arguments = parser.parse_args()
    black_rounds = {int(item) for item in arguments.black_rounds.split(",") if item}
    paths = sorted(arguments.games_dir.glob("aichessathon-round-*.pgn"))
    selected_rounds = {int(item) for item in arguments.rounds.split(",") if item}
    if selected_rounds:
        paths = [
            path
            for path in paths
            if (match := ROUND_PATTERN.search(path.name)) is not None
            and int(match.group(1)) in selected_rounds
        ]
    if not paths or not arguments.stockfish.is_file():
        raise SystemExit("rated PGNs or Stockfish executable not found")

    worker_count = max(1, min(arguments.workers, len(paths)))
    partitions = [paths[index::worker_count] for index in range(worker_count)]
    if worker_count == 1:
        rows = analyse_paths(partitions[0], arguments.stockfish, arguments.depth, black_rounds)
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            groups = executor.map(
                analyse_paths,
                partitions,
                [arguments.stockfish] * worker_count,
                [arguments.depth] * worker_count,
                [black_rounds] * worker_count,
            )
            rows = [row for group in groups for row in group]
    rows.sort(key=lambda row: (int(row["round"]), int(row["move_number"])))

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    with arguments.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in sorted(rows, key=lambda item: int(item["cp_loss"]), reverse=True)[:20]:
        print(
            f"R{row['round']} {row['move_number']} {row['played']} vs {row['stockfish']}: "
            f"-{row['cp_loss']}cp, {row['think_seconds']}s, clock {row['clock_after']}s"
        )


if __name__ == "__main__":
    main()
