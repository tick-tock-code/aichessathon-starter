"""Score experimental replay moves at equal offline Stockfish depth."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine


def score_task(task: tuple[str, str, str, int]) -> tuple[str, str, int]:
    stockfish, fen, uci, depth = task
    board = chess.Board(fen)
    move = chess.Move.from_uci(uci)
    engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    try:
        engine.configure({"Threads": 1, "Hash": 32})
        info = engine.analyse(board, chess.engine.Limit(depth=depth), root_moves=[move])
        score = info["score"].pov(board.turn).score(mate_score=100_000)
        return fen, uci, -100_000 if score is None else score
    finally:
        engine.quit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replays", type=Path, nargs="+", required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    with arguments.analysis.open(encoding="utf-8") as handle:
        positions = {
            (int(row["round"]), int(row["move_number"])): row["fen"]
            for row in csv.DictReader(handle)
        }
    replays: list[dict[str, object]] = []
    for path in arguments.replays:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if path.stem.startswith("tuning_"):
            label = path.stem.removeprefix("tuning_").removesuffix("_pivotal")
            label = label.removesuffix("_unbiased30")
            for row in rows:
                row["variant"] = label
        replays.extend(rows)
    unique = sorted(
        {
            (
                positions.get((int(row["round"]), int(row["move_number"])), str(row["fen"])),
                str(row["move"]),
            )
            for row in replays
        }
        | {
            (
                positions.get((int(row["round"]), int(row["move_number"])), str(row["fen"])),
                str(row["stockfish_move"]),
            )
            for row in replays
        }
    )
    tasks = [(str(arguments.stockfish), fen, move, arguments.depth) for fen, move in unique]
    if arguments.workers == 1:
        scored = [score_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max(1, arguments.workers)) as executor:
            scored = list(executor.map(score_task, tasks))
    scores = {(fen, move): score for fen, move, score in scored}
    for row in replays:
        fen = positions.get((int(row["round"]), int(row["move_number"])), str(row["fen"]))
        row["stockfish_score"] = scores[(fen, str(row["move"]))]
    best_by_position: dict[tuple[int, int], int] = {}
    for row in replays:
        key = int(row["round"]), int(row["move_number"])
        fen = positions.get(key, str(row["fen"]))
        reference_score = scores[(fen, str(row["stockfish_move"]))]
        best_by_position[key] = max(
            best_by_position.get(key, -100_000), row["stockfish_score"], reference_score
        )
    for row in replays:
        key = int(row["round"]), int(row["move_number"])
        row["loss_vs_best_candidate"] = best_by_position[key] - row["stockfish_score"]
    arguments.out.write_text(json.dumps(replays, indent=2), encoding="utf-8")
    for variant in sorted({str(row["variant"]) for row in replays}):
        selected = [row for row in replays if row["variant"] == variant]
        mean_loss = sum(row["loss_vs_best_candidate"] for row in selected) / len(selected)
        print(f"{variant}: mean loss vs best candidate {mean_loss:.1f} cp")


if __name__ == "__main__":
    main()
