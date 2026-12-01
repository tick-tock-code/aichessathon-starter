"""Compare a reproducible Kaggle label sample with the installed Stockfish."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine


def reservoir(path: Path, count: int, seed: int) -> list[dict[str, str]]:
    source = random.Random(seed)
    selected: list[dict[str, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for seen, row in enumerate(csv.DictReader(handle), start=1):
            if not row["score"]:
                continue
            if len(selected) < count:
                selected.append(row)
                continue
            replacement = source.randrange(seen)
            if replacement < count:
                selected[replacement] = row
    return selected


def analyse_partition(
    rows: list[dict[str, str]], stockfish: Path, depth: int
) -> list[dict[str, object]]:
    engine = chess.engine.SimpleEngine.popen_uci(str(stockfish))
    results: list[dict[str, object]] = []
    try:
        engine.configure({"Threads": 1, "Hash": 64})
        for row in rows:
            board = chess.Board(row["fen"])
            if not board.is_valid() or board.is_game_over(claim_draw=True):
                continue
            info = engine.analyse(board, chess.engine.Limit(depth=depth))
            score = info["score"].pov(board.turn).score(mate_score=2_000)
            if score is None:
                continue
            results.append(
                {
                    "fen": row["fen"],
                    "dataset_cp": max(-2_000, min(2_000, int(row["score"]))),
                    "fresh_cp": max(-2_000, min(2_000, score)),
                    "dataset_depth": int(row["depth"]),
                }
            )
    finally:
        engine.quit()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Kaggle Stockfish labels")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    rows = reservoir(arguments.csv, arguments.sample, arguments.seed)
    worker_count = max(1, min(arguments.workers, len(rows)))
    partitions = [rows[index::worker_count] for index in range(worker_count)]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        groups = executor.map(
            analyse_partition,
            partitions,
            [arguments.stockfish] * worker_count,
            [arguments.depth] * worker_count,
        )
        results = [row for group in groups for row in group]
    differences = [abs(int(row["dataset_cp"]) - int(row["fresh_cp"])) for row in results]
    matching_sign = [
        (int(row["dataset_cp"]) >= 0) == (int(row["fresh_cp"]) >= 0) for row in results
    ]
    report = {
        "rows": len(results),
        "mean_absolute_difference_cp": statistics.fmean(differences),
        "median_absolute_difference_cp": statistics.median(differences),
        "p90_absolute_difference_cp": sorted(differences)[int(0.9 * (len(differences) - 1))],
        "sign_agreement": statistics.fmean(matching_sign),
        "fresh_depth": arguments.depth,
        "positions": results,
    }
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "positions"}))


if __name__ == "__main__":
    main()
