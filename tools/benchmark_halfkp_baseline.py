"""Measure the current handcrafted evaluator on the same game-level CSV split."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from tools.prepare_halfkp_dataset import game_split, target_score  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the handcrafted value baseline")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--split", type=int, choices=(0, 1, 2), default=2)
    arguments = parser.parse_args()
    differences: list[int] = []
    matching_sign: list[bool] = []
    read = 0
    with arguments.csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if arguments.max_rows and read >= arguments.max_rows:
                break
            read += 1
            if game_split(row["game_id"]) != arguments.split:
                continue
            board = chess.Board(row["fen"])
            target = target_score(row)
            if not board.is_valid() or board.is_game_over(claim_draw=True) or target is None:
                continue
            prediction = evaluate_for_side_to_move_v2(board)
            differences.append(abs(prediction - round(target)))
            matching_sign.append((prediction >= 0) == (target >= 0))
    print(
        f"rows={len(differences):,} mae={statistics.fmean(differences):.1f}cp "
        f"median={statistics.median(differences):.1f}cp "
        f"sign={statistics.fmean(matching_sign):.1%}"
    )


if __name__ == "__main__":
    main()
