"""Audit and convert the downloaded Kaggle positions CSV into HalfKP NPZ shards."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_halfkp import encode_halfkp  # noqa: E402


def game_split(game_id: str) -> int:
    """Assign every position from one game to the same deterministic split."""
    bucket = int.from_bytes(
        hashlib.blake2b(game_id.encode("utf-8"), digest_size=2).digest(), "little"
    ) % 100
    return 0 if bucket < 90 else 1 if bucket < 95 else 2


def game_result(row: dict[str, str], turn: chess.Color) -> int:
    """Map the recorded final result to loss/draw/win from side to move."""
    white = row["white_result"].strip()
    black = row["black_result"].strip()
    if white in {"0.5", "1/2"} or black in {"0.5", "1/2"}:
        return 0
    if white == black:
        return 0
    white_won = white == "1"
    return 1 if white_won == turn else -1


def target_score(row: dict[str, str]) -> float | None:
    """Read the side-to-move Stockfish target, bounding certain mates."""
    score = row["score"].strip()
    if score:
        try:
            return float(max(-2_000, min(2_000, int(score))))
        except ValueError:
            return None
    mate = row["mate"].strip()
    if not mate:
        return None
    try:
        distance = int(mate)
    except ValueError:
        return None
    return 2_000.0 if distance > 0 else -2_000.0


def write_shard(
    output_dir: Path,
    shard_number: int,
    features: list[np.ndarray],
    turns: list[int],
    targets: list[float],
    splits: list[int],
    results: list[int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"halfkp-{shard_number:04d}.npz"
    np.savez_compressed(
        path,
        features=np.stack(features).astype(np.uint16, copy=False),
        turn=np.asarray(turns, dtype=np.uint8),
        target_cp=np.asarray(targets, dtype=np.float32),
        split=np.asarray(splits, dtype=np.uint8),
        result=np.asarray(results, dtype=np.int8),
    )
    print(f"wrote {path} ({len(features):,} rows)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare genuine HalfKP training shards")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=50_000)
    arguments = parser.parse_args()
    if not arguments.csv.is_file() or arguments.shard_size <= 0:
        raise SystemExit("CSV does not exist or shard size is invalid")

    features: list[np.ndarray] = []
    turns: list[int] = []
    targets: list[float] = []
    splits: list[int] = []
    results: list[int] = []
    depth_counts: Counter[int] = Counter()
    result_counts: Counter[tuple[str, str]] = Counter()
    game_ids: set[str] = set()
    rejected = 0
    read = 0
    shard_number = 0

    with arguments.csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if arguments.max_rows and read >= arguments.max_rows:
                break
            read += 1
            game_ids.add(row["game_id"])
            result_counts[(row["white_result"], row["black_result"])] += 1
            try:
                depth_counts[int(row["depth"])] += 1
                board = chess.Board(row["fen"])
                target = target_score(row)
                if not board.is_valid() or board.is_game_over(claim_draw=True) or target is None:
                    raise ValueError
                encoded = encode_halfkp(board)
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue
            features.append(encoded)
            turns.append(int(board.turn == chess.WHITE))
            targets.append(target)
            splits.append(game_split(row["game_id"]))
            results.append(game_result(row, board.turn))
            if len(features) >= arguments.shard_size:
                write_shard(
                    arguments.out,
                    shard_number,
                    features,
                    turns,
                    targets,
                    splits,
                    results,
                )
                shard_number += 1
                features, turns, targets, splits, results = [], [], [], [], []

    if features:
        write_shard(
            arguments.out,
            shard_number,
            features,
            turns,
            targets,
            splits,
            results,
        )
    print(
        f"read={read:,} accepted={read - rejected:,} rejected={rejected:,} "
        f"games={len(game_ids):,} depths={dict(sorted(depth_counts.items()))} "
        f"results={dict(result_counts)}"
    )


if __name__ == "__main__":
    main()
