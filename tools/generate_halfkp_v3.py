"""Generate a fresh, game-separated, mate-aware HalfKP v3 corpus.

All source positions and deterministic frontier descendants inherit the source
game group. Exact FENs are deduplicated before the group split and encoding.
Stockfish is used only by this offline tool, one thread per worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from engine_halfkp import encode_halfkp  # noqa: E402


def group_id(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def split_for_group(name: str) -> int:
    bucket = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=2).digest(), "little") % 100
    return 0 if bucket < 80 else 1 if bucket < 90 else 2


def stratum(board: chess.Board, provenance: str) -> str:
    if provenance == "search_leaf":
        return provenance
    if board.is_check() or any(board.gives_check(move) for move in board.legal_moves):
        return "forcing"
    if any(board.is_capture(move) or move.promotion is not None for move in board.legal_moves):
        return "tactical"
    non_pawns = sum(
        len(board.pieces(kind, color))
        for kind in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        for color in (chess.WHITE, chess.BLACK)
    )
    return "endgame" if non_pawns <= 4 else "ordinary"


def collect_pgn(path: Path, games: int, rows: int, seed: int) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    output: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for game_number in range(games):
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            moves = list(game.mainline_moves())
            if len(moves) < 12:
                continue
            picks = sorted(
                {
                    rng.randrange(8, min(len(moves), 65)),
                    rng.randrange(max(8, len(moves) // 2), len(moves)),
                    rng.randrange(max(8, len(moves) - 20), len(moves)),
                }
            )
            board = game.board()
            for ply, move in enumerate(moves):
                if ply in picks and not board.is_game_over(claim_draw=True):
                    output.append((board.fen(), f"pgn:{game_number}", "pgn"))
                    if len(output) >= rows:
                        return output
                board.push(move)
    return output


class LeafRecorder:
    def __init__(self) -> None:
        self.fens: list[str] = []

    def __call__(self, board: chess.Board) -> int:
        if len(self.fens) < 160:
            self.fens.append(board.fen())
        return evaluate_for_side_to_move_v2(board)


def collect_search_leaves(
    roots: list[tuple[str, str, str]], limit: int, move_time_ms: int = 8
) -> list[tuple[str, str, str]]:
    output: list[tuple[str, str, str]] = []
    for fen, group, _provenance in roots[: max(1, limit // 12)]:
        recorder = LeafRecorder()
        engine = SearchEngine(evaluator=recorder, tactical_root_verification=False)
        try:
            engine.choose_move(chess.Board(fen), 1_000_000, move_time_ms=move_time_ms, max_depth=4)
        except Exception:
            continue
        for leaf in recorder.fens:
            output.append((leaf, group, "search_leaf"))
            if len(output) >= limit:
                return output
    return output


def label_chunk(args: tuple[str, list[tuple[str, str, str]], int, int]) -> list[dict[str, object]]:
    stockfish, rows, nodes, mate_horizon = args
    engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    output: list[dict[str, object]] = []
    try:
        engine.configure({"Threads": 1, "Hash": 32})
        for fen, group, provenance in rows:
            try:
                board = chess.Board(fen)
                if not board.is_valid() or board.is_game_over(claim_draw=True):
                    continue
                info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
                pov = info["score"].pov(board.turn)
                mate = pov.mate()
                raw = pov.score(mate_score=2_000)
                if raw is None:
                    continue
                if mate is not None and abs(mate) <= mate_horizon:
                    mate_class = 2 if mate > 0 else 0
                    target = (1 if mate > 0 else -1) * (2_000.0 - 15.0 * (abs(mate) - 1))
                    mate_distance = abs(mate)
                    mate_direction = 1 if mate > 0 else -1
                else:
                    mate_class = 1
                    target = float(max(-2_000, min(2_000, raw)))
                    mate_distance = 0
                    mate_direction = 0
                label = stratum(board, provenance)
                weight = {
                    "search_leaf": 4.0,
                    "forcing": 3.0,
                    "tactical": 2.5,
                    "endgame": 1.5,
                    "ordinary": 1.0,
                }[label]
                if abs(target) >= 1_000:
                    weight *= 1.5
                output.append(
                    {
                        "fen": fen,
                        "group": group,
                        "provenance": provenance,
                        "stratum": label,
                        "target": target,
                        "mate_class": mate_class,
                        "mate_distance": mate_distance,
                        "mate_direction": mate_direction,
                        "weight": weight,
                    }
                )
            except (ValueError, chess.engine.EngineError):
                continue
    finally:
        engine.quit()
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn", type=Path, required=True)
    parser.add_argument("--stockfish", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=30_000)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--leaf-rows", type=int, default=8_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=5_000)
    parser.add_argument("--mate-horizon", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()
    sampled = collect_pgn(args.pgn, args.games, args.rows, args.seed)
    leaves = collect_search_leaves(sampled, args.leaf_rows)
    candidates = sampled + leaves
    random.Random(args.seed).shuffle(candidates)
    # Exact-FEN deduplication occurs before assigning split/encoding.
    unique: dict[str, tuple[str, str, str]] = {}
    for row in candidates:
        unique.setdefault(row[0], row)
    deduped = list(unique.values())
    chunks = [deduped[i :: max(1, args.workers)] for i in range(max(1, args.workers))]
    tasks = [
        (str(args.stockfish), chunk, args.nodes, args.mate_horizon) for chunk in chunks if chunk
    ]
    ctx = mp.get_context("spawn")
    labelled: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=ctx) as pool:
        for result in pool.map(label_chunk, tasks):
            labelled.extend(result)
    # SF can reject a row; dedup again conservatively before encoding.
    labelled_unique: dict[str, dict[str, object]] = {}
    for row in labelled:
        labelled_unique.setdefault(str(row["fen"]), row)
    labelled = list(labelled_unique.values())
    features: list[np.ndarray] = []
    turns: list[int] = []
    targets: list[float] = []
    splits: list[int] = []
    groups: list[int] = []
    weights: list[float] = []
    classes: list[int] = []
    distances: list[int] = []
    directions: list[int] = []
    strata: list[str] = []
    provenances: list[str] = []
    group_to_split: dict[int, int] = {}
    for row in labelled:
        try:
            board = chess.Board(str(row["fen"]))
            encoded = encode_halfkp(board)
        except (ValueError, TypeError):
            continue
        gid = group_id(str(row["group"]))
        split = split_for_group(str(row["group"]))
        prior = group_to_split.setdefault(gid, split)
        if prior != split:
            raise AssertionError("a group received multiple splits")
        features.append(encoded)
        turns.append(int(board.turn == chess.WHITE))
        targets.append(float(row["target"]))
        splits.append(split)
        groups.append(gid)
        weights.append(float(row["weight"]))
        classes.append(int(row["mate_class"]))
        distances.append(int(row["mate_distance"]))
        directions.append(int(row["mate_direction"]))
        strata.append(str(row["stratum"]))
        provenances.append(str(row["provenance"]))
    if len(set(groups)) != len(group_to_split):
        raise AssertionError("group audit bookkeeping failed")
    split_groups: dict[int, set[int]] = defaultdict(set)
    for gid, split in zip(groups, splits, strict=True):
        split_groups[split].add(gid)
    if set.intersection(*(split_groups[s] for s in split_groups)):
        raise AssertionError("group_id appears in more than one split")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(features, dtype=np.uint16),
        turn=np.asarray(turns, dtype=np.uint8),
        target_cp=np.asarray(targets, dtype=np.float32),
        split=np.asarray(splits, dtype=np.uint8),
        group_id=np.asarray(groups, dtype=np.uint64),
        weight=np.asarray(weights, dtype=np.float32),
        mate_class=np.asarray(classes, dtype=np.uint8),
        mate_distance=np.asarray(distances, dtype=np.int16),
        mate_direction=np.asarray(directions, dtype=np.int8),
        stratum=np.asarray(strata),
        provenance=np.asarray(provenances),
    )
    manifest = {
        "rows": len(targets),
        "split_counts": dict(Counter(splits)),
        "split_groups": {str(k): len(v) for k, v in split_groups.items()},
        "distinct_groups": len(group_to_split),
        "strata": dict(Counter(strata)),
        "mate_classes": dict(Counter(classes)),
        "mate_distances": dict(Counter(distances)),
        "nodes": args.nodes,
        "workers": args.workers,
        "seed": args.seed,
        "mate_horizon": args.mate_horizon,
        "source_games": args.games,
        "sampled_rows": len(sampled),
        "search_leaf_rows": len(leaves),
        "deduplicated_candidates": len(deduped),
    }
    args.out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
