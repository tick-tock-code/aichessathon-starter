"""Generate a leakage-safe, fixed-node Stockfish-18 HalfKP v2 dataset.

This is an offline development tool.  It deliberately keeps the failure cohort
out of the training rows and records a small set of search-produced leaves as a
separate provenance stratum.  Stockfish is never imported by the submission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import sys
from collections import Counter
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


def _group_split(group: str) -> int:
    bucket = int.from_bytes(hashlib.blake2b(group.encode(), digest_size=2).digest(), "little") % 100
    return 0 if bucket < 80 else 1 if bucket < 90 else 2


def _group_id(group: str) -> int:
    """Return a stable identifier retained in the artifact for split audits."""
    return int.from_bytes(hashlib.blake2b(group.encode(), digest_size=8).digest(), "little")


def _stratum(board: chess.Board, provenance: str) -> str:
    if provenance == "search_leaf":
        return provenance
    if board.is_check() or any(board.gives_check(m) for m in board.legal_moves):
        return "forcing"
    if any(board.is_capture(m) or m.promotion is not None for m in board.legal_moves):
        return "tactical"
    non_pawns = len(
        board.pieces(chess.KNIGHT, True)
        | board.pieces(chess.BISHOP, True)
        | board.pieces(chess.ROOK, True)
        | board.pieces(chess.QUEEN, True)
        | board.pieces(chess.KNIGHT, False)
        | board.pieces(chess.BISHOP, False)
        | board.pieces(chess.ROOK, False)
        | board.pieces(chess.QUEEN, False)
    )
    return "endgame" if non_pawns <= 4 else "ordinary"


def _collect_pgn(path: Path, games: int, rows: int, seed: int) -> list[tuple[str, str, str]]:
    rng = random.Random(seed)
    result: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for game_number in range(games):
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            moves = list(game.mainline_moves())
            if len(moves) < 12:
                continue
            board = game.board()
            # Two game-separated samples: one ordinary and one deliberately late,
            # where tactical and high-|eval| leaves are much more common.
            picks = sorted(
                {
                    rng.randrange(8, min(len(moves), 55)),
                    rng.randrange(max(8, len(moves) // 2), len(moves)),
                }
            )
            for ply in range(len(moves)):
                if ply in picks and not board.is_game_over(claim_draw=True):
                    fen = board.fen()
                    group = f"pgn:{game_number}"
                    result.append((fen, group, "pgn"))
                    if len(result) >= rows:
                        return result
                board.push(moves[ply])
    return result


class _LeafRecorder:
    def __init__(self) -> None:
        self.fens: list[str] = []

    def __call__(self, board: chess.Board) -> int:
        if len(self.fens) < 120:
            self.fens.append(board.fen())
        return evaluate_for_side_to_move_v2(board)


def _collect_search_leaves(
    fens: list[tuple[str, str, str]], limit: int
) -> list[tuple[str, str, str]]:
    result: list[tuple[str, str, str]] = []
    for _index, (fen, group, _) in enumerate(fens[: max(1, limit // 8)]):
        recorder = _LeafRecorder()
        board = chess.Board(fen)
        engine = SearchEngine(evaluator=recorder, tactical_root_verification=False)
        try:
            engine.choose_move(board, 1_000_000, move_time_ms=8, max_depth=4)
        except Exception:
            continue
        for _leaf_index, leaf in enumerate(recorder.fens):
            # A leaf is correlated with the sampled game position that produced
            # it, so it must inherit that game's split group.  Giving leaves a
            # new group can put a root in train and its descendants in test.
            result.append((leaf, group, "search_leaf"))
            if len(result) >= limit:
                return result
    return result


def _label_chunk(args: tuple[str, list[tuple[str, str, str]], int]) -> list[dict[str, object]]:
    stockfish, rows, nodes = args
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
                if mate is not None:
                    distance = min(50, abs(mate))
                    target = (1 if mate > 0 else -1) * (2_000.0 - 15.0 * (distance - 1))
                    mate_flag = 1
                else:
                    target = float(max(-2_000, min(2_000, raw)))
                    mate_flag = 0
                target = float(max(-2_000, min(2_000, target)))
                stratum = _stratum(board, provenance)
                weight = {
                    "search_leaf": 4.0,
                    "forcing": 3.0,
                    "tactical": 2.5,
                    "endgame": 1.5,
                    "ordinary": 1.0,
                }[stratum]
                if abs(target) >= 1_000:
                    weight *= 1.5
                output.append(
                    {
                        "fen": fen,
                        "group": group,
                        "provenance": provenance,
                        "stratum": stratum,
                        "target": target,
                        "mate": mate_flag,
                        "result": 2,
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
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=20260906)
    a = parser.parse_args()
    if not a.pgn.is_file() or not a.stockfish.is_file():
        raise SystemExit("PGN or Stockfish path does not exist")
    sampled = _collect_pgn(a.pgn, a.games, a.rows, a.seed)
    leaves = _collect_search_leaves(sampled, a.leaf_rows)
    # Leaves retain their source-game group so correlated positions cannot cross
    # train/validation/test boundaries.  FEN deduplication below removes any
    # exact root/leaf overlap.
    candidates = sampled + leaves
    rng = random.Random(a.seed)
    rng.shuffle(candidates)
    chunks = [candidates[i :: max(1, a.workers)] for i in range(max(1, a.workers))]
    tasks = [(str(a.stockfish), chunk, a.nodes) for chunk in chunks if chunk]
    ctx = mp.get_context("spawn")
    labelled: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=ctx) as pool:
        for chunk in pool.map(_label_chunk, tasks):
            labelled.extend(chunk)
    # Deduplicate by FEN, then apply a deterministic game-group split.
    unique: dict[str, dict[str, object]] = {}
    for row in labelled:
        unique.setdefault(str(row["fen"]), row)
    labelled = list(unique.values())
    features: list[np.ndarray] = []
    turns: list[int] = []
    targets: list[float] = []
    splits: list[int] = []
    group_ids: list[int] = []
    results: list[int] = []
    weights: list[float] = []
    mates: list[int] = []
    strata: list[str] = []
    provenance: list[str] = []
    for row in labelled:
        try:
            board = chess.Board(str(row["fen"]))
            features.append(encode_halfkp(board))
        except (ValueError, TypeError):
            continue
        turns.append(int(board.turn == chess.WHITE))
        targets.append(float(row["target"]))
        splits.append(_group_split(str(row["group"])))
        group_ids.append(_group_id(str(row["group"])))
        results.append(int(row["result"]))
        weights.append(float(row["weight"]))
        mates.append(int(row["mate"]))
        strata.append(str(row["stratum"]))
        provenance.append(str(row["provenance"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        features=np.asarray(features, dtype=np.uint16),
        turn=np.asarray(turns, dtype=np.uint8),
        target_cp=np.asarray(targets, dtype=np.float32),
        split=np.asarray(splits, dtype=np.uint8),
        group_id=np.asarray(group_ids, dtype=np.uint64),
        result=np.asarray(results, dtype=np.int8),
        weight=np.asarray(weights, dtype=np.float32),
        mate=np.asarray(mates, dtype=np.uint8),
        stratum=np.asarray(strata),
        provenance=np.asarray(provenance),
    )
    counts = Counter(strata)
    manifest = {
        "rows": len(targets),
        "split_counts": Counter(splits),
        "distinct_groups": len(set(group_ids)),
        "strata": counts,
        "nodes": a.nodes,
        "workers": a.workers,
        "seed": a.seed,
        "source_games": a.games,
        "sampled_rows": len(sampled),
        "search_leaf_rows": len(leaves),
    }
    a.out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, default=dict, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, default=dict, sort_keys=True))


if __name__ == "__main__":
    main()
