"""Generate a FEN-preserving, game-separated bounded-residual corpus.

The target is Stockfish cp from the side-to-move perspective minus the exact
handcrafted evaluator used by the production search.  This tool is offline
only; no generated artifact is imported by the runtime unless explicitly
selected through the v4 flag.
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

from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from engine_halfkp import encode_halfkp  # noqa: E402


def group_id(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def split_for_group(name: str) -> int:
    bucket = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=2).digest(), "little") % 100
    return 0 if bucket < 80 else 1 if bucket < 90 else 2


def classify(board: chess.Board, provenance: str) -> str:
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
    result: list[tuple[str, str, str]] = []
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
                    result.append((board.fen(), f"pgn:{game_number}", "pgn"))
                    if len(result) >= rows:
                        return result
                board.push(move)
    return result


class LeafRecorder:
    def __init__(self) -> None:
        self.fens: list[str] = []

    def __call__(self, board: chess.Board) -> int:
        if len(self.fens) < 100:
            self.fens.append(board.fen())
        return evaluate_for_side_to_move_v2(board)


def collect_search_leaves(
    roots: list[tuple[str, str, str]], limit: int, move_time_ms: int
) -> list[tuple[str, str, str]]:
    # Import lazily so this generator's labelling workers never create a
    # search engine or load optional weights.
    from engine_core import SearchEngine

    result: list[tuple[str, str, str]] = []
    for fen, group, _ in roots[: max(1, limit // 10)]:
        recorder = LeafRecorder()
        engine = SearchEngine(evaluator=recorder, tactical_root_verification=False)
        try:
            engine.choose_move(chess.Board(fen), 1_000_000, move_time_ms=move_time_ms, max_depth=4)
        except Exception:
            continue
        for leaf in recorder.fens:
            result.append((leaf, group, "search_leaf"))
            if len(result) >= limit:
                return result
    return result


def label_chunk(args: tuple[str, list[tuple[str, str, str]], int]) -> list[dict[str, object]]:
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
                score = info["score"].pov(board.turn)
                raw = score.score(mate_score=2_000)
                if raw is None:
                    continue
                target = float(max(-2_000, min(2_000, raw)))
                base = int(evaluate_for_side_to_move_v2(board))
                label = classify(board, provenance)
                weight = {
                    "search_leaf": 4.0,
                    "forcing": 3.0,
                    "tactical": 2.5,
                    "endgame": 1.5,
                    "ordinary": 1.0,
                }[label]
                if abs(target - base) >= 500:
                    weight *= 1.5
                output.append(
                    {
                        "fen": fen,
                        "group": group,
                        "provenance": provenance,
                        "stratum": label,
                        "target": target,
                        "handcrafted": base,
                        "weight": weight,
                        "mate": int(score.mate() is not None),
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
    parser.add_argument("--games", type=int, default=8_000)
    parser.add_argument("--rows", type=int, default=12_000)
    parser.add_argument("--leaf-rows", type=int, default=2_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--nodes", type=int, default=1_000)
    parser.add_argument("--leaf-time-ms", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260907)
    args = parser.parse_args()
    sampled = collect_pgn(args.pgn, args.games, args.rows, args.seed)
    leaves = collect_search_leaves(sampled, args.leaf_rows, args.leaf_time_ms)
    unique: dict[str, tuple[str, str, str]] = {}
    for row in sampled + leaves:
        unique.setdefault(row[0], row)
    deduped = list(unique.values())
    chunks = [deduped[i :: max(1, args.workers)] for i in range(max(1, args.workers))]
    tasks = [(str(args.stockfish), chunk, args.nodes) for chunk in chunks if chunk]
    labelled: list[dict[str, object]] = []
    if args.workers <= 1:
        labelled = label_chunk(tasks[0]) if tasks else []
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn")
        ) as pool:
            for result in pool.map(label_chunk, tasks):
                labelled.extend(result)
    labelled_unique: dict[str, dict[str, object]] = {}
    for row in labelled:
        labelled_unique.setdefault(str(row["fen"]), row)
    labelled = list(labelled_unique.values())
    fields: dict[str, list[object]] = defaultdict(list)
    for row in labelled:
        board = chess.Board(str(row["fen"]))
        try:
            fields["features"].append(encode_halfkp(board))
        except ValueError:
            continue
        name = str(row["group"])
        fields["turn"].append(int(board.turn == chess.WHITE))
        fields["target_cp"].append(float(row["target"]))
        fields["handcrafted_cp"].append(int(row["handcrafted"]))
        fields["residual_cp"].append(float(row["target"]) - float(row["handcrafted"]))
        fields["split"].append(split_for_group(name))
        fields["group_id"].append(group_id(name))
        fields["weight"].append(float(row["weight"]))
        fields["mate"].append(int(row["mate"]))
        fields["stratum"].append(str(row["stratum"]))
        fields["provenance"].append(str(row["provenance"]))
        fields["fen"].append(str(row["fen"]))
    split_groups: dict[int, set[int]] = defaultdict(set)
    for split, group in zip(fields["split"], fields["group_id"], strict=True):
        split_groups[int(split)].add(int(group))
    if set.intersection(*(set(x) for x in split_groups.values())):
        raise AssertionError("group_id appears in more than one split")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        features=np.asarray(fields["features"], dtype=np.uint16),
        turn=np.asarray(fields["turn"], dtype=np.uint8),
        target_cp=np.asarray(fields["target_cp"], dtype=np.float32),
        handcrafted_cp=np.asarray(fields["handcrafted_cp"], dtype=np.int16),
        residual_cp=np.asarray(fields["residual_cp"], dtype=np.float32),
        split=np.asarray(fields["split"], dtype=np.uint8),
        group_id=np.asarray(fields["group_id"], dtype=np.uint64),
        weight=np.asarray(fields["weight"], dtype=np.float32),
        mate=np.asarray(fields["mate"], dtype=np.uint8),
        stratum=np.asarray(fields["stratum"]),
        provenance=np.asarray(fields["provenance"]),
        fen=np.asarray(fields["fen"]),
    )
    manifest = {
        "rows": len(fields["target_cp"]),
        "split_counts": dict(Counter(int(x) for x in fields["split"])),
        "split_groups": {str(k): len(v) for k, v in split_groups.items()},
        "distinct_groups": len(set(int(x) for x in fields["group_id"])),
        "strata": dict(Counter(str(x) for x in fields["stratum"])),
        "provenance": dict(Counter(str(x) for x in fields["provenance"])),
        "nodes": args.nodes,
        "workers": args.workers,
        "seed": args.seed,
        "source_games": args.games,
        "sampled_rows": len(sampled),
        "search_leaf_rows": len(leaves),
        "deduplicated_candidates": len(deduped),
        "contains_fen": True,
        "residual_definition": "stockfish_target_cp - handcrafted_cp",
    }
    args.out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
