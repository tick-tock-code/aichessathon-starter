"""Small A/B/B' replay for the classic and compact search backends."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import fmean
from time import perf_counter

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_compact import CompactSearchEngine  # noqa: E402
from engine_core import SearchEngine  # noqa: E402
from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from engine_time import TimeManager  # noqa: E402

EngineFactory = Callable[[], SearchEngine | CompactSearchEngine]


def _variants() -> tuple[tuple[str, EngineFactory], ...]:
    return (
        (
            "A-classic",
            lambda: SearchEngine(
                evaluator=evaluate_for_side_to_move_v2,
                time_manager=TimeManager("long_aggressive"),
                time_manager_mode="guarded",
                tactical_root_verification=True,
            ),
        ),
        (
            "B-compact",
            lambda: CompactSearchEngine(
                time_manager=TimeManager("long_aggressive"), qdepth_bonus=0
            ),
        ),
        (
            "B2-compact-safe",
            lambda: CompactSearchEngine(
                time_manager=TimeManager("long_aggressive"), qdepth_bonus=2
            ),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=12)
    parser.add_argument("--move-ms", type=int, default=250)
    parser.add_argument("--max-abs-eval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20_260_906)
    arguments = parser.parse_args()
    with arguments.analysis.open(encoding="utf-8") as handle:
        candidates = [
            row
            for row in csv.DictReader(handle)
            if abs(int(row["eval_before"])) <= arguments.max_abs_eval
        ]
    rows = random.Random(arguments.seed).sample(
        candidates, min(arguments.positions, len(candidates))
    )
    results: dict[str, list[dict[str, object]]] = {
        name: [] for name, _factory in _variants()
    }
    for row in rows:
        board = chess.Board(row["fen"])
        for name, factory in _variants():
            engine = factory()
            start = perf_counter()
            move = engine.choose_move(
                board.copy(stack=False),
                max(10_000, arguments.move_ms + 20),
                move_time_ms=arguments.move_ms,
            )
            elapsed_ms = (perf_counter() - start) * 1_000
            results[name].append(
                {
                    "move": move.uci(),
                    "stockfish_match": move.uci() == row["stockfish"],
                    "depth": engine.stats.completed_depth,
                    "nodes": engine.stats.nodes + engine.stats.qnodes,
                    "elapsed_ms": elapsed_ms,
                }
            )
    for name, records in results.items():
        elapsed_seconds = sum(float(record["elapsed_ms"]) for record in records) / 1_000
        nodes = sum(int(record["nodes"]) for record in records)
        matches = sum(bool(record["stockfish_match"]) for record in records)
        depths = [int(record["depth"]) for record in records]
        print(
            f"{name}: best-match {matches}/{len(records)}, depth {fmean(depths):.2f}, "
            f"{nodes / elapsed_seconds:,.0f} nodes/s"
        )
    compact = results["B-compact"]
    compact_safe = results["B2-compact-safe"]
    agreement = sum(
        left["move"] == right["move"] for left, right in zip(compact, compact_safe, strict=True)
    )
    print(f"B/B' move agreement: {agreement}/{len(compact)}")


if __name__ == "__main__":
    main()
