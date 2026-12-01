"""Replay selected rated-game mistakes under fixed search-time budgets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_time import TimeManager  # noqa: E402


def replay_position(
    row: dict[str, str], budgets_ms: tuple[int, ...], verify_root: bool
) -> list[dict[str, object]]:
    """Run one position at each budget from fresh search state."""
    board = chess.Board(row["fen"])
    results: list[dict[str, object]] = []
    for budget_ms in budgets_ms:
        search = SearchEngine(
            time_manager=TimeManager("long_aggressive"),
            verify_root_scores=verify_root,
            time_manager_mode="guarded",
        )
        move = search.choose_move(
            board.copy(stack=False),
            max(1, int(float(row["clock_before"]) * 1_000)),
            move_time_ms=budget_ms,
        )
        stats = search.stats
        results.append(
            {
                "round": int(row["round"]),
                "move_number": int(row["move_number"]),
                "budget_ms": budget_ms,
                "rated_move": row["played"],
                "stockfish_move": row["stockfish"],
                "move": move.uci(),
                "matches_rated": move.uci() == row["played"],
                "matches_stockfish": move.uci() == row["stockfish"],
                "elapsed_ms": stats.elapsed_ms,
                "depth": stats.completed_depth,
                "nodes": stats.nodes,
                "best_move_changes": stats.best_move_changes,
                "stable_iterations": stats.stable_iterations,
                "root_bound_gap": stats.root_bound_gap,
                "tactical_cross_checks": stats.tactical_cross_checks,
                "tactical_rejections": stats.tactical_rejections,
                "tactical_liability": stats.tactical_liability,
                "stop_reason": stats.stop_reason,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay rated positions at fixed budgets")
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--positions", default="5:34,7:16,6:8,2:18,3:25,1:27")
    parser.add_argument("--budgets-ms", default="1000,2000,3000,5000,8000,12000")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-root", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    selected = {
        tuple(int(part) for part in item.split(":"))
        for item in arguments.positions.split(",")
    }
    budgets = tuple(int(item) for item in arguments.budgets_ms.split(","))
    with arguments.analysis.open(encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if (int(row["round"]), int(row["move_number"])) in selected
        ]
    if len(rows) != len(selected):
        raise SystemExit("one or more selected round:move positions were not found")
    with ProcessPoolExecutor(max_workers=max(1, arguments.workers)) as executor:
        nested = list(
            executor.map(
                replay_position,
                rows,
                [budgets] * len(rows),
                [arguments.verify_root] * len(rows),
            )
        )
    results = [item for group in nested for item in group]
    results.sort(
        key=lambda item: (
            int(item["round"]),
            int(item["move_number"]),
            int(item["budget_ms"]),
        )
    )
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for item in results:
        print(
            f"R{item['round']} {item['move_number']} {item['budget_ms']}ms: "
            f"{item['move']} d{item['depth']} changes={item['best_move_changes']} "
            f"stop={item['stop_reason']}"
        )


if __name__ == "__main__":
    main()
