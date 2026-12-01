"""Replay handcrafted and safe-v4 variants on the fixed evaluation cohorts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from engine_neural_safe_v4 import BoundedResidualHalfKP  # noqa: E402
from engine_time import TimeManager  # noqa: E402


def rows_for_cohort(raw: Path, source: Path) -> list[dict[str, str]]:
    with raw.open(encoding="utf-8") as handle:
        keys = {(int(row["round"]), int(row["move_number"])) for row in json.load(handle)}
    with source.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if (int(row["round"]), int(row["move_number"])) in keys]
    if len(selected) != len(keys):
        raise RuntimeError(f"missing positions: {len(keys)} requested, {len(selected)} found")
    return selected


def replay(row: dict[str, str], variant: str, budget_ms: int | None) -> dict[str, object]:
    board = chess.Board(row["fen"])
    model: BoundedResidualHalfKP | None = None
    if variant in {"residual25", "residual50", "residual100", "root_order"}:
        bound = 25 if variant == "residual25" else 100 if variant == "residual100" else 50
        model = BoundedResidualHalfKP.from_shipped_weights(bound_cp=bound)
        if not model.enabled:
            raise RuntimeError("safe-v4 weights unavailable")
    engine = SearchEngine(
        evaluator=(model if variant.startswith("residual") else evaluate_for_side_to_move_v2),
        policy=model.rank_root_moves if variant == "root_order" and model is not None else None,
        policy_max_ply=0,
        time_manager=TimeManager("long_aggressive"),
        time_manager_mode="guarded",
        tactical_root_verification=True,
    )
    time_left_ms = int(float(row["clock_before"]) * 1_000)
    move = engine.choose_move(
        board,
        time_left_ms,
        move_time_ms=budget_ms,
        max_depth=64,
    )
    stats = engine.stats
    return {
        "round": int(row["round"]),
        "move_number": int(row["move_number"]),
        "variant": variant,
        "fen": row["fen"],
        "stockfish_move": row["stockfish"],
        "played": row["played"],
        "clock_before": float(row["clock_before"]),
        "move": move.uci(),
        "matches_stockfish": move.uci() == row["stockfish"],
        "elapsed_ms": stats.elapsed_ms,
        "depth": stats.completed_depth,
        "nodes": stats.nodes,
        "qnodes": stats.qnodes,
        "evaluator_calls": stats.nodes + stats.qnodes,
        "nodes_per_sec": (stats.nodes + stats.qnodes) / max(stats.elapsed_ms, 1) * 1_000,
        "tactical_rejections": stats.tactical_rejections,
        "stop_reason": stats.stop_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument(
        "--variants", default="control,residual25,residual50,residual100,root_order"
    )
    parser.add_argument("--budget-ms", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = rows_for_cohort(args.raw, args.source)
    if args.limit is not None:
        rows = rows[: args.limit]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    result = [replay(row, variant, args.budget_ms) for row in rows for variant in variants]
    result.sort(
        key=lambda row: (
            int(str(row["round"])),
            int(str(row["move_number"])),
            str(row["variant"]),
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "variants": variants, "out": str(args.out)}))


if __name__ == "__main__":
    main()
