"""Replay rated positions with the current automatic clock policy."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_eval import evaluate_for_side_to_move_v2, evaluate_white  # noqa: E402
from engine_halfkp import HalfKPBlend, HalfKPNNUE  # noqa: E402
from engine_halfkp_v3 import HalfKPV3  # noqa: E402
from engine_neural import SparseNNUE  # noqa: E402
from engine_time import TimeManager  # noqa: E402


def _replay_v3_guardian(
    board: chess.Board, row: dict[str, str]
) -> dict[str, object]:
    """Use v3 normally, but hand high mate-risk roots to a bounded classical search."""
    neural = HalfKPV3.from_shipped_weights("weights/halfkp_v3.npz")
    if not neural.enabled:
        raise RuntimeError("HalfKP v3 weights are unavailable")
    neural.safety_lambda = 0.0
    _root_score, root_probabilities = neural.evaluate(board)
    signals = TimeManager.root_signals(board)
    mate_risk = float(root_probabilities[0])
    guardian_triggered = mate_risk >= 0.40 or signals.urgency >= 4
    time_left_ms = int(float(row["clock_before"]) * 1_000)
    manager = TimeManager("long_aggressive")
    total_ms = manager.initial_budget(board, time_left_ms).hard_ms
    # A 20%/669 ms slice reached depth three in isolation but only depth two
    # under realistic multi-game replay contention.  Critical roots buy a
    # larger, bounded proof slice so the hand-off is reproducible.
    guardian_ms = min(1_500, max(800, round(total_ms * 0.35))) if guardian_triggered else 0
    if guardian_ms >= total_ms - 100:
        guardian_triggered = False
        guardian_ms = 0
    primary_ms = max(100, total_ms - guardian_ms)
    primary = SearchEngine(
        evaluator=neural,
        time_manager=manager,
        time_manager_mode="guarded",
        tactical_root_verification=True,
    )
    neural_move = primary.choose_move(board, time_left_ms, move_time_ms=primary_ms)
    selected = neural_move
    guardian_depth = 0
    guardian_elapsed_ms = 0
    guardian_move = ""
    if guardian_triggered:
        guardian = SearchEngine(
            evaluator=evaluate_for_side_to_move_v2,
            time_manager=manager,
            # The normal guarded early-stop can stop at depth two and select an
            # immediate mate blunder.  Spend the bounded slice continuously.
            time_manager_mode="legacy",
            tactical_root_verification=False,
        )
        checked = guardian.choose_move(
            board, time_left_ms, move_time_ms=guardian_ms, max_depth=8
        )
        guardian_depth = guardian.stats.completed_depth
        guardian_elapsed_ms = guardian.stats.elapsed_ms
        guardian_move = checked.uci()
        # A depth-one/two opinion is not a guardian: the known failure shows it
        # can prefer a mate-in-one.  Require a completed depth-three search.
        if guardian_depth >= 3:
            selected = checked
    stats = primary.stats
    return {
        "round": int(row["round"]),
        "move_number": int(row["move_number"]),
        "variant": "halfkp_v3_guardian",
        "rated_move": row["played"],
        "stockfish_move": row["stockfish"],
        "move": selected.uci(),
        "matches_rated": selected.uci() == row["played"],
        "matches_stockfish": selected.uci() == row["stockfish"],
        "elapsed_ms": stats.elapsed_ms + guardian_elapsed_ms,
        "depth": stats.completed_depth,
        "nodes": stats.nodes,
        "qnodes": stats.qnodes,
        "best_move_changes": stats.best_move_changes,
        "maximum_score_swing": stats.maximum_score_swing,
        "critical_extension_used": stats.critical_extension_used,
        "critical_reasons": stats.critical_reasons,
        "tactical_rejections": stats.tactical_rejections,
        "tactical_liability": stats.tactical_liability,
        "stop_reason": stats.stop_reason,
        "mate_risk": mate_risk,
        "guardian_triggered": guardian_triggered,
        "guardian_budget_ms": guardian_ms,
        "guardian_depth": guardian_depth,
        "guardian_elapsed_ms": guardian_elapsed_ms,
        "guardian_move": guardian_move,
        "neural_move": neural_move.uci(),
    }


def replay(task: tuple[dict[str, str], str]) -> dict[str, object]:
    row, variant = task
    board = chess.Board(row["fen"])
    if variant == "halfkp_v3_guardian":
        return _replay_v3_guardian(board, row)
    evaluator: Callable[[chess.Board], int] | None = (
        evaluate_for_side_to_move_v2 if variant in {"v2", "v2_critical"} else None
    )
    if variant == "nnue":
        nnue = SparseNNUE.from_shipped_weights("training_data/nnue_residual_candidate.npz")

        def residual_evaluator(position: chess.Board) -> int:
            white_score = nnue.evaluate(position)
            white_score += evaluate_white(position)
            return white_score if position.turn == chess.WHITE else -white_score

        evaluator = residual_evaluator
    if variant.startswith("halfkp"):
        if variant in {"halfkp_v3_raw", "halfkp_v3_safety"}:
            v3 = HalfKPV3.from_shipped_weights("weights/halfkp_v3.npz")
            if not v3.enabled:
                raise RuntimeError("HalfKP v3 weights are unavailable")
            if variant == "halfkp_v3_raw":
                v3.safety_lambda = 0.0
            evaluator = v3
            engine = SearchEngine(
                evaluator=evaluator,
                time_manager=TimeManager("long_aggressive"),
                time_manager_mode="guarded",
                tactical_root_verification=True,
            )
            time_left_ms = int(float(row["clock_before"]) * 1_000)
            move = engine.choose_move(board, time_left_ms)
            stats = engine.stats
            return {
                "round": int(row["round"]),
                "move_number": int(row["move_number"]),
                "variant": variant,
                "rated_move": row["played"],
                "stockfish_move": row["stockfish"],
                "move": move.uci(),
                "matches_rated": move.uci() == row["played"],
                "matches_stockfish": move.uci() == row["stockfish"],
                "elapsed_ms": stats.elapsed_ms,
                "depth": stats.completed_depth,
                "nodes": stats.nodes,
                "qnodes": stats.qnodes,
                "best_move_changes": stats.best_move_changes,
                "maximum_score_swing": stats.maximum_score_swing,
                "critical_extension_used": stats.critical_extension_used,
                "critical_reasons": stats.critical_reasons,
                "tactical_rejections": stats.tactical_rejections,
                "tactical_liability": stats.tactical_liability,
                "stop_reason": stats.stop_reason,
            }
        weight_path = (
            "weights/halfkp_v2_fixedmate.npz"
            if variant == "halfkp_v2_fixedmate"
            else "weights/halfkp_v2.npz"
            if variant == "halfkp_v2"
            else "weights/halfkp.npz"
        )
        halfkp = HalfKPNNUE.from_shipped_weights(weight_path)
        if not halfkp.enabled:
            raise RuntimeError("HalfKP weights are unavailable")
        weight = (
            1.0
            if variant in {"halfkp", "halfkp_v2", "halfkp_v2_fixedmate"}
            else int(variant.removeprefix("halfkp")) / 100
        )
        evaluator = HalfKPBlend(halfkp, evaluate_for_side_to_move_v2, weight)
    engine = SearchEngine(
        evaluator=evaluator,
        time_manager=TimeManager("long_aggressive"),
        time_manager_mode="guarded",
        tactical_root_verification=True,
        critical_time_extension=variant == "v2_critical",
    )
    time_left_ms = int(float(row["clock_before"]) * 1_000)
    move = engine.choose_move(board, time_left_ms)
    stats = engine.stats
    return {
        "round": int(row["round"]),
        "move_number": int(row["move_number"]),
        "variant": variant,
        "rated_move": row["played"],
        "stockfish_move": row["stockfish"],
        "move": move.uci(),
        "matches_rated": move.uci() == row["played"],
        "matches_stockfish": move.uci() == row["stockfish"],
        "elapsed_ms": stats.elapsed_ms,
        "depth": stats.completed_depth,
        "nodes": stats.nodes,
        "qnodes": stats.qnodes,
        "best_move_changes": stats.best_move_changes,
        "maximum_score_swing": stats.maximum_score_swing,
        "critical_extension_used": stats.critical_extension_used,
        "critical_reasons": stats.critical_reasons,
        "tactical_rejections": stats.tactical_rejections,
        "tactical_liability": stats.tactical_liability,
        "stop_reason": stats.stop_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay current engine on rated positions")
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--positions", default="all")
    parser.add_argument("--round-min", type=int, default=1)
    parser.add_argument("--max-abs-eval", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variants", default="control,v2")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    wanted = (
        None
        if arguments.positions == "all"
        else {
            tuple(int(part) for part in item.split(":")) for item in arguments.positions.split(",")
        }
    )
    with arguments.analysis.open(encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if int(row["round"]) >= arguments.round_min
            and (wanted is None or (int(row["round"]), int(row["move_number"])) in wanted)
            and (
                arguments.max_abs_eval is None
                or abs(int(row["eval_before"])) <= arguments.max_abs_eval
            )
        ]
    variants = [item.strip() for item in arguments.variants.split(",") if item.strip()]
    allowed = {
        "control",
        "v2",
        "v2_critical",
        "nnue",
        "halfkp",
        "halfkp25",
        "halfkp50",
        "halfkp75",
        "halfkp_v2",
        "halfkp_v2_fixedmate",
        "halfkp_v3_raw",
        "halfkp_v3_safety",
        "halfkp_v3_guardian",
    }
    if not set(variants) <= allowed:
        raise SystemExit("unknown variant")
    tasks = [(row, variant) for row in rows for variant in variants]
    if arguments.workers == 1:
        results = [replay(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max(1, arguments.workers)) as executor:
            results = list(executor.map(replay, tasks))
    results.sort(key=lambda item: (item["round"], item["move_number"], item["variant"]))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for item in results:
        print(
            f"R{item['round']} {item['move_number']} {item['variant']}: "
            f"{item['move']} d{item['depth']} {item['elapsed_ms']}ms "
            f"reject={item['tactical_rejections']}"
        )


if __name__ == "__main__":
    main()
