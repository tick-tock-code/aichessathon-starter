"""Fixed-clock runtime comparison for the HalfKP candidates."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import fmean
from time import perf_counter

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from engine_core import SearchEngine  # noqa: E402
from engine_eval import evaluate_for_side_to_move_v2  # noqa: E402
from engine_halfkp import HalfKPNNUE  # noqa: E402
from engine_halfkp_v3 import HalfKPV3  # noqa: E402
from engine_time import TimeManager  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analysis", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--positions", type=int, default=20)
    p.add_argument("--move-ms", type=int, default=250)
    a = p.parse_args()
    with a.analysis.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))[: a.positions]
    v3_raw = HalfKPV3.from_shipped_weights("weights/halfkp_v3.npz")
    v3_safety = v3_raw.fork()
    v3_raw.safety_lambda = 0.0
    evaluators = {
        "control": evaluate_for_side_to_move_v2,
        "halfkp": HalfKPNNUE.from_shipped_weights(),
        "halfkp_v2": HalfKPNNUE.from_shipped_weights("weights/halfkp_v2.npz"),
        "halfkp_v2_fixedmate": HalfKPNNUE.from_shipped_weights("weights/halfkp_v2_fixedmate.npz"),
        "halfkp_v3_raw": v3_raw,
        "halfkp_v3_safety": v3_safety,
    }
    output: list[dict[str, object]] = []
    for name, evaluator in evaluators.items():
        for row in rows:
            board = chess.Board(row["fen"])
            search = SearchEngine(
                evaluator=evaluator,
                time_manager=TimeManager("long_aggressive"),
                time_manager_mode="guarded",
            )
            start = perf_counter()
            search.choose_move(board, 120_000, move_time_ms=a.move_ms)
            elapsed = (perf_counter() - start) * 1_000
            output.append(
                {
                    "variant": name,
                    "round": int(row["round"]),
                    "move_number": int(row["move_number"]),
                    "elapsed_ms": elapsed,
                    "nodes": search.stats.nodes + search.stats.qnodes,
                    "depth": search.stats.completed_depth,
                }
            )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    for name in evaluators:
        subset = [x for x in output if x["variant"] == name]
        elapsed = sum(float(x["elapsed_ms"]) for x in subset)
        nps = sum(int(x["nodes"]) for x in subset) / (elapsed / 1000)
        depth = fmean(int(x["depth"]) for x in subset)
        print(
            f"{name}: nps={nps:.0f} depth={depth:.2f} "
            f"elapsed={elapsed / len(subset):.1f}ms"
        )


if __name__ == "__main__":
    main()
