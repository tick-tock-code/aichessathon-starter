"""Deterministic time-manager experiment; never included in a submission."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_time import TimeManager  # noqa: E402

POSITIONS = {
    "start": chess.STARTING_FEN,
    "quiet_opening": "r1bq1rk1/ppp1bppp/2np1n2/8/2BPP3/2N2N2/PPPQ1PPP/R3K2R w KQ - 4 8",
    "open_centre": "r1bq1rk1/pp3ppp/2nbpn2/3p4/3P4/2N1PN2/PPQ1BPPP/R3K2R w KQ - 0 9",
    "checking_evasion": "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
    "forcing_mate": "6k1/5pp1/8/8/8/6K1/5Q2/7k w - - 0 1",
    "rook_endgame": "8/5pk1/1p4p1/1P1K4/8/6P1/5P2/8 w - - 0 38",
}


def run(scale: float, time_left_ms: int) -> list[dict[str, object]]:
    """Search each fixed FEN from fresh state and return comparable telemetry."""
    previous = os.environ.get("CHESSATHON_TIME_SCALE")
    os.environ["CHESSATHON_TIME_SCALE"] = str(scale)
    try:
        manager = TimeManager("long_aggressive")
        rows: list[dict[str, object]] = []
        for name, fen in POSITIONS.items():
            board = chess.Board(fen)
            search = SearchEngine(time_manager=manager, time_manager_mode="guarded")
            move = search.choose_move(board, time_left_ms)
            stats = search.stats
            rows.append(
                {
                    "position": name,
                    "scale": scale,
                    "move": move.uci(),
                    "elapsed_ms": stats.elapsed_ms,
                    "soft_ms": stats.allocated_soft_ms,
                    "hard_ms": stats.allocated_hard_ms,
                    "depth": stats.completed_depth,
                    "nodes": stats.nodes,
                    "aborted_depth": stats.aborted_depth,
                    "next_iteration_skipped": stats.next_iteration_skipped,
                }
            )
        return rows
    finally:
        if previous is None:
            os.environ.pop("CHESSATHON_TIME_SCALE", None)
        else:
            os.environ["CHESSATHON_TIME_SCALE"] = previous


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-FEN time allocation measurements")
    parser.add_argument("--scales", default="1.0,1.6")
    parser.add_argument("--time-left-ms", type=int, default=120_000)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    scales = [float(item) for item in arguments.scales.split(",")]
    rows = [row for scale in scales for row in run(scale, arguments.time_left_ms)]
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(
            "{scale:.1f} {position}: {elapsed_ms}ms / {soft_ms}ms, depth {depth}, "
            "nodes {nodes}, {move}".format(**row)
        )


if __name__ == "__main__":
    main()
