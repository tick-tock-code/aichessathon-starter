"""Compare the compact backend with a SearchEngine checkout when one is supplied."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import chess

from fast_search import FastSearch, position_from_board

POSITIONS = (
    chess.STARTING_FEN,
    "r1bq1rk1/ppp2ppp/2n5/2bpp3/4P3/2P1BN2/PPPQ1PPP/2N1R1K1 w - - 0 10",
    "8/2p5/3p4/3P1k2/2P5/5P2/6K1/8 w - - 0 1",
)


def measure_fast(time_ms: int) -> tuple[float, int]:
    elapsed = 0.0
    nodes = 0
    for fen in POSITIONS:
        board = chess.Board(fen)
        search = FastSearch()
        start = perf_counter()
        search.choose_move(position_from_board(board), 1_000, move_time_ms=time_ms, max_depth=8)
        elapsed += (perf_counter() - start) * 1_000
        nodes += search.nodes
    return elapsed / len(POSITIONS), round(nodes / (elapsed / 1_000))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--time-ms", type=int, default=100)
    arguments = parser.parse_args()
    fast_ms, fast_nps = measure_fast(arguments.time_ms)
    print(f"fast: {fast_ms:.1f} ms/position, {fast_nps:,} nodes/s")

    if arguments.reference_dir is None:
        return
    sys.path.insert(0, str(arguments.reference_dir.resolve()))
    from engine_core import SearchEngine

    elapsed = 0.0
    nodes = 0
    for fen in POSITIONS:
        board = chess.Board(fen)
        search = SearchEngine()
        start = perf_counter()
        search.choose_move(board, 1_000, move_time_ms=arguments.time_ms, max_depth=8)
        elapsed += (perf_counter() - start) * 1_000
        nodes += search.stats.nodes
    reference_ms = elapsed / len(POSITIONS)
    reference_nps = round(nodes / (elapsed / 1_000))
    print(f"reference: {reference_ms:.1f} ms/position, {reference_nps:,} nodes/s")
    print(f"node throughput: {fast_nps / reference_nps:.2f}x")


if __name__ == "__main__":
    main()
