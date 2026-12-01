"""Replay complete rated games while preserving search state between our moves."""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine_core import SearchEngine  # noqa: E402
from engine_time import TimeManager  # noqa: E402

CLOCK_PATTERN = re.compile(r"%clk (\d+):(\d+):(\d+(?:\.\d+)?)")
ROUND_PATTERN = re.compile(r"round-(\d+)")


def clock_seconds(comment: str) -> float | None:
    match = CLOCK_PATTERN.search(comment)
    if match is None:
        return None
    return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))


def replay(path: Path, player: str, reset_mode: str = "persist") -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        game = chess.pgn.read_game(handle)
    if game is None:
        return []
    colour = chess.WHITE if game.headers.get("White") == player else chess.BLACK
    match = ROUND_PATTERN.search(path.name)
    round_number = int(match.group(1)) if match else 0
    board = game.board()
    clock = 120.0
    engine = SearchEngine(
        time_manager=TimeManager("long_aggressive"),
        time_manager_mode="guarded",
    )
    results: list[dict[str, object]] = []
    for node in game.mainline():
        if board.turn == colour:
            if reset_mode == "fresh":
                engine = SearchEngine(
                    time_manager=TimeManager("long_aggressive"),
                    time_manager_mode="guarded",
                )
            elif reset_mode == "tt":
                engine.tt.clear()
            elif reset_mode == "ordering":
                engine.history.clear()
                for killers in engine.killers:
                    killers[:] = [None, None]
            elif reset_mode == "history":
                engine.history.clear()
            elif reset_mode == "killers":
                for killers in engine.killers:
                    killers[:] = [None, None]
            selected = engine.choose_move(board, max(1, int(clock * 1_000)))
            results.append(
                {
                    "round": round_number,
                    "reset_mode": reset_mode,
                    "move_number": board.fullmove_number,
                    "played": node.move.uci(),
                    "replayed": selected.uci(),
                    "match": selected == node.move,
                    "depth": engine.stats.completed_depth,
                    "elapsed_ms": engine.stats.elapsed_ms,
                    "tt_hits": engine.stats.tt_hits,
                    "rejections": engine.stats.tactical_rejections,
                }
            )
            after_clock = clock_seconds(node.comment)
            if after_clock is not None:
                clock = after_clock
        board.push(node.move)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay full rated games with persistent state")
    parser.add_argument("--games-dir", type=Path, required=True)
    parser.add_argument("--rounds", required=True)
    parser.add_argument("--player", default="Ticktocker")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--modes", default="persist")
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    rounds = {int(item) for item in arguments.rounds.split(",")}
    paths = [
        path
        for path in arguments.games_dir.glob("aichessathon-round-*.pgn")
        if (match := ROUND_PATTERN.search(path.name)) and int(match.group(1)) in rounds
    ]
    modes = [mode.strip() for mode in arguments.modes.split(",") if mode.strip()]
    if not set(modes) <= {"persist", "tt", "ordering", "history", "killers", "fresh"}:
        raise SystemExit("unknown reset mode")
    tasks = [(path, mode) for path in paths for mode in modes]
    with ProcessPoolExecutor(max_workers=max(1, arguments.workers)) as executor:
        groups = executor.map(
            replay,
            [task[0] for task in tasks],
            [arguments.player] * len(tasks),
            [task[1] for task in tasks],
        )
        results = [item for group in groups for item in group]
    results.sort(key=lambda item: (item["round"], item["reset_mode"], item["move_number"]))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for item in results:
        if not item["match"]:
            print(
                f"R{item['round']} {item['move_number']} {item['reset_mode']}: "
                f"{item['played']} -> "
                f"{item['replayed']} d{item['depth']} tt={item['tt_hits']}"
            )


if __name__ == "__main__":
    main()
