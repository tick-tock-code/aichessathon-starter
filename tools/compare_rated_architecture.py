"""Summarise move-quality and search signatures from paired Stockfish CSVs."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess


def load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    for row in rows:
        for key in ("round", "move_number", "eval_before", "eval_after", "cp_loss"):
            row[key] = int(row[key])
        row["think_seconds"] = float(row["think_seconds"]) if row["think_seconds"] else None
        row["clock_after"] = float(row["clock_after"]) if row["clock_after"] else None
        sign = 1 if row["colour"] == "white" else -1
        row["mover_before"] = sign * row["eval_before"]
        row["mover_after"] = sign * row["eval_after"]
        board = chess.Board(row["fen"])
        move = chess.Move.from_uci(row["played"])
        row["in_check"] = board.is_check()
        row["capture"] = board.is_capture(move)
        row["gives_check"] = board.gives_check(move)
        row["legal_moves"] = board.legal_moves.count()
        row["forcing"] = row["in_check"] or row["capture"] or row["gives_check"]
        row["phase"] = sum(
            len(board.pieces(piece, colour)) * weight
            for colour in chess.COLORS
            for piece, weight in (
                (chess.KNIGHT, 1),
                (chess.BISHOP, 1),
                (chess.ROOK, 2),
                (chess.QUEEN, 4),
            )
        )
    return rows


def eligible(row: dict[str, Any]) -> bool:
    return (
        abs(row["eval_before"]) < 2_000
        and abs(row["eval_after"]) < 2_000
        and row["cp_loss"] < 5_000
    )


def metric(rows: list[dict[str, Any]]) -> dict[str, float]:
    clean = [row for row in rows if eligible(row)]
    competitive = [row for row in clean if abs(row["eval_before"]) <= 300]
    losses = [row["cp_loss"] for row in competitive]
    think = [row["think_seconds"] for row in rows if row["think_seconds"] is not None]
    clocks = [row["clock_after"] for row in rows if row["clock_after"] is not None]
    return {
        "moves": len(rows),
        "competitive": len(competitive),
        "acpl": statistics.fmean(losses) if losses else 0.0,
        "median": statistics.median(losses) if losses else 0.0,
        "top1": 100 * sum(row["played"] == row["stockfish"] for row in competitive)
        / max(1, len(competitive)),
        "loss50": 100 * sum(value >= 50 for value in losses) / max(1, len(losses)),
        "loss100": 100 * sum(value >= 100 for value in losses) / max(1, len(losses)),
        "loss200": 100 * sum(value >= 200 for value in losses) / max(1, len(losses)),
        "think": statistics.fmean(think) if think else 0.0,
        "min_clock": min(clocks) if clocks else 0.0,
    }


def format_metric(label: str, rows: list[dict[str, Any]]) -> str:
    m = metric(rows)
    return (
        f"| {label} | {m['competitive']:.0f} | {m['acpl']:.1f} | {m['median']:.1f} | "
        f"{m['top1']:.1f}% | {m['loss50']:.1f}% | {m['loss100']:.1f}% | "
        f"{m['loss200']:.1f}% | {m['think']:.2f}s | {m['min_clock']:.1f}s |"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--opponents", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ours = load(args.ours)
    opponents = load(args.opponents)
    with args.summary.open(encoding="utf-8-sig", newline="") as handle:
        summaries = list(csv.DictReader(handle))
    summary = {int(row["round"].split()[-1]): row for row in summaries}

    lines = [
        "# Rated-game architecture comparison",
        "",
        "Stockfish depth 14. ACPL is restricted to positions with pre-move evaluation within "
        "±300 cp and excludes mate/large-score discontinuities. This makes the comparison "
        "about decisions that could still affect the game.",
        "",
        "| Side/segment | positions | ACPL | median | SF top-1 | ≥50cp | ≥100cp | "
        "≥200cp | avg think | min clock |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        format_metric("Ours, all", ours),
        format_metric("Opponents, all", opponents),
        format_metric("Ours, R1-30", [r for r in ours if r["round"] <= 30]),
        format_metric("Opponents, R1-30", [r for r in opponents if r["round"] <= 30]),
        format_metric("Ours, R31-35", [r for r in ours if r["round"] >= 31]),
        format_metric("Opponents, R31-35", [r for r in opponents if r["round"] >= 31]),
        "",
        "## Recent games",
        "",
        "| Round | Result | Opponent | our ACPL/top-1 | opponent ACPL/top-1 |",
        "|---:|---|---|---:|---:|",
    ]
    ours_by_round: dict[int, list[dict[str, Any]]] = defaultdict(list)
    opp_by_round: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in ours:
        ours_by_round[row["round"]].append(row)
    for row in opponents:
        opp_by_round[row["round"]].append(row)
    for round_number in range(35, 30, -1):
        om = metric(ours_by_round[round_number])
        pm = metric(opp_by_round[round_number])
        game = summary[round_number]
        lines.append(
            f"| {round_number} | {game['result']} | {game['opponent']} | "
            f"{om['acpl']:.1f}/{om['top1']:.0f}% | {pm['acpl']:.1f}/{pm['top1']:.0f}% |"
        )

    lines += [
        "",
        "## Position types",
        "",
        "| Position type | our ACPL | opponent ACPL | our ≥100cp | opponent ≥100cp |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = {
        "Forcing move played": lambda r: r["forcing"],
        "Quiet move played": lambda r: not r["forcing"],
        "High complexity (≥30 legal)": lambda r: r["legal_moves"] >= 30,
        "Low complexity (<20 legal)": lambda r: r["legal_moves"] < 20,
        "Middlegame material (phase ≥12)": lambda r: r["phase"] >= 12,
        "Reduced material (phase <12)": lambda r: r["phase"] < 12,
    }
    for label, predicate in groups.items():
        om = metric([r for r in ours if predicate(r)])
        pm = metric([r for r in opponents if predicate(r)])
        lines.append(
            f"| {label} | {om['acpl']:.1f} | {pm['acpl']:.1f} | "
            f"{om['loss100']:.1f}% | {pm['loss100']:.1f}% |"
        )

    tipping = [
        row
        for row in ours
        if eligible(row) and row["mover_before"] >= -100 and row["mover_after"] <= -300
    ]
    tipping.sort(key=lambda row: row["mover_before"] - row["mover_after"], reverse=True)
    lines += [
        "",
        "## Largest avoidable tipping moves",
        "",
        "These moved us from no worse than -1.00 to at least -3.00.",
        "",
        "| Round | Move | Played | Stockfish | before → after | time |",
        "|---:|---:|---|---|---:|---:|",
    ]
    for row in tipping[:15]:
        lines.append(
            f"| {row['round']} | {row['move_number']} | {row['played']} | {row['stockfish']} | "
            f"{row['mover_before'] / 100:+.2f} → {row['mover_after'] / 100:+.2f} | "
            f"{row['think_seconds']:.2f}s |"
        )

    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
