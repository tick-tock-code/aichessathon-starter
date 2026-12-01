"""Print compact structural statistics for the downloaded Kaggle positions."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path


def percentile(sorted_values: list[int], fraction: float) -> int:
    return sorted_values[int(fraction * (len(sorted_values) - 1))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    arguments = parser.parse_args()
    rows = score_rows = mate_rows = 0
    games: Counter[str] = Counter()
    depths: Counter[int] = Counter()
    outcomes: Counter[tuple[str, str]] = Counter()
    with arguments.csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows += 1
            games[row["game_id"]] += 1
            outcomes[(row["white_result"], row["black_result"])] += 1
            score_rows += int(bool(row["score"]))
            mate_rows += int(bool(row["mate"]))
            if row["depth"]:
                depths[int(row["depth"])] += 1
    positions_per_game = sorted(games.values())
    ordered_depths = sorted(depths)
    depth_total = sum(depths.values())

    def depth_percentile(fraction: float) -> int:
        threshold = fraction * (depth_total - 1)
        seen = 0
        for depth in ordered_depths:
            seen += depths[depth]
            if seen > threshold:
                return depth
        return ordered_depths[-1]

    print(
        json.dumps(
            {
                "rows": rows,
                "games": len(games),
                "score_rows": score_rows,
                "mate_rows": mate_rows,
                "positions_per_game_median": statistics.median(positions_per_game),
                "positions_per_game_p90": percentile(positions_per_game, 0.9),
                "depth_p10": depth_percentile(0.1),
                "depth_median": depth_percentile(0.5),
                "depth_p90": depth_percentile(0.9),
                "outcomes": {
                    f"{white}:{black}": count
                    for (white, black), count in outcomes.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
