"""Download public Chessathon PGNs from a team's public page."""

from __future__ import annotations

import argparse
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
from urllib.request import Request, urlopen


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.links.append({key: value or "" for key, value in attrs})


def fetch(url: str) -> str:
    request = Request(url, headers={"User-Agent": "Chessathon-analysis/1.0"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def links(html: str) -> list[dict[str, str]]:
    parser = LinkParser()
    parser.feed(html)
    return parser.links


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public Chessathon team PGNs")
    parser.add_argument("--team-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    origin = "https://aichessathon.com"
    team_html = fetch(f"{origin}/team/{arguments.team_id}")
    game_paths = list(
        dict.fromkeys(
            link["href"].split("?", 1)[0]
            for link in links(team_html)
            if link.get("href", "").startswith("/game/")
        )
    )
    arguments.out.mkdir(parents=True, exist_ok=True)
    for index, game_path in enumerate(game_paths, start=1):
        game_html = fetch(origin + game_path)
        download = next(
            (
                link
                for link in links(game_html)
                if link.get("download", "").endswith(".pgn")
                and link.get("href", "").startswith("data:application/x-chess-pgn")
            ),
            None,
        )
        if download is None:
            raise RuntimeError(f"PGN link missing from {game_path}")
        _, encoded = download["href"].split(",", 1)
        destination = arguments.out / download["download"]
        destination.write_text(unquote(encoded), encoding="utf-8")
        print(f"{index}/{len(game_paths)} {destination.name}", flush=True)


if __name__ == "__main__":
    main()
