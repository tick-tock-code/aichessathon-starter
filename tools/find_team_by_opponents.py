"""Find a public Chessathon team page from a distinctive opponent list."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.request import Request, urlopen


class TeamLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.team_urls: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        values = {key: value or "" for key, value in attrs}
        href = values.get("href", "").split("?", 1)[0]
        if href.startswith("/team/") and href not in self.team_urls:
            self.team_urls.append(href)


def fetch(url: str) -> str:
    request = Request(url, headers={"User-Agent": "Chessathon-analysis/1.0"})
    with urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("opponents", nargs="+")
    args = parser.parse_args()
    origin = "https://aichessathon.com"
    link_parser = TeamLinkParser()
    link_parser.feed(fetch(f"{origin}/leaderboard"))

    def match(path: str) -> str | None:
        html = fetch(origin + path)
        return path if all(name.casefold() in html.casefold() for name in args.opponents) else None

    with ThreadPoolExecutor(max_workers=12) as executor:
        matches = [path for path in executor.map(match, link_parser.team_urls) if path]
    for path in matches:
        print(origin + path)


if __name__ == "__main__":
    main()
