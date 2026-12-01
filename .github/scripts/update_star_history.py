"""Regenerate the README chart using GitHub's aggregate star history API."""

import json
import os
import re
from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path
from urllib.request import Request, urlopen
from xml.sax.saxutils import escape


def fetch_history(repository):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "XRAG-star-history",
        "X-GitHub-Api-Version": "2026-03-10",
    }
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"

    weeks = []
    url = f"https://api.github.com/repos/{repository}/stargazers/history?per_page=30"
    while url:
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            weeks.extend(json.load(response))
            next_page = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
        url = next_page.group(1) if next_page else None

    if not weeks:
        raise RuntimeError(f"GitHub returned no star history for {repository}")
    return weeks


def render_chart(repository, weeks):
    weeks = sorted(weeks, key=lambda week: week["week"])
    start = datetime.fromtimestamp(weeks[0]["week"], timezone.utc).date()
    latest_week = datetime.fromtimestamp(weeks[-1]["week"], timezone.utc).date()
    total = 0
    points = [(start, total)]
    for week in weeks:
        sunday = datetime.fromtimestamp(week["week"], timezone.utc).date()
        for offset, stars in enumerate(week["days"]):
            if stars:
                day = sunday + timedelta(days=offset)
                total += stars
                points.append((day, total))
    end = max(start + timedelta(days=1), latest_week, points[-1][0])

    left, right, top, bottom = 65, 758, 64, 245
    span = (end - start).days
    # Round the tick interval up to keep axis labels readable.
    target_step = max(1, ceil(total / 4))
    magnitude = 10 ** (len(str(target_step)) - 1)
    tick_step = ceil(target_step / magnitude) * magnitude
    ceiling = 4 * tick_step

    def x(day):
        return left + (right - left) * (day - start).days / span

    def y(count):
        return bottom - (bottom - top) * count / ceiling

    grid = []
    for count in range(0, ceiling + 1, tick_step):
        height = y(count)
        grid.append(
            f'<path d="M {left} {height:.1f} H {right}" stroke="#dbe3ec"/>'
            f'<text x="{left - 10}" y="{height + 4:.1f}" text-anchor="end">{count:,}</text>'
        )

    date_format = "%b %Y" if span >= 240 else "%b %d"
    offsets = [0, span] if span < 4 else [span * index // 4 for index in range(5)]
    for offset in offsets:
        day = start + timedelta(days=offset)
        grid.append(f'<text x="{x(day):.1f}" y="{bottom + 23}" text-anchor="middle">{day:{date_format}}</text>')

    segments = [f"M {left} {bottom}"]
    segments.extend(f"H {x(day):.1f} V {y(count):.1f}" for day, count in points[1:])
    segments.append(f"H {right}")
    line = " ".join(segments)
    name = escape(repository.split("/", 1)[1])
    axis = "\n    ".join(grid)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 294" width="800" height="294" role="img" aria-labelledby="title">
  <title id="title">{name} Star History, {total:,} stars</title>
  <rect x=".5" y=".5" width="799" height="293" rx="12" fill="#fff" stroke="#dbe3ec"/>
  <g font-family="system-ui, sans-serif" fill="#172b42">
    <text x="24" y="36" font-size="21" font-weight="650">{name} Star History</text>
    <text x="{right}" y="36" font-size="16" font-weight="650" text-anchor="end">{total:,} stars</text>
  </g>
  <g font-family="system-ui, sans-serif" font-size="12" fill="#475569">
    {axis}
  </g>
  <path d="{line}" fill="none" stroke="#1768c4" stroke-width="2.5" stroke-linejoin="round"/>
  <circle cx="{right}" cy="{y(total):.1f}" r="3.5" fill="#1768c4"/>
</svg>
"""


def main():
    repository = os.environ["GITHUB_REPOSITORY"]
    chart = render_chart(repository, fetch_history(repository))
    output = Path(__file__).resolve().parents[2] / "imgs" / "star-history.svg"
    output.write_text(chart, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
