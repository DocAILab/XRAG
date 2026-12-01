"""Download the original Star History chart for the README."""

import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

SVG = "{http://www.w3.org/2000/svg}"


def main():
    repository = os.environ["GITHUB_REPOSITORY"]
    query = urlencode({"repos": repository, "type": "Date"}, safe="/")
    headers = {"Accept": "image/svg+xml", "User-Agent": "XRAG-Star-History"}
    request = Request(f"https://api.star-history.com/svg?{query}", headers=headers)
    with urlopen(request, timeout=30) as response:
        if response.headers.get_content_type() != "image/svg+xml":
            raise RuntimeError("Star History did not return an SVG")
        if "no-store" in response.headers.get("Cache-Control", "").lower():
            raise RuntimeError("Star History could not render a chart")
        chart = response.read()

    root = ElementTree.fromstring(chart)
    labels = {"".join(text.itertext()).strip().casefold() for text in root.iter(f"{SVG}text")}
    if root.tag != f"{SVG}svg" or not {repository.casefold(), "github stars"} <= labels:
        raise RuntimeError(f"Star History did not return a chart for {repository}")

    output = Path(__file__).resolve().parents[2] / "imgs" / "star-history.svg"
    output.write_bytes(chart)


if __name__ == "__main__":
    main()
