"""Benchmark a generated map page in headless Chrome and print the timings as JSON.

The page is copied with a measuring script appended, so the numbers come from
the real page code and data. Run it before and after a change to the page:

    uv run python tools/pagebench.py out/bangalore.html --chrome /path/to/chrome
"""

import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

RESULT = re.compile(r"<title>BENCH(.*?)</title>", re.DOTALL)
PROBE_PATH = Path(__file__).with_name("pagebench_probe.js")


def probed(page: str) -> str:
    """The page with the measuring script added just before the body closes."""
    if "</body>" not in page:
        raise ValueError("page has no closing body tag to attach the benchmark to")
    probe = PROBE_PATH.read_text(encoding="utf-8")
    return page.replace("</body>", f"<script>\n{probe}</script></body>")


def measure(page_path: Path, chrome: str) -> dict[str, float]:
    """Load the probed page in headless Chrome and read the timings back out of its title."""
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / "bench.html"
        copy.write_text(probed(page_path.read_text(encoding="utf-8")), encoding="utf-8")
        dom = subprocess.run(
            [chrome, "--headless", "--no-sandbox", "--window-size=1500,1000", "--dump-dom", copy.as_uri()],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        ).stdout
    found = RESULT.search(dom)
    if found is None:
        raise RuntimeError("the page did not report timings; it may have failed to load its scripts")
    timings: dict[str, float] = json.loads(found.group(1).replace("&quot;", '"'))
    return {"html_mb": round(page_path.stat().st_size / 1e6, 2), **timings}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("page", type=Path, help="a map page written by op-map map")
    parser.add_argument("--chrome", required=True, help="path to a Chrome or headless-shell binary")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.stdout.write(json.dumps(measure(args.page, args.chrome), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
