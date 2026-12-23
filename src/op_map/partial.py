"""Write downloads so that an interrupted one is never mistaken for a finished file.

Every fetch step skips a file that already exists. A download that died half
way would otherwise leave a short file behind and be skipped for ever after.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests

from .overpass import USER_AGENT

PART_SUFFIX = ".part"
DOWNLOAD_CHUNK_BYTES = 1 << 20
REQUEST_TIMEOUT_S = 120


@contextmanager
def completed(path: Path) -> Iterator[Path]:
    """Hand out a scratch path beside the target; move it into place only if the body succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + PART_SUFFIX)
    try:
        yield part
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def download(url: str, path: Path) -> None:
    """Stream one file to disk."""
    with requests.get(
        url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=REQUEST_TIMEOUT_S
    ) as response:
        response.raise_for_status()
        with path.open("wb") as handle:
            for chunk in response.iter_content(DOWNLOAD_CHUNK_BYTES):
                handle.write(chunk)
