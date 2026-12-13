"""Metadata-aware caching for small immutable text resources."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


def read_text_resource(path: Path | str, *, strip: bool = False) -> str:
    """Read UTF-8 text while reusing unchanged files within this process."""

    resolved = Path(path).resolve()
    metadata = resolved.stat()
    return _read_text_resource_cached(
        str(resolved),
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        strip,
    )


@lru_cache(maxsize=128)
def _read_text_resource_cached(
    path: str,
    device: int,
    inode: int,
    size: int,
    modified_ns: int,
    strip: bool,
) -> str:
    """Cache one file revision; metadata arguments deliberately form the key."""

    del device, inode, size, modified_ns
    text = Path(path).read_text(encoding="utf-8")
    return text.strip() if strip else text
