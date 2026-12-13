"""Content-digest validation and streaming helpers."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import BinaryIO, Final


_FILE_READ_CHUNK_BYTES: Final[int] = 8 * 1024 * 1024
_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")


class Sha256Reader:
    """Binary reader that hashes and counts bytes as a consumer reads them."""

    def __init__(self, file: BinaryIO) -> None:
        """Wrap a readable binary stream with SHA-256 accounting."""

        self._file = file
        self._digest = hashlib.sha256()
        self.byte_count = 0

    def read(self, size: int = -1) -> bytes:
        """Read bytes while updating the digest and byte count."""

        data = self._file.read(size)
        self._digest.update(data)
        self.byte_count += len(data)
        return data

    @property
    def sha256(self) -> str:
        """Return the digest of all bytes read so far."""

        return self._digest.hexdigest()


class Sha256Writer(io.RawIOBase):
    """Binary writer that hashes and counts the exact bytes emitted."""

    def __init__(self, file: BinaryIO) -> None:
        """Wrap a writable binary stream with SHA-256 accounting."""

        super().__init__()
        self._file = file
        self._digest = hashlib.sha256()
        self.byte_count = 0

    def writable(self) -> bool:
        """Declare the stream writable to buffered I/O consumers."""

        return True

    def seekable(self) -> bool:
        """Expose forward-only output semantics."""

        return False

    def write(self, data: bytes | bytearray) -> int:
        """Write a complete buffer and account for those exact bytes."""

        value = bytes(data)
        written = self._file.write(value)
        if written != len(value):
            raise OSError("short write while computing SHA-256")
        self._digest.update(value)
        self.byte_count += written
        return written

    def tell(self) -> int:
        """Return the physical output offset."""

        return self._file.tell()

    def flush(self) -> None:
        """Flush buffered physical output."""

        if not self.closed:
            self._file.flush()

    def close(self) -> None:
        """Close the physical output exactly once."""

        if self.closed:
            return
        try:
            super().close()
        finally:
            self._file.close()

    @property
    def sha256(self) -> str:
        """Return the digest of all bytes written so far."""

        return self._digest.hexdigest()


def is_sha256_digest(value: object) -> bool:
    """Return whether a value is one lowercase SHA-256 hexadecimal digest."""

    return isinstance(value, str) and _SHA256_PATTERN.fullmatch(value) is not None


def validate_sha256_digest(value: object, name: str) -> None:
    """Require one lowercase SHA-256 hexadecimal digest."""

    if not is_sha256_digest(value):
        raise ValueError(
            f"{name} must be a 64-character lowercase SHA-256 digest"
        )


def _iter_file_chunks(path: Path) -> Iterator[bytes]:
    """Yield a file in bounded binary chunks."""

    with path.open("rb") as file:
        while chunk := file.read(_FILE_READ_CHUNK_BYTES):
            yield chunk


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 digest of a file's contents."""

    digest = hashlib.sha256()
    for chunk in _iter_file_chunks(path):
        digest.update(chunk)
    return digest.hexdigest()


def framed_sha256(fields: Iterable[bytes]) -> str:
    """Hash length-delimited byte fields without concatenation ambiguity."""

    digest = hashlib.sha256()
    for field in fields:
        if not isinstance(field, bytes):
            raise TypeError("SHA-256 fields must be bytes")
        digest.update(len(field).to_bytes(8, "big"))
        digest.update(field)
    return digest.hexdigest()


def git_blob_sha1(path: Path, size: int) -> str:
    """Return the Git blob SHA-1 for a file with the declared byte size."""

    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode())
    for chunk in _iter_file_chunks(path):
        digest.update(chunk)
    return digest.hexdigest()
