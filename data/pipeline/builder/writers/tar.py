"""Deterministic self-contained TAR writing and footprint accounting."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

from data.pipeline.record import MediaInput, ProcessedRecord
from data.utils.digest import Sha256Reader, Sha256Writer
from data.wds.records import Media, MediaLocation
from data.wds.sample import Sample, tar_member_name
from data.wds.shard_manifest import ShardManifestEntry
from data.pipeline.error import WDSBuildError


def _tar_info(name: str, size: int) -> tarfile.TarInfo:
    """Create canonical deterministic metadata for one regular TAR member."""

    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644
    info.type = tarfile.REGTYPE
    return info


def _member_footprint(size: int) -> int:
    """Return the TAR header and block-padded footprint of one member."""

    padded_size = (
        (size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE
    ) * tarfile.BLOCKSIZE
    return tarfile.BLOCKSIZE + padded_size


def _payload_size(media: MediaInput) -> int:
    """Resolve and validate the positive byte size of one media payload."""

    if isinstance(media.payload, bytes):
        size = len(media.payload)
    else:
        path = media.payload.expanduser().resolve()
        if not path.is_file():
            raise WDSBuildError(f"media payload does not exist: {path}")
        size = path.stat().st_size
    if size <= 0:
        raise WDSBuildError(f"media payload must not be empty: {media.media_id}")
    return size


def record_tar_footprint(record: ProcessedRecord) -> int:
    """Return the deterministic TAR member footprint of one complete sample."""

    sample = Sample.from_processed(record)
    json_bytes = sample.to_json_bytes()
    return _member_footprint(len(json_bytes)) + sum(
        _member_footprint(_payload_size(media)) for media in record.media
    )


class _TarShardFile:
    """Own one open deterministic TAR shard and its manifest state."""

    def __init__(self, root: Path, index: int) -> None:
        """Open one canonical uncompressed USTAR shard."""

        self._relative_path = f"shards/shard-{index:06d}.tar"
        self._path = root / f"{self._relative_path}.tmp"
        file = Sha256Writer(self._path.open("wb"))
        try:
            tar = tarfile.open(
                fileobj=file,
                mode="w",
                format=tarfile.USTAR_FORMAT,
            )
        except Exception:
            file.close()
            raise
        self._file: Sha256Writer | None = file
        self._tar: tarfile.TarFile | None = tar
        self._footprint: int = 0
        self._record_count: int = 0
        self._first_record_id: str | None = None
        self._last_record_id: str | None = None

    @property
    def footprint(self) -> int:
        """Return the accumulated TAR member footprint."""

        return self._footprint

    @property
    def record_count(self) -> int:
        """Return the number of complete records written to this shard."""

        return self._record_count

    def write(
        self,
        record: ProcessedRecord,
        sample: Sample,
        sample_key: str,
        *,
        json_bytes: bytes,
        media_sizes: tuple[int, ...],
        sample_footprint: int,
    ) -> tuple[tuple[Media, ...], tuple[MediaLocation, ...]]:
        """Write one prepared sample and return media metadata and locators."""

        self._add_bytes(f"{sample_key}.json", json_bytes)
        media: list[Media] = []
        locations: list[MediaLocation] = []
        for media_input, logical_media, size in zip(
            record.media,
            sample.media,
            media_sizes,
            strict=True,
        ):
            member_name = tar_member_name(sample_key, logical_media.member)
            offset, sha256 = self._add_media(member_name, media_input, size)
            media.append(
                Media(
                    media_id=media_input.media_id,
                    member=logical_media.member,
                    mime_type=media_input.mime_type,
                    sha256=sha256,
                    byte_size=size,
                    width=media_input.width,
                    height=media_input.height,
                )
            )
            locations.append(
                MediaLocation(
                    media_id=media_input.media_id,
                    dataset_id=None,
                    revision=None,
                    shard=self._relative_path,
                    member=member_name,
                    offset=offset,
                    size=size,
                )
            )

        self._footprint += sample_footprint
        self._record_count += 1
        self._first_record_id = self._first_record_id or record.record_id
        self._last_record_id = record.record_id
        return tuple(media), tuple(locations)

    def finish(self) -> ShardManifestEntry:
        """Successfully finish this shard and return its manifest entry."""

        if self._tar is None or self._file is None:
            raise RuntimeError("TAR shard is already finished")
        if self._first_record_id is None or self._last_record_id is None:
            raise RuntimeError("cannot finish an empty shard")

        tar = self._tar
        file = self._file
        self._tar = None
        self._file = None
        try:
            tar.close()
        finally:
            file.close()
        return ShardManifestEntry(
            shard=self._relative_path,
            sha256=file.sha256,
            byte_size=file.byte_count,
            record_count=self._record_count,
            first_record_id=self._first_record_id,
            last_record_id=self._last_record_id,
        )

    def discard(self) -> None:
        """Release this incomplete shard without producing a manifest entry."""

        tar = self._tar
        file = self._file
        self._tar = None
        self._file = None
        try:
            if tar is not None:
                tar.close()
        finally:
            if file is not None:
                file.close()

    def _add_bytes(self, name: str, data: bytes) -> None:
        """Append one in-memory regular member to this shard."""

        self._require_open().addfile(_tar_info(name, len(data)), io.BytesIO(data))

    def _add_media(
        self,
        name: str,
        media: MediaInput,
        size: int,
    ) -> tuple[int, str]:
        """Stream one media member and return its data offset and SHA-256."""

        tar = self._require_open()
        if isinstance(media.payload, bytes):
            source: BinaryIO = io.BytesIO(media.payload)
        else:
            source = media.payload.expanduser().resolve().open("rb")
        try:
            reader = Sha256Reader(source)
            info = _tar_info(name, size)
            offset = tar.offset + tarfile.BLOCKSIZE
            tar.addfile(info, reader)  # type: ignore[arg-type]
            if reader.byte_count != size:
                raise WDSBuildError(f"short media read while writing {name}")
            return offset, reader.sha256
        finally:
            source.close()

    def _require_open(self) -> tarfile.TarFile:
        """Return the open TAR handle or reject writes after closure."""

        if self._tar is None:
            raise RuntimeError("TAR shard is closed")
        return self._tar


class TarShardWriter:
    """Write ordered samples into deterministic size-targeted TAR shards."""

    def __init__(
        self,
        root: Path,
        target_bytes: int,
        *,
        start_index: int = 0,
    ) -> None:
        """Initialize shard rollover state under a staged dataset root."""

        self._root = root
        self._target_bytes = target_bytes
        self._current: _TarShardFile | None = None
        self._next_index: int = start_index
        self._entries: list[ShardManifestEntry] = []
        self._closed: bool = False

    def __enter__(self) -> TarShardWriter:
        """Return this shard writer for context-managed use."""

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Discard unfinished output without masking an active exception."""

        if self._closed:
            return
        if exc_type is None:
            try:
                self._discard_current()
            finally:
                self._closed = True
            raise RuntimeError("TarShardWriter exited without finish()")
        try:
            self._discard_current()
        except Exception:
            pass
        self._closed = True

    def write(
        self,
        record: ProcessedRecord,
        sample: Sample,
        sample_key: str,
    ) -> tuple[tuple[Media, ...], tuple[MediaLocation, ...]]:
        """Write one sample and return persisted media metadata and locators."""

        if self._closed:
            raise RuntimeError("TAR shard writer is already finished")
        json_bytes = sample.to_json_bytes()
        media_sizes = tuple(_payload_size(media) for media in record.media)
        sample_footprint = sum(
            _member_footprint(size) for size in media_sizes
        ) + _member_footprint(len(json_bytes))
        if (
            self._current is not None
            and self._current.record_count
            and self._current.footprint + sample_footprint > self._target_bytes
        ):
            self._finish_current()
        current = self._current
        if current is None:
            current = self._open_next()
        return current.write(
            record,
            sample,
            sample_key,
            json_bytes=json_bytes,
            media_sizes=media_sizes,
            sample_footprint=sample_footprint,
        )

    def finish(self) -> tuple[ShardManifestEntry, ...]:
        """Successfully finish all shards and return their manifest entries."""

        if self._closed:
            raise RuntimeError("TAR shard writer is already finished")
        self._finish_current()
        self._closed = True
        return tuple(self._entries)

    def _open_next(self) -> _TarShardFile:
        """Open the next canonical shard in the sequence."""

        if self._closed:
            raise RuntimeError("cannot open a shard after finishing the writer")
        if self._current is not None:
            raise RuntimeError("cannot open a shard while another is active")
        current = _TarShardFile(self._root, self._next_index)
        self._current = current
        self._next_index += 1
        return current

    def _finish_current(self) -> None:
        """Finalize the current shard and collect its manifest entry."""

        if self._current is None:
            return
        entry = self._current.finish()
        self._entries.append(entry)
        self._current = None

    def _discard_current(self) -> None:
        """Release the current incomplete shard without collecting an entry."""

        current = self._current
        self._current = None
        if current is not None:
            current.discard()
