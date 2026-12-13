"""Persisted WDS record schema and serialization contracts."""

import pyarrow as pa

from data.pipeline.record import MediaInput, ProcessedRecord, RecordItem
from data.wds.records import (
    RECORDS_SCHEMA,
    Media,
    MediaLocation,
    WDSRecord,
)
from data.wds.sample import sample_key_for


_EXPECTED_RECORDS_SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.string(), nullable=False),
        pa.field("subset", pa.string(), nullable=False),
        pa.field("split", pa.string(), nullable=False),
        pa.field("sample_key", pa.string(), nullable=False),
        pa.field(
            "media",
            pa.list_(
                pa.struct(
                    [
                        pa.field("media_id", pa.string(), nullable=False),
                        pa.field("member", pa.string(), nullable=False),
                        pa.field("mime_type", pa.string(), nullable=False),
                        pa.field("sha256", pa.string(), nullable=False),
                        pa.field("byte_size", pa.int64(), nullable=False),
                        pa.field("width", pa.int32()),
                        pa.field("height", pa.int32()),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field(
            "items",
            pa.list_(
                pa.struct(
                    [
                        pa.field("type", pa.string(), nullable=False),
                        pa.field("role", pa.string(), nullable=False),
                        pa.field("text", pa.string()),
                        pa.field("media_id", pa.string()),
                        pa.field("media_role", pa.string()),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field("metadata_json", pa.string(), nullable=False),
        pa.field(
            "locations",
            pa.list_(
                pa.struct(
                    [
                        pa.field("media_id", pa.string(), nullable=False),
                        pa.field("dataset_id", pa.string()),
                        pa.field("revision", pa.string()),
                        pa.field("shard", pa.string(), nullable=False),
                        pa.field("member", pa.string(), nullable=False),
                        pa.field("offset", pa.int64(), nullable=False),
                        pa.field("size", pa.int64(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
    ]
)


def test_derived_records_schema_matches_the_frozen_contract() -> None:
    """Keep dataclass inference byte-layout compatible with records.parquet."""

    assert RECORDS_SCHEMA == _EXPECTED_RECORDS_SCHEMA


def test_wds_record_combines_processed_and_materialized_fields() -> None:
    """Build a persisted row from logical content and TAR write results."""

    processed = ProcessedRecord(
        subset="default",
        split="train",
        id="000000",
        media=(
            MediaInput(
                media_id="m0",
                extension="jpg",
                mime_type="image/jpeg",
                payload=b"0123456789",
                width=16,
                height=16,
            ),
        ),
        items=(
            RecordItem(
                type="image",
                role="user",
                media_id="m0",
                media_role="understanding",
            ),
            RecordItem(type="text", role="user", text="question"),
        ),
        metadata={"source_row": 3, "source_file": "part.parquet"},
    )
    media = (
        Media(
            media_id="m0",
            member="media.000.jpg",
            mime_type="image/jpeg",
            sha256="0" * 64,
            byte_size=10,
            width=16,
            height=16,
        ),
    )
    sample_key = sample_key_for(processed.record_id)
    locations = (
        MediaLocation(
            media_id="m0",
            dataset_id=None,
            revision=None,
            shard="shards/shard-000000.tar",
            member=f"{sample_key}.media.000.jpg",
            offset=512,
            size=10,
        ),
    )

    record = WDSRecord.from_processed(
        processed,
        sample_key=sample_key,
        media=media,
        locations=locations,
    )

    assert record.record_id == "default/train/000000"
    assert record.items == processed.items
    assert record.media == media
    assert record.locations == locations
    assert record.to_dict()["items"] == [item.to_dict() for item in processed.items]
    assert record.metadata_json == '{"source_file":"part.parquet","source_row":3}'


def test_wds_record_allows_external_virtual_media_member() -> None:
    """Keep source sample identity out of generic logical record validation."""

    record_id = "default/train/000000"
    record = WDSRecord(
        record_id=record_id,
        subset="default",
        split="train",
        sample_key=sample_key_for(record_id),
        media=(
            Media(
                media_id="m0",
                member="media.000.jpg",
                mime_type="image/jpeg",
                sha256="0" * 64,
                byte_size=10,
                width=16,
                height=16,
            ),
        ),
        items=(
            RecordItem(
                type="image",
                role="user",
                media_id="m0",
                media_role="understanding",
            ),
        ),
        metadata_json="{}",
        locations=(
            MediaLocation(
                media_id="m0",
                dataset_id="source",
                revision="a" * 64,
                shard="shards/shard-000001.tar",
                member=f"{'b' * 64}.media.007.jpg",
                offset=512,
                size=10,
            ),
        ),
    )

    assert record.locations[0].member != (
        f"{record.sample_key}.{record.media[0].member}"
    )
