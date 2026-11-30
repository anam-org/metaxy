"""Filters that select Dagster partitions of features with partitions."""

from datetime import UTC, datetime

import dagster as dg
import metaxy as mx
import metaxy.ext.dagster as mxd
import narwhals as nw
import polars as pl
import pytest


@pytest.fixture
def recording() -> type[mx.BaseFeature]:
    """A feature partitioned by `dataset` and by the day of `recorded_at`."""

    class Recording(
        mx.BaseFeature,
        spec=mx.FeatureSpec(
            key=["dagster_partitions", "recording"],
            id_columns=["recording_id"],
            partitions=["dataset", mx.Partition(name="day", column="recorded_at", transform="day")],
        ),
    ):
        recording_id: str
        dataset: str
        recorded_at: datetime

    return Recording


@pytest.fixture
def chunk() -> type[mx.BaseFeature]:
    """A feature partitioned by `dataset` only."""

    class Chunk(
        mx.BaseFeature,
        spec=mx.FeatureSpec(key=["dagster_partitions", "chunk"], id_columns=["chunk_id"], partitions=["dataset"]),
    ):
        chunk_id: str
        dataset: str

    return Chunk


@pytest.fixture
def rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["a1", "a2", "b1"],
            "dataset": ["a", "a", "b"],
            "recorded_at": [
                datetime(2026, 11, 29, 10, tzinfo=UTC),
                datetime(2026, 11, 30, 10, tzinfo=UTC),
                datetime(2026, 11, 30, 23, tzinfo=UTC),
            ],
        }
    )


def selected_ids(rows: pl.DataFrame, filters: list[nw.Expr]) -> list[str]:
    return nw.from_native(rows).filter(*filters).to_native()["id"].to_list() if filters else rows["id"].to_list()


def test_static_partition_key_selects_the_column_value(chunk: type[mx.BaseFeature], rows: pl.DataFrame) -> None:
    filters = mxd.build_feature_partition_filters(chunk, dg.StaticPartitionsDefinition(["a", "b"]), ["a"])

    assert selected_ids(rows, filters) == ["a1", "a2"]


def test_several_partition_keys_select_any_of_them(chunk: type[mx.BaseFeature], rows: pl.DataFrame) -> None:
    filters = mxd.build_feature_partition_filters(chunk, dg.StaticPartitionsDefinition(["a", "b"]), ["a", "b"])

    assert selected_ids(rows, filters) == ["a1", "a2", "b1"]


def test_time_window_partition_key_selects_the_window(rows: pl.DataFrame) -> None:
    class Daily(
        mx.BaseFeature,
        spec=mx.FeatureSpec(
            key=["dagster_partitions", "daily"],
            id_columns=["id"],
            partitions=[mx.Partition(name="day", column="recorded_at", transform="day")],
        ),
    ):
        id: str
        recorded_at: datetime

    filters = mxd.build_feature_partition_filters(Daily, dg.DailyPartitionsDefinition("2026-11-01"), ["2026-11-30"])

    assert selected_ids(rows, filters) == ["a2", "b1"]


def test_dimensions_match_partitions_by_name(recording: type[mx.BaseFeature], rows: pl.DataFrame) -> None:
    partitions_def = dg.MultiPartitionsDefinition(
        {"dataset": dg.StaticPartitionsDefinition(["a", "b"]), "day": dg.DailyPartitionsDefinition("2026-11-01")}
    )
    key = dg.MultiPartitionKey({"dataset": "a", "day": "2026-11-30"})

    filters = mxd.build_feature_partition_filters(recording, partitions_def, [key])

    assert selected_ids(rows, filters) == ["a2"]


def test_dimension_without_a_feature_partition_is_rejected(recording: type[mx.BaseFeature]) -> None:
    partitions_def = dg.MultiPartitionsDefinition(
        {"dataset": dg.StaticPartitionsDefinition(["a"]), "region": dg.StaticPartitionsDefinition(["eu"])}
    )

    with pytest.raises(ValueError, match=r"dimensions \['region'\] have no feature partitions"):
        mxd.build_feature_partition_filters(
            recording, partitions_def, [dg.MultiPartitionKey({"dataset": "a", "region": "eu"})]
        )


def test_single_dimension_needs_a_single_partition(recording: type[mx.BaseFeature]) -> None:
    with pytest.raises(ValueError, match="needs a feature with one partition"):
        mxd.build_feature_partition_filters(recording, dg.StaticPartitionsDefinition(["a"]), ["a"])


def test_feature_without_partitions_has_no_filters() -> None:
    class Plain(mx.BaseFeature, spec=mx.FeatureSpec(key=["dagster_partitions", "plain"], id_columns=["id"])):
        id: str

    assert mxd.build_feature_partition_filters(Plain, dg.StaticPartitionsDefinition(["a"]), ["a"]) == []
