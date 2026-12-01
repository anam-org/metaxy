"""Filters that select Dagster partitions of features with partitions."""

from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import dagster as dg
import ibis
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

    filters = mxd.build_feature_partition_filters(
        Daily, dg.DailyPartitionsDefinition("2026-11-01"), ["2026-11-30"], schema=nw.from_native(rows).collect_schema()
    )

    assert selected_ids(rows, filters) == ["a2", "b1"]


def test_dimensions_match_partitions_by_name(recording: type[mx.BaseFeature], rows: pl.DataFrame) -> None:
    partitions_def = dg.MultiPartitionsDefinition(
        {"dataset": dg.StaticPartitionsDefinition(["a", "b"]), "day": dg.DailyPartitionsDefinition("2026-11-01")}
    )
    key = dg.MultiPartitionKey({"dataset": "a", "day": "2026-11-30"})

    filters = mxd.build_feature_partition_filters(
        recording, partitions_def, [key], schema=nw.from_native(rows).collect_schema()
    )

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


@pytest.fixture
def wall_clock_rows() -> pl.DataFrame:
    """The same three local times in New York, as a date and as timestamps of several time zones."""
    local = [datetime(2026, 11, 29, 23), datetime(2026, 11, 30, 3), datetime(2026, 12, 1, 2)]
    new_york = ZoneInfo("America/New_York")
    return pl.DataFrame(
        {
            "id": ["before", "inside", "after"],
            "date": [t.date() for t in local],
            "naive": local,
            "utc": [t.replace(tzinfo=new_york).astimezone(UTC) for t in local],
            "new_york": [t.replace(tzinfo=new_york) for t in local],
        }
    ).with_columns(pl.col("new_york").dt.convert_time_zone("America/New_York"))


@pytest.mark.parametrize("column", ["date", "naive", "utc", "new_york"])
@pytest.mark.parametrize("engine", ["polars", "duckdb"])
def test_time_window_matches_the_column_type(wall_clock_rows: pl.DataFrame, column: str, engine: str) -> None:
    class Event(
        mx.BaseFeature,
        spec=mx.FeatureSpec(key=["dagster_partitions", "event", column], id_columns=["id"], partitions=[column]),
    ):
        id: str

    frame = nw.from_native(
        wall_clock_rows.lazy() if engine == "polars" else ibis.duckdb.connect().create_table("t", wall_clock_rows)
    )
    filters = mxd.build_feature_partition_filters(
        Event,
        dg.DailyPartitionsDefinition("2026-11-01", timezone="America/New_York"),
        ["2026-11-30"],
        schema=frame.collect_schema(),
    )

    assert frame.filter(*filters).select("id").collect()["id"].to_list() == ["inside"]


def test_date_column_rejects_hourly_windows() -> None:
    class Event(
        mx.BaseFeature,
        spec=mx.FeatureSpec(key=["dagster_partitions", "dated"], id_columns=["id"], partitions=["day"]),
    ):
        id: str
        day: date

    with pytest.raises(ValueError, match="needs time windows of whole days"):
        mxd.build_feature_partition_filters(
            Event,
            dg.HourlyPartitionsDefinition("2026-11-01-00:00"),
            ["2026-11-30-10:00"],
            schema=nw.Schema({"day": nw.Date()}),
        )


def test_time_window_needs_the_schema() -> None:
    class Daily(
        mx.BaseFeature,
        spec=mx.FeatureSpec(key=["dagster_partitions", "daily_without_schema"], id_columns=["id"], partitions=["day"]),
    ):
        id: str

    with pytest.raises(ValueError, match="need the feature's schema"):
        mxd.build_feature_partition_filters(Daily, dg.DailyPartitionsDefinition("2026-11-01"), ["2026-11-30"])
