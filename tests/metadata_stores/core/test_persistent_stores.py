"""Store-agnostic tests for persistent metadata stores.

These tests run against all persistent store implementations
(Delta Lake, DuckDB, etc.) using pytest-cases parametrization.
"""

from collections.abc import Iterator
from typing import Any

import narwhals as nw
import polars as pl
import pytest
from metaxy.metadata_store import (
    FeatureNotFoundError,
    MetadataSchemaError,
    MetadataStore,
    StoreNotOpenError,
)
from metaxy.metadata_store.system import FEATURE_VERSIONS_KEY, SystemTableStorage
from metaxy.models.feature import FeatureGraph
from metaxy.utils import collect_to_polars
from polars.testing import assert_frame_equal

# Context Manager Tests


def test_store_requires_context_manager(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that operations outside context manager raise error."""
    data = pl.DataFrame(
        {
            "sample_uid": [1, 2],
            "metaxy_provenance_by_field": [
                {"frames": "h1", "audio": "h1"},
                {"frames": "h2", "audio": "h2"},
            ],
        }
    )

    # Should not be able to write without opening
    with pytest.raises(StoreNotOpenError):
        persistent_store.write(test_features["UpstreamFeatureA"], data)

    # Should not be able to read without opening
    with pytest.raises(StoreNotOpenError):
        persistent_store.read(test_features["UpstreamFeatureA"])


def test_store_context_manager(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that store works as a context manager."""
    with persistent_store.open("w") as store:
        # Store should be open
        assert store._is_open

        # Can perform operations
        data = pl.DataFrame(
            {
                "sample_uid": [1],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], data)

    # After exiting, should be closed
    assert not persistent_store._is_open


# Basic CRUD Tests


def test_write_and_read(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test basic write and read operations."""
    with persistent_store.open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                "path": ["/data/1.mp4", "/data/2.mp4", "/data/3.mp4"],
                "metaxy_provenance_by_field": [
                    {"frames": "hash1", "audio": "hash1"},
                    {"frames": "hash2", "audio": "hash2"},
                    {"frames": "hash3", "audio": "hash3"},
                ],
            }
        )

        store.write(test_features["UpstreamFeatureA"], metadata)
        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"]))

        assert len(result) == 3
        assert "sample_uid" in result.columns
        assert "metaxy_provenance_by_field" in result.columns
        assert "path" in result.columns


def test_write_invalid_schema(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that writing without provenance_by_field column raises error."""
    with persistent_store.open("w") as store:
        invalid_df = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                "path": ["/a", "/b", "/c"],
            }
        )

        with pytest.raises(MetadataSchemaError, match="metaxy_provenance_by_field"):
            store.write(test_features["UpstreamFeatureA"], invalid_df)


def test_write_append(persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Test that writes are append-only."""
    with persistent_store.open("w") as store:
        df1 = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                "metaxy_provenance_by_field": [
                    {"frames": "h1", "audio": "h1"},
                    {"frames": "h2", "audio": "h2"},
                ],
            }
        )

        df2 = pl.DataFrame(
            {
                "sample_uid": [3, 4],
                "metaxy_provenance_by_field": [
                    {"frames": "h3", "audio": "h3"},
                    {"frames": "h4", "audio": "h4"},
                ],
            }
        )

        store.write(test_features["UpstreamFeatureA"], df1)
        store.write(test_features["UpstreamFeatureA"], df2)

        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"]))
        assert len(result) == 4
        assert set(result["sample_uid"].to_list()) == {1, 2, 3, 4}


def test_read_with_filters(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test reading with Polars filter expressions."""
    with persistent_store.open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                "metaxy_provenance_by_field": [
                    {"frames": "h1", "audio": "h1"},
                    {"frames": "h2", "audio": "h2"},
                    {"frames": "h3", "audio": "h3"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

        result = collect_to_polars(
            store.read(
                test_features["UpstreamFeatureA"],
                filters=[nw.col("sample_uid") > 1],
            )
        )

        assert len(result) == 2
        assert set(result["sample_uid"].to_list()) == {2, 3}


def test_read_with_column_selection(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test reading specific columns."""
    with persistent_store.open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                "path": ["/a", "/b", "/c"],
                "metaxy_provenance_by_field": [
                    {"frames": "h1", "audio": "h1"},
                    {"frames": "h2", "audio": "h2"},
                    {"frames": "h3", "audio": "h3"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

        result = collect_to_polars(
            store.read(
                test_features["UpstreamFeatureA"],
                columns=["sample_uid", "metaxy_provenance_by_field"],
            )
        )

        assert set(result.columns) == {"sample_uid", "metaxy_provenance_by_field"}
        assert "path" not in result.columns


def test_read_nonexistent_feature(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that reading nonexistent feature raises error."""
    with persistent_store.open("w") as store:
        with pytest.raises(FeatureNotFoundError):
            store.read(test_features["UpstreamFeatureA"])


# Feature Existence Tests


def test_has_feature_local(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test has_feature for local store."""
    with persistent_store.open("w") as store:
        assert not store.has_feature(test_features["UpstreamFeatureA"], check_fallback=False)

        metadata = pl.DataFrame(
            {
                "sample_uid": [1],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

        assert store.has_feature(test_features["UpstreamFeatureA"], check_fallback=False)
        assert not store.has_feature(test_features["UpstreamFeatureB"], check_fallback=False)


# System Tables Tests


def test_system_tables(persistent_store: MetadataStore, test_features: dict[str, Any]) -> None:
    """Test that system tables work correctly.

    Args:
        persistent_store: Store fixture (unopened)
        test_graph: Registry with test features
    """

    with persistent_store.open("w") as store:
        # Write data and record version
        data = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                "metaxy_provenance_by_field": [
                    {"frames": "h1", "audio": "h1"},
                    {"frames": "h2", "audio": "h2"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureA"], data)
        SystemTableStorage(store).push_graph_snapshot()

        # Read system table
        version_history = collect_to_polars(store.read(FEATURE_VERSIONS_KEY, with_feature_history=True))

        assert len(version_history) > 0
        assert "feature_key" in version_history.columns
        assert "metaxy_feature_version" in version_history.columns
        assert "recorded_at" in version_history.columns


@pytest.fixture
def system_table_store(persistent_store: MetadataStore, test_graph: FeatureGraph) -> Iterator[MetadataStore]:
    """Open persistent store whose system tables hold the snapshot of the test graph."""
    with persistent_store.open("w") as store:
        SystemTableStorage(store).push_graph_snapshot()
        yield store


@pytest.fixture
def test_graph_feature_keys(test_graph: FeatureGraph) -> set[str]:
    """Feature keys of the test graph, as stored in the system tables."""
    return {key.to_string() for key in test_graph.feature_definitions_by_key}


def test_read_system_table_with_default_arguments(
    system_table_store: MetadataStore, test_graph_feature_keys: set[str]
) -> None:
    """A system table read with default arguments returns every row of the table."""
    default_read = collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY))

    assert set(default_read["feature_key"]) == test_graph_feature_keys
    assert_frame_equal(
        default_read,
        collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY, with_feature_history=True)),
        check_row_order=False,
    )


def test_read_system_table_rejects_feature_version_without_feature_history(system_table_store: MetadataStore) -> None:
    """A system table read without feature history does not accept a feature version."""
    with pytest.raises(ValueError, match="Cannot specify feature_version when reading system table"):
        system_table_store.read(FEATURE_VERSIONS_KEY, feature_version="abc")


def test_read_system_table_warns_on_feature_version(
    system_table_store: MetadataStore, test_graph_feature_keys: set[str]
) -> None:
    """A feature version does not select rows of a system table and is deprecated."""
    with pytest.warns(DeprecationWarning, match="Passing `feature_version` when reading a system table is deprecated"):
        assert (
            set(
                collect_to_polars(
                    system_table_store.read(FEATURE_VERSIONS_KEY, feature_version="abc", with_feature_history=True)
                )["feature_key"]
            )
            == test_graph_feature_keys
        )


def test_soft_delete_rejects_system_table(system_table_store: MetadataStore) -> None:
    """A soft delete of a system table raises and leaves the table unchanged."""
    before = collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY))

    with pytest.raises(NotImplementedError, match="does not support soft deletes for system tables"):
        system_table_store.delete(FEATURE_VERSIONS_KEY, filters=None)

    assert_frame_equal(before, collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY)), check_row_order=False)


def test_hard_delete_removes_matching_system_table_rows(
    system_table_store: MetadataStore, test_graph_feature_keys: set[str]
) -> None:
    """A hard delete of a system table removes the rows that match the filters and keeps the others."""
    deleted_key = min(test_graph_feature_keys)

    system_table_store.delete(FEATURE_VERSIONS_KEY, filters=nw.col("feature_key") == deleted_key, soft=False)

    assert set(
        collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY))["feature_key"]
    ) == test_graph_feature_keys - {deleted_key}


def test_hard_delete_without_filters_removes_all_system_table_rows(system_table_store: MetadataStore) -> None:
    """A hard delete of a system table without filters removes every row of the table."""
    system_table_store.delete(FEATURE_VERSIONS_KEY, filters=None, soft=False)

    assert collect_to_polars(system_table_store.read(FEATURE_VERSIONS_KEY)).is_empty()


def test_read_system_table_applies_filters(system_table_store: MetadataStore, test_graph: FeatureGraph) -> None:
    """The `filters` parameter selects rows of a system table."""
    selected_key = next(iter(test_graph.feature_definitions_by_key))

    assert collect_to_polars(
        system_table_store.read(
            FEATURE_VERSIONS_KEY,
            filters=[nw.col("metaxy_feature_version") == test_graph.get_feature_version(selected_key)],
        )
    )["feature_key"].to_list() == [selected_key.to_string()]


# Display/Repr Tests


def test_display(persistent_store: MetadataStore) -> None:
    """Test display method works when store is closed and open."""
    # Should work when closed
    display_closed = persistent_store.display()
    assert len(display_closed) > 0

    with persistent_store.open("w") as store:
        # Should work when open
        display_open = store.display()
        assert len(display_open) > 0


# Nested Context Manager Tests


def test_nested_context_managers(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that nested context managers work correctly.

    Args:
        persistent_store: Store fixture (unopened)
        test_graph: Registry with test features
    """
    with persistent_store as store1:
        # Nest another context (simulates fallback opening)
        with store1.open("w") as store2:
            assert store1 is store2
            assert store1._is_open

            metadata = pl.DataFrame(
                {
                    "sample_uid": [1],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
                }
            )
            store1.write(test_features["UpstreamFeatureA"], metadata)

        # Should still be open after inner context exits
        assert store1._is_open
        result = collect_to_polars(store1.read(test_features["UpstreamFeatureA"]))
        assert len(result) == 1

    # Now should be closed after outer context exits
    assert not persistent_store._is_open


# Multiple Features Tests


def test_multiple_features(
    persistent_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test storing multiple features in same store.

    Args:
        persistent_store: Store fixture (unopened)
        test_graph: Registry with test features
    """
    with persistent_store.open("w") as store:
        # Write feature A
        data_a = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                "metaxy_provenance_by_field": [
                    {"frames": "h1", "audio": "h1"},
                    {"frames": "h2", "audio": "h2"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureA"], data_a)

        # Write feature B
        data_b = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                "metaxy_provenance_by_field": [
                    {"default": "h1"},
                    {"default": "h2"},
                    {"default": "h3"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureB"], data_b)

        # Read both
        result_a = collect_to_polars(store.read(test_features["UpstreamFeatureA"]))
        result_b = collect_to_polars(store.read(test_features["UpstreamFeatureB"]))

        assert len(result_a) == 2
        assert len(result_b) == 3
