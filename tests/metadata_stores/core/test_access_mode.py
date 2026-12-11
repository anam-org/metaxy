"""Tests for AccessMode functionality in metadata stores."""

import multiprocessing
import sys
import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from metaxy.ext.delta import DeltaStorage
from metaxy.ext.duckdb import DuckDBEngine
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.exceptions import StoreNotOpenError
from metaxy.metadata_store.system import SystemTableStorage
from metaxy.models.feature import FeatureGraph


def test_explicit_read_mode(tmp_path: Path) -> None:
    """Test that stores can be opened explicitly in READ mode."""
    db_path = tmp_path / "test.duckdb"

    # First create the database
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)
    with store.open("w"):
        pass  # Just create the DB

    # Open in READ mode explicitly
    store2 = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store2:
        # Should be open
        assert store2._is_open


def test_explicit_write_mode(tmp_path: Path) -> None:
    """Test that stores can be opened explicitly in WRITE mode."""
    db_path = tmp_path / "test.duckdb"
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)

    # Open in WRITE mode explicitly
    with store.open("w"):
        assert store._is_open


def test_write_in_write_mode(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Test that write works when opened in WRITE mode."""
    db_path = tmp_path / "test.duckdb"
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)

    # Open in WRITE mode and write
    with store.open("w"):
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    # Verify data was written
    with store:
        df = store._read_feature(test_features["UpstreamFeatureA"])
        assert df is not None
        result = df.collect().to_polars()
        assert result.height == 1


def test_read_in_read_mode(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Test that read operations work in READ mode."""
    db_path = tmp_path / "test.duckdb"

    # First, create the table and write data in WRITE mode
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    # Now open in READ mode and read
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store:
        df = store._read_feature(test_features["UpstreamFeatureA"])
        assert df is not None


def _read_from_store(db_path: Path, result_queue: Any) -> None:
    """Helper function to read from store in a separate process."""
    try:
        store = MetadataStore(engine=DuckDBEngine(db_path))
        with store:
            # Try to list tables
            tables = store.engine.connection.list_tables()
            result_queue.put(("success", len(tables)))
    except Exception as e:
        result_queue.put(("error", str(e)))


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="DuckDB concurrent read access only works on Linux (uses range locks); macOS/Windows use exclusive file locks",
)
def test_concurrent_read_access_duckdb(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Test that multiple processes can read concurrently in READ mode."""
    db_path = tmp_path / "test.duckdb"

    # First, create the database and write some data
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    # Now try to read from multiple processes concurrently
    queue = multiprocessing.Queue()

    # Start first reader
    p1 = multiprocessing.Process(target=_read_from_store, args=(db_path, queue))
    p1.start()

    # Give it time to acquire the lock
    time.sleep(0.1)

    # Start second reader (should succeed because both are READ mode)
    p2 = multiprocessing.Process(target=_read_from_store, args=(db_path, queue))
    p2.start()

    # Wait for both to complete
    p1.join(timeout=5)
    p2.join(timeout=5)

    # Check results
    results = []
    while not queue.empty():
        results.append(queue.get())

    # Both should succeed
    assert len(results) == 2
    for status, value in results:
        assert status == "success", f"Reader failed with: {value}"


def _write_to_store(db_path: Path, sample_id: str, result_queue: Any) -> None:
    """Helper function to write to store in a separate process."""
    try:
        # Import here to avoid pickling issues
        from metaxy.models.feature import BaseFeature, FeatureGraph, FeatureSpec
        from metaxy.models.field import FieldSpec
        from metaxy.models.types import FeatureKey

        # Create test graph
        graph = FeatureGraph()
        with graph.use():

            class UpstreamFeatureA(
                BaseFeature,
                spec=FeatureSpec(
                    key=FeatureKey(["test_stores", "upstream_a"]),
                    id_columns=["sample_uid"],
                    fields=[
                        FieldSpec(key="frames", deps=[]),
                        FieldSpec(key="audio", deps=[]),
                    ],
                ),
            ):
                pass

        store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)
        with store.open("w"):
            metadata = pl.DataFrame(
                {
                    "sample_uid": [sample_id],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
                }
            )
            with graph.use():
                store.write(UpstreamFeatureA, metadata)
            result_queue.put(("success", sample_id))
    except Exception as e:
        result_queue.put(("error", str(e)))


def test_write_mode_exclusive_lock_duckdb(
    tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that WRITE mode prevents concurrent writes (exclusive lock).

    Note: This is a simplified test that just verifies WRITE mode opens successfully.
    Full concurrent locking behavior is complex to test with multiprocessing and DuckDB.
    """
    db_path = tmp_path / "test.duckdb"

    # Create the database first
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s0"],
                "metaxy_provenance_by_field": [{"frames": "h0", "audio": "h0"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    # Open in WRITE mode explicitly
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        # Should be able to write
        metadata2 = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata2)


def test_mode_parameter_passed_to_open(tmp_path: Path) -> None:
    """Test that mode parameter is properly passed to open() method."""
    db_path = tmp_path / "test.duckdb"

    # First create the database
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w"):
        pass  # Just create the DB

    # Open with READ mode (default)
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store:
        # Check that read_only flag is set in connection params (READ mode is default)
        assert isinstance(store.engine, DuckDBEngine)
        assert store.engine.connection_params.get("read_only") is True

    # Open with WRITE mode
    store2 = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store2.open("w"):
        # Check that read_only flag is not set (WRITE mode)
        # Note: the flag may be removed by open() or set to False
        assert isinstance(store2.engine, DuckDBEngine)
        assert store2.engine.connection_params.get("read_only") in (None, False)


def test_store_modes(test_graph: FeatureGraph, test_features: dict[str, Any], tmp_path: Path) -> None:
    """Test that a Delta Lake store works with explicit modes."""
    store_read = MetadataStore(engine=PolarsEngine(), storage=DeltaStorage(location=str(tmp_path / "delta_read")))
    store_write = MetadataStore(engine=PolarsEngine(), storage=DeltaStorage(location=str(tmp_path / "delta_write")))

    # Read mode
    with store_read:
        assert store_read._is_open

    # Write mode
    with store_write.open("w"):
        assert store_write._is_open
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store_write.write(test_features["UpstreamFeatureA"], metadata)


def test_mode_reset_between_opens(tmp_path: Path) -> None:
    """Test that store can be reopened with different modes."""
    db_path = tmp_path / "test.duckdb"

    # First create the database
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w"):
        pass  # Just create the DB

    # Now test reopening
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)

    # First open (READ)
    with store:
        assert store._is_open

    # After exiting, store should not be open
    assert not store._is_open

    # Second open - still READ
    with store:
        assert store._is_open

    # After exiting again
    assert not store._is_open


def test_record_feature_graph_snapshot_uses_write_mode(tmp_path: Path, test_graph: FeatureGraph) -> None:
    """Test that push_graph_snapshot works in WRITE mode."""
    db_path = tmp_path / "test.duckdb"

    # Open with WRITE mode
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)

    with store.open("w"):
        result = SystemTableStorage(store).push_graph_snapshot()
        assert result.project_version is not None


def test_drop_feature_metadata_in_write_mode(
    tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that drop_feature_metadata works in WRITE mode."""
    db_path = tmp_path / "test.duckdb"

    # Create some data first
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    # Now open in WRITE mode to drop
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store.open("w"):
        # Dropping should work
        store.drop_feature_metadata(test_features["UpstreamFeatureA"])


def test_with_store_pattern_works(tmp_path: Path) -> None:
    """Test that 'with store:' pattern always opens in READ mode."""
    db_path = tmp_path / "test.duckdb"

    # Create the DB first
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w"):
        pass

    # with store: always opens in READ mode regardless of auto_create_tables
    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)
    with store:
        assert store._is_open
        assert store._access_mode == "r"
    assert not store._is_open

    store2 = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store2:
        assert store2._is_open
        assert store2._access_mode == "r"
    assert not store2._is_open


def test_write_in_read_mode_raises(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Write operations raise StoreNotOpenError when store is in read mode."""
    db_path = tmp_path / "test.duckdb"

    # Create the DB first
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w"):
        pass

    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        with pytest.raises(StoreNotOpenError, match="open in read mode"):
            store.write(test_features["UpstreamFeatureA"], metadata)


def test_drop_in_read_mode_raises(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """drop_feature_metadata raises StoreNotOpenError when store is in read mode."""
    db_path = tmp_path / "test.duckdb"

    # Create with data
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=False)
    with store:
        with pytest.raises(StoreNotOpenError, match="open in read mode"):
            store.drop_feature_metadata(test_features["UpstreamFeatureA"])


def test_nested_write_mode_escalates(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Nested open("w") inside open("r") allows writes in the inner block.

    Uses Delta Lake storage because Delta has no physical read-only connection
    constraint (unlike DuckDB which locks the connection mode at open time).
    """
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    with store:
        assert store._access_mode == "r"

        with store.open("w"):
            assert store._access_mode == "w"
            metadata = pl.DataFrame(
                {
                    "sample_uid": ["s1"],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
                }
            )
            store.write(test_features["UpstreamFeatureA"], metadata)


def test_nested_write_mode_on_read_only_duckdb_raises(
    tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """A nested open("w") on a read-only DuckDB connection raises a Metaxy error, not a DuckDB one."""
    db_path = tmp_path / "test.duckdb"
    with MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True).open("w"):
        pass

    store = MetadataStore(engine=DuckDBEngine(db_path), auto_create_tables=True)
    metadata = pl.DataFrame(
        {
            "sample_uid": ["s1"],
            "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
        }
    )
    with store:
        with store.open("w"):
            with pytest.raises(StoreNotOpenError, match="Close the read session first") as exc_info:
                store.write(test_features["UpstreamFeatureA"], metadata)
    assert "DuckDBEngine" in str(exc_info.value)

    with store.open("w"):
        store.write(test_features["UpstreamFeatureA"], metadata)


def test_nested_write_mode_restores(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """After nested open("w") exits, mode reverts to "r".

    Uses Delta Lake storage because Delta has no physical read-only connection
    constraint (unlike DuckDB which locks the connection mode at open time).
    """
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    with store:
        assert store._access_mode == "r"

        with store.open("w"):
            assert store._access_mode == "w"

        # After exiting nested write, mode reverts to read
        assert store._access_mode == "r"
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        with pytest.raises(StoreNotOpenError, match="open in read mode"):
            store.write(test_features["UpstreamFeatureA"], metadata)


# ========== Nested __enter__/__exit__ (with store:) tests ==========


def test_nested_with_store_read_read(tmp_path: Path) -> None:
    """Nested `with store:` inside `with store:` keeps store open after inner exit."""
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    with store:
        assert store._is_open
        assert len(store._mode_stack) == 1

        with store:
            assert store._is_open
            assert len(store._mode_stack) == 2
            assert store._access_mode == "r"

        # After inner exit, store remains open at outer depth
        assert store._is_open
        assert len(store._mode_stack) == 1
        assert store._access_mode == "r"

    assert not store._is_open
    assert len(store._mode_stack) == 0


def test_nested_with_store_write_read(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Nested `with store:` (read) inside `with store.open("w"):` preserves write mode after inner exit."""
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    with store.open("w"):
        assert store._is_open
        assert store._access_mode == "w"

        with store:
            assert store._is_open
            assert len(store._mode_stack) == 2
            assert store._access_mode == "r"

        # After inner read exit, write mode is restored
        assert store._is_open
        assert len(store._mode_stack) == 1
        assert store._access_mode == "w"

        # Write still works in outer context
        metadata = pl.DataFrame(
            {
                "sample_uid": ["s1"],
                "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

    assert not store._is_open


def test_nested_three_levels_deep(tmp_path: Path) -> None:
    """Three levels of nesting unwind correctly."""
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    with store:
        assert len(store._mode_stack) == 1

        with store:
            assert len(store._mode_stack) == 2

            with store:
                assert len(store._mode_stack) == 3
                assert store._is_open

            assert len(store._mode_stack) == 2
            assert store._is_open

        assert len(store._mode_stack) == 1
        assert store._is_open

    assert len(store._mode_stack) == 0
    assert not store._is_open


def test_nested_with_store_exit_stack_cleanup(tmp_path: Path) -> None:
    """Exit stack is empty after all contexts exit."""
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )
    assert len(store._exit_stack) == 0

    with store:
        assert len(store._exit_stack) == 1

        with store:
            assert len(store._exit_stack) == 2

        assert len(store._exit_stack) == 1

    assert len(store._exit_stack) == 0


def test_nested_with_store_exception_in_inner(tmp_path: Path) -> None:
    """Inner exception properly unwinds both nesting levels."""
    store = MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location=str(tmp_path / "store")),
        auto_create_tables=True,
    )

    with pytest.raises(ValueError, match="test error"):
        with store:
            with store:
                raise ValueError("test error")

    assert not store._is_open
    assert len(store._mode_stack) == 0
    assert len(store._exit_stack) == 0
