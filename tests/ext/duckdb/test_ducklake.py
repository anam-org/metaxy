"""DuckDB + DuckLake metadata store tests."""

from pathlib import Path

import polars as pl
import pytest
from metaxy import BaseFeature, HashAlgorithm
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ducklake import DuckLakeStorageConfig
from metaxy.metadata_store import MetadataStore

from tests.metadata_stores.shared import (
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    IbisMapTests,
    MapDtypeTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
)


@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.duckdb
@pytest.mark.ducklake
class TestDuckDBDuckLake(
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    IbisMapTests,
    MapDtypeTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
):
    @pytest.fixture
    def store(self, tmp_path: Path) -> MetadataStore:
        from metaxy.ext.ducklake import DuckLakeConfig

        return MetadataStore(
            engine=DuckDBEngine(tmp_path / "test_ducklake.duckdb"),
            storage=DuckLakeStorageConfig(
                ducklake=DuckLakeConfig.model_validate(
                    {
                        "alias": "integration_lake",
                        "catalog": {"type": "duckdb", "uri": str(tmp_path / "ducklake_catalog.duckdb")},
                        "storage": {"type": "local", "path": str(tmp_path / "ducklake_storage")},
                    }
                )
            ),
            hash_algorithm=HashAlgorithm.XXHASH64,
        )

    @pytest.fixture
    def named_store(self, tmp_path: Path) -> MetadataStore:
        from metaxy.ext.ducklake import DuckLakeConfig

        return MetadataStore(
            engine=DuckDBEngine(tmp_path / "test_ducklake.duckdb"),
            storage=DuckLakeStorageConfig(
                ducklake=DuckLakeConfig.model_validate(
                    {
                        "alias": "integration_lake",
                        "catalog": {"type": "duckdb", "uri": str(tmp_path / "ducklake_catalog.duckdb")},
                        "storage": {"type": "local", "path": str(tmp_path / "ducklake_storage")},
                    }
                )
            ),
            hash_algorithm=HashAlgorithm.XXHASH64,
            name="ducklake-staging",
        )


@pytest.fixture
def ducklake_store(tmp_path: Path) -> MetadataStore:
    from metaxy.ext.ducklake import DuckLakeConfig

    return MetadataStore(
        engine=DuckDBEngine(tmp_path / "test_ducklake.duckdb"),
        storage=DuckLakeStorageConfig(
            ducklake=DuckLakeConfig.model_validate(
                {
                    "alias": "partitioned_lake",
                    "catalog": {"type": "duckdb", "uri": str(tmp_path / "ducklake_catalog.duckdb")},
                    "storage": {"type": "local", "path": str(tmp_path / "ducklake_storage")},
                }
            )
        ),
    )


def ducklake_partition_columns(store: MetadataStore) -> list[tuple[str, str]]:
    """Column and transform of each partition field in the `partitioned_lake` catalog."""
    return store._engine.connection.con.execute(
        """
        SELECT c.column_name, p.transform
        FROM __ducklake_metadata_partitioned_lake.ducklake_partition_column p
        JOIN __ducklake_metadata_partitioned_lake.ducklake_column c USING (table_id, column_id)
        ORDER BY p.partition_key_index
        """
    ).fetchall()


@pytest.mark.ducklake
def test_ducklake_partitions_tables(
    ducklake_store: MetadataStore, partitioned_feature: type[BaseFeature], partitioned_rows: pl.DataFrame
) -> None:
    """A partitioned feature's DuckLake table is partitioned by the identity of the partition columns."""
    with ducklake_store.open("w"):
        ducklake_store.write(partitioned_feature, partitioned_rows)
        partition_columns = ducklake_partition_columns(ducklake_store)
        assert ducklake_store.read(partitioned_feature).collect().to_polars().height == 2

    assert partition_columns == [("dataset", "identity")]


@pytest.mark.ducklake
def test_ducklake_partitions_tables_with_transforms(
    ducklake_store: MetadataStore,
    transform_partitioned_feature: type[BaseFeature],
    transform_partitioned_rows: pl.DataFrame,
) -> None:
    """Partition transforms become DuckLake partition transforms."""
    with ducklake_store.open("w"):
        ducklake_store.write(transform_partitioned_feature, transform_partitioned_rows)
        partition_columns = ducklake_partition_columns(ducklake_store)
        assert ducklake_store.read(transform_partitioned_feature).collect().to_polars().height == 2

    assert partition_columns == [("dataset", "identity"), ("recorded_at", "day")]
