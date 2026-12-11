"""DuckDB + DuckLake metadata store tests."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import polars as pl
import pytest
from metaxy import BaseFeature, HashAlgorithm
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ducklake import DuckLakeConfig, DuckLakeStorage
from metaxy.metadata_store import MetadataStore
from metaxy.models.constants import METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature import FeatureGraph
from metaxy.utils import collect_to_polars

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
            storage=DuckLakeStorage(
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
            storage=DuckLakeStorage(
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
        storage=DuckLakeStorage(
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


@pytest.fixture
def ducklake_catalog_path(tmp_path: Path) -> Path:
    return tmp_path / "kept_catalog.duckdb"


@pytest.fixture
def in_memory_ducklake_store(tmp_path: Path, ducklake_catalog_path: Path) -> MetadataStore:
    """A DuckLake on a DuckDB catalog file, queried through an in-memory engine whose connection is kept open."""
    from metaxy.ext.ducklake import DuckLakeConfig

    return MetadataStore(
        engine=DuckDBEngine(":memory:"),
        storage=DuckLakeStorage(
            ducklake=DuckLakeConfig.model_validate(
                {
                    "alias": "kept_lake",
                    "catalog": {"type": "duckdb", "uri": str(ducklake_catalog_path)},
                    "storage": {"type": "local", "path": str(tmp_path / "kept_storage")},
                }
            )
        ),
    )


@pytest.mark.ducklake
def test_ducklake_releases_a_duckdb_catalog_file_on_close(
    in_memory_ducklake_store: MetadataStore,
    ducklake_catalog_path: Path,
    partitioned_feature: type[BaseFeature],
    partitioned_rows: pl.DataFrame,
) -> None:
    import duckdb

    with in_memory_ducklake_store.open("w") as store:
        store.write(partitioned_feature, partitioned_rows)

    # While the catalog file is attached, another connection in this process fails with a file handle conflict.
    duckdb.connect(str(ducklake_catalog_path)).close()

    with in_memory_ducklake_store as store:
        assert store.read(partitioned_feature).collect().to_polars().height == partitioned_rows.height


@pytest.fixture
def postgres_ducklake(postgresql_db: str, tmp_path: Path) -> DuckLakeConfig:
    """A DuckLake with its catalog in the test database and its data in a local directory."""
    url = urlsplit(postgresql_db)
    return DuckLakeConfig.model_validate(
        {
            "alias": "pg_lake",
            "catalog": {
                "type": "postgres",
                "secret_name": "pg_lake_catalog",
                "host": url.hostname,
                "port": url.port,
                "database": url.path.lstrip("/"),
                "user": url.username,
                # The test server trusts every connection.
                "password": "unused",
            },
            "storage": {"type": "local", "path": str(tmp_path / "ducklake_storage")},
        }
    )


@pytest.fixture
def postgres_ducklake_store(postgres_ducklake: DuckLakeConfig) -> MetadataStore:
    return MetadataStore(
        engine=DuckDBEngine(":memory:"),
        storage=DuckLakeStorage(ducklake=postgres_ducklake),
        hash_algorithm=HashAlgorithm.XXHASH64,
        auto_create_tables=True,
    )


@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.duckdb
@pytest.mark.ducklake
@pytest.mark.postgresql
class TestDuckLakePostgresCatalog(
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
    def store(self, postgres_ducklake_store: MetadataStore) -> MetadataStore:
        return postgres_ducklake_store


@pytest.fixture
def catalog_connections(postgresql_server: str, postgresql_db: str) -> Callable[[], int]:
    """The number of open connections to the catalog database, other than the one that counts them."""
    database = urlsplit(postgresql_db).path.lstrip("/")

    def count() -> int:
        import psycopg

        with psycopg.connect(f"{postgresql_server}/postgres", autocommit=True) as conn:
            row = conn.execute("SELECT count(*) FROM pg_stat_activity WHERE datname = %s", [database]).fetchone()
            assert row is not None
            return row[0]

    return count


@pytest.fixture
def upstream_a_samples() -> pl.DataFrame:
    """Two samples of `UpstreamFeatureA`."""
    return pl.DataFrame(
        {
            "sample_uid": [1, 2],
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h1"}, {"frames": "h2", "audio": "h2"}],
        }
    )


@pytest.mark.ducklake
@pytest.mark.postgresql
def test_frames_collect_after_the_store_closes(
    postgres_ducklake_store: MetadataStore,
    test_graph: FeatureGraph,
    test_features: dict[str, Any],
    upstream_a_samples: pl.DataFrame,
) -> None:
    feature = test_features["UpstreamFeatureA"]
    with postgres_ducklake_store.open("w") as store:
        store.write(feature, upstream_a_samples)

    with postgres_ducklake_store as store:
        lazy = store.read(feature)

    assert collect_to_polars(lazy)["sample_uid"].sort().to_list() == upstream_a_samples["sample_uid"].to_list()


@pytest.mark.ducklake
@pytest.mark.postgresql
def test_idle_catalog_connections_close(
    postgres_ducklake_store: MetadataStore,
    catalog_connections: Callable[[], int],
    test_graph: FeatureGraph,
    test_features: dict[str, Any],
    upstream_a_samples: pl.DataFrame,
) -> None:
    with postgres_ducklake_store.open("w") as store:
        store.write(test_features["UpstreamFeatureA"], upstream_a_samples)
    assert catalog_connections() > 0

    deadline = time.monotonic() + 10
    while catalog_connections() > 0 and time.monotonic() < deadline:
        time.sleep(0.2)

    assert catalog_connections() == 0
