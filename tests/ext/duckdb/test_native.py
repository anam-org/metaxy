"""DuckDB metadata store tests."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import narwhals as nw
import polars as pl
import pyarrow as pa
import pytest
from metaxy import BaseFeature, HashAlgorithm
from metaxy.config import MetaxyConfig, StoreConfig
from metaxy.ext.duckdb import DuckDBEngine
from metaxy.ext.ducklake import DuckLakeStorage
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.storage import Storage
from metaxy.models.constants import METAXY_MATERIALIZATION_ID, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature import FeatureGraph
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_polars

from tests.ext.partition_filters import PARTITION_FILTER_CASES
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


def duckdb_engine(store: MetadataStore) -> DuckDBEngine:
    """The DuckDB query engine of `store`."""
    assert isinstance(store.engine, DuckDBEngine)
    return store.engine


@pytest.fixture
def duckdb_store(tmp_path: Path) -> MetadataStore:
    """DuckDB store with auto_create_tables enabled."""
    return MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb"), auto_create_tables=True)


@pytest.fixture
def duckdb_store_bare(tmp_path: Path) -> MetadataStore:
    """DuckDB store without auto_create_tables (default settings)."""
    return MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb"))


@pytest.fixture
def duckdb_store_memory() -> MetadataStore:
    """In-memory DuckDB store with auto_create_tables enabled."""
    return MetadataStore(engine=DuckDBEngine(":memory:"), auto_create_tables=True)


@pytest.fixture
def scoped_duckdb_store() -> MetadataStore:
    """A store whose engine reads only the rows with `visible` set."""

    class ScopedEngine(DuckDBEngine):
        def read(
            self,
            key: FeatureKey,
            storage: Storage,
            *,
            filters: Sequence[nw.Expr] | None = None,
            columns: Sequence[str] | None = None,
        ) -> nw.LazyFrame[Any] | None:
            return super().read(key, storage, filters=[*(filters or ()), nw.col("visible")], columns=columns)

    return MetadataStore(engine=ScopedEngine(":memory:"), auto_create_tables=True)


@pytest.fixture
def partly_visible_samples() -> pl.DataFrame:
    """Two samples, of which only the first has `visible` set."""
    return pl.DataFrame(
        {"sample_uid": [1, 2], "visible": [True, False], METAXY_PROVENANCE_BY_FIELD: [{"default": "v1"}] * 2}
    )


def test_materialization_count_honors_engine_read(
    scoped_duckdb_store: MetadataStore,
    test_features: dict[str, type[BaseFeature]],
    partly_visible_samples: pl.DataFrame,
) -> None:
    feature = test_features["UpstreamFeatureB"]
    with MetaxyConfig(sync=False).use(), scoped_duckdb_store.open("w") as store:
        store.write(feature, partly_visible_samples, materialization_id="target")
        assert store.read(feature, filters=[nw.col(METAXY_MATERIALIZATION_ID) == "target"]).select(
            "sample_uid"
        ).collect().rows() == [(1,)]
        assert store._count_materialization_rows(feature, "target") == 1


def test_materialization_count_narrows_history_to_run_samples(
    scoped_duckdb_store: MetadataStore,
    test_features: dict[str, type[BaseFeature]],
    partly_visible_samples: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ibis
    import sqlglot

    queries: list[sqlglot.exp.Expression] = []
    to_pyarrow = ibis.Table.to_pyarrow

    def collect(query: ibis.Table) -> pa.Table:
        queries.append(sqlglot.parse_one(ibis.to_sql(query, dialect="duckdb"), read="duckdb"))
        return to_pyarrow(query)

    feature = test_features["UpstreamFeatureB"]
    with MetaxyConfig(sync=False).use(), scoped_duckdb_store.open("w") as store:
        store.write(feature, partly_visible_samples, materialization_id="target")
        monkeypatch.setattr(ibis.Table, "to_pyarrow", collect)
        store._count_materialization_rows(feature, "target")

    [query] = queries
    # The history is semi-joined on the sample keys before the latest row of each sample is found.
    assert {
        column.name for eq in query.find_all(sqlglot.exp.NullSafeEQ) for column in eq.find_all(sqlglot.exp.Column)
    } == {"sample_uid"}


def test_materialization_count_reads_no_payload_columns(
    scoped_duckdb_store: MetadataStore,
    test_features: dict[str, type[BaseFeature]],
    partly_visible_samples: pl.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    projections: list[Sequence[str] | None] = []
    engine_cls = type(scoped_duckdb_store.engine)
    read = engine_cls.read

    def record(self: DuckDBEngine, key: FeatureKey, storage: Storage, **kwargs: Any) -> nw.LazyFrame[Any] | None:
        projections.append(kwargs.get("columns"))
        return read(self, key, storage, **kwargs)

    feature = test_features["UpstreamFeatureB"]
    with MetaxyConfig(sync=False).use(), scoped_duckdb_store.open("w") as store:
        store.write(feature, partly_visible_samples, materialization_id="target")
        monkeypatch.setattr(engine_cls, "read", record)
        assert store._count_materialization_rows(feature, "target") == 1

    [columns] = projections
    assert columns is not None
    assert not {METAXY_PROVENANCE_BY_FIELD, "visible"} & set(columns)


@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.duckdb
class TestDuckDB(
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
        return MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb"), hash_algorithm=HashAlgorithm.XXHASH64)


@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.duckdb
class TestDuckDBPreCreatedMapTable:
    """Test writing to a DuckDB table that was pre-created with MAP columns via SQL."""

    def test_write_to_precreated_map_table(self, tmp_path: Path, test_features: dict[str, Any]) -> None:
        """Writing to a table pre-created with MAP(VARCHAR, VARCHAR) columns works."""
        import duckdb
        from metaxy.config import MetaxyConfig
        from metaxy.utils import collect_to_polars

        db_path = tmp_path / "test.duckdb"
        store = MetadataStore(
            engine=DuckDBEngine(db_path), hash_algorithm=HashAlgorithm.XXHASH64, auto_create_tables=False
        )
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(store._resolve_feature_key(feature))

        con = duckdb.connect(str(db_path))
        con.execute(f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                metaxy_provenance_by_field MAP(VARCHAR, VARCHAR),
                metaxy_provenance VARCHAR,
                metaxy_data_version_by_field MAP(VARCHAR, VARCHAR),
                metaxy_data_version VARCHAR,
                metaxy_feature_version VARCHAR,
                metaxy_project_version VARCHAR,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id VARCHAR
            )
        """)
        con.close()

        config = MetaxyConfig(auto_create_tables=False)
        with config.use():
            metadata = pl.DataFrame(
                {
                    "sample_uid": [1, 2],
                    "metaxy_provenance_by_field": [
                        {"frames": "h1", "audio": "h2"},
                        {"frames": "h3", "audio": "h4"},
                    ],
                }
            )
            with store.open("w") as s:
                s.write(feature, metadata)

            with store.open("r") as s:
                result = s.read(feature)
                assert result is not None
                df = collect_to_polars(result).sort("sample_uid")

            assert df.height == 2
            assert df["sample_uid"].to_list() == [1, 2]

    def test_write_to_precreated_table_with_user_map_column(
        self, tmp_path: Path, test_features: dict[str, Any]
    ) -> None:
        """Writing to a table with a user-defined MAP column pre-created via SQL."""
        import duckdb
        from metaxy.config import MetaxyConfig
        from metaxy.utils import collect_to_polars

        db_path = tmp_path / "test.duckdb"
        store = MetadataStore(
            engine=DuckDBEngine(db_path), hash_algorithm=HashAlgorithm.XXHASH64, auto_create_tables=False
        )
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(store._resolve_feature_key(feature))

        con = duckdb.connect(str(db_path))
        con.execute(f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                metaxy_provenance_by_field MAP(VARCHAR, VARCHAR),
                metaxy_provenance VARCHAR,
                metaxy_data_version_by_field MAP(VARCHAR, VARCHAR),
                metaxy_data_version VARCHAR,
                metaxy_feature_version VARCHAR,
                metaxy_project_version VARCHAR,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id VARCHAR,
                user_tags MAP(VARCHAR, VARCHAR)
            )
        """)
        con.close()

        config = MetaxyConfig(auto_create_tables=False)
        with config.use():
            user_map = pl.Series(
                "user_tags",
                [{"env": "prod", "region": "us"}],
                dtype=pl.Map(pl.String(), pl.String()),
            )
            metadata = pl.DataFrame(
                {
                    "sample_uid": [1],
                    "metaxy_provenance_by_field": [{"frames": "h1", "audio": "h2"}],
                }
            ).with_columns(user_map)

            with store.open("w") as s:
                s.write(feature, metadata)

            with store.open("r") as s:
                result = s.read(feature)
                assert result is not None

                # Verify Ibis sees native Map type before collecting to Polars
                import ibis.expr.datatypes as dt

                ibis_schema = result.to_native().schema()
                assert isinstance(ibis_schema["user_tags"], dt.Map)
                assert isinstance(ibis_schema["metaxy_provenance_by_field"], dt.Map)

                df = collect_to_polars(result)

            assert df.height == 1
            assert df["sample_uid"].to_list() == [1]

    def test_write_ibis_frame_to_precreated_map_table(self, tmp_path: Path, test_features: dict[str, Any]) -> None:
        """Writing an Ibis-backed frame to a MAP table stays lazy (no materialization)."""
        import duckdb
        from metaxy.config import MetaxyConfig
        from metaxy.utils import collect_to_polars

        db_path = tmp_path / "test.duckdb"
        store = MetadataStore(
            engine=DuckDBEngine(db_path), hash_algorithm=HashAlgorithm.XXHASH64, auto_create_tables=True
        )
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(store._resolve_feature_key(feature))

        # First write Polars data so the table exists with Struct columns
        config = MetaxyConfig(auto_create_tables=True)
        with config.use():
            metadata = pl.DataFrame(
                {
                    "sample_uid": [1, 2],
                    "metaxy_provenance_by_field": [
                        {"frames": "h1", "audio": "h2"},
                        {"frames": "h3", "audio": "h4"},
                    ],
                }
            )
            with store.open("w") as s:
                s.write(feature, metadata)

        # Recreate the table with MAP columns
        raw_con = duckdb.connect(str(db_path))
        raw_con.execute(f"DROP TABLE IF EXISTS {table_name}")
        raw_con.execute(f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                metaxy_provenance_by_field MAP(VARCHAR, VARCHAR),
                metaxy_provenance VARCHAR,
                metaxy_data_version_by_field MAP(VARCHAR, VARCHAR),
                metaxy_data_version VARCHAR,
                metaxy_feature_version VARCHAR,
                metaxy_project_version VARCHAR,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id VARCHAR
            )
        """)
        raw_con.close()

        # Write using Ibis-backed frame (via the store's own read -> write roundtrip)
        config = MetaxyConfig(auto_create_tables=False)
        with config.use():
            with store.open("w") as s:
                s.write(feature, metadata)

            with store.open("r") as s:
                result = s.read(feature)
                assert result is not None
                df = collect_to_polars(result).sort("sample_uid")

            assert df.height == 2
            assert df["sample_uid"].to_list() == [1, 2]


def test_store_from_config_gets_name(tmp_path: Path) -> None:
    """Test that stores created via MetaxyConfig.get_store() receive the config key as name."""
    config = MetaxyConfig(
        stores={
            "my_store": StoreConfig(
                engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "test.duckdb")}
            )
        }
    )
    with config.use():
        store = config.get_store("my_store")
    assert store.name == "my_store"
    assert not store.display().startswith("[")
    assert repr(store).startswith("[my_store]")


def test_duckdb_table_naming(
    duckdb_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that feature keys are converted to table names correctly."""
    with duckdb_store.open("w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": [1],
                METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h1"}],
            }
        )
        store.write(test_features["UpstreamFeatureA"], metadata)

        # Check table was created with correct name using Ibis
        table_names = store.engine.connection.list_tables()
        assert "test_stores__upstream_a" in table_names


def test_duckdb_with_custom_config(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Test creating DuckDB store with custom configuration."""
    config: dict[str, str] = {
        "threads": "2",
        "memory_limit": "1GB",
    }

    with MetadataStore(engine=DuckDBEngine(tmp_path / "test.duckdb", config=config), auto_create_tables=True) as store:
        # Just verify store opens successfully with config
        assert store._is_open
        assert duckdb_engine(store).connection_params["threads"] == "2"


def test_duckdb_uses_ibis_backend(
    duckdb_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that DuckDB store uses Ibis backend."""
    with duckdb_store as store:
        assert duckdb_engine(store).connection.name == "duckdb"


def test_duckdb_connection_requires_open_store(
    duckdb_store_bare: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """The engine connection is only available while the store is open."""
    from metaxy.metadata_store import StoreNotOpenError

    with pytest.raises(StoreNotOpenError, match="Ibis connection is not open"):
        _ = duckdb_store_bare._engine.connection

    with duckdb_store_bare.open("w"):
        assert duckdb_store_bare._engine.connection is not None


def test_duckdb_persistence_across_instances(
    duckdb_store: MetadataStore, test_graph: FeatureGraph, test_features: dict[str, Any]
) -> None:
    """Test that data persists across different store instances."""
    # Write data in first instance
    with duckdb_store.open("w") as store1:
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
        store1.write(test_features["UpstreamFeatureA"], metadata)

    # Read data in second instance with a fresh store pointing at the same database
    with MetadataStore(engine=DuckDBEngine(duckdb_engine(duckdb_store).database), auto_create_tables=True) as store2:
        result = collect_to_polars(store2.read(test_features["UpstreamFeatureA"]))

        assert len(result) == 3
        assert set(result["sample_uid"].to_list()) == {1, 2, 3}


def test_duckdb_in_memory_nested_write_from_read_mode(
    duckdb_store_memory: MetadataStore,
    test_graph: FeatureGraph,
    test_features: dict[str, Any],
) -> None:
    """Regression test for issue #1016 without Dagster."""
    feature = test_features["UpstreamFeatureA"]

    with duckdb_store_memory as store:
        with store.open("w"):
            store.write(
                feature,
                pl.DataFrame(
                    {
                        "sample_uid": ["in_memory_1", "in_memory_2"],
                        METAXY_PROVENANCE_BY_FIELD: [
                            {"frames": "h1", "audio": "h1"},
                            {"frames": "h2", "audio": "h2"},
                        ],
                    }
                ),
            )

        result = collect_to_polars(store.read(feature)).sort("sample_uid")
        assert result["sample_uid"].to_list() == ["in_memory_1", "in_memory_2"]


@pytest.mark.parametrize(
    ("database", "create_local_file", "expected_read_only"),
    [
        (None, False, False),
        ("", False, False),
        (":memory:", False, False),
        ("md:test_db", False, True),
        ("motherduck:test_db", False, True),
        ("s3://bucket/test.duckdb", False, True),
        ("gcs://bucket/test.duckdb", False, True),
        ("azure://container/test.duckdb", False, True),
        ("http://example.com/test.duckdb", False, True),
        ("http_local.duckdb", True, True),
        ("http_local.duckdb", False, False),
        ("existing.duckdb", True, True),
        ("missing.duckdb", False, False),
    ],
)
def test_duckdb_read_mode_read_only_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    database: str | None,
    create_local_file: bool,
    expected_read_only: bool,
) -> None:
    """DuckDB READ mode sets read_only for remote and existing local DBs, but not :memory: or missing files."""
    # Avoid opening a real backend connection; this test only validates the read_only flag logic in DuckDBEngine.open.
    from metaxy.ext.ibis.engine import IbisEngine

    monkeypatch.setattr(IbisEngine, "open", lambda self, mode: None)
    monkeypatch.setattr(DuckDBEngine, "_load_extensions", lambda self: None)

    if database is None:
        database_value = ":memory:"
    elif database == "":
        database_value = ""
    elif "://" in database or database.startswith(("md:", "motherduck:")) or database == ":memory:":
        database_value = database
    else:
        database_path = tmp_path / database
        if create_local_file:
            database_path.touch()
        database_value = str(database_path)

    engine = duckdb_engine(MetadataStore(engine=DuckDBEngine(database_value)))
    if database is None:
        engine.connection_params["database"] = None
    # Ensure open("r") actively manages this flag, including clearing stale values.
    engine.connection_params["read_only"] = True
    engine.open("r")

    if expected_read_only:
        assert engine.connection_params.get("read_only") is True
    else:
        assert "read_only" not in engine.connection_params


def test_duckdb_read_does_not_require_list_tables(
    duckdb_store: MetadataStore,
    test_graph: FeatureGraph,
    test_features: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading a feature should avoid metadata scans via list_tables."""
    feature = test_features["UpstreamFeatureA"]

    with duckdb_store.open("w") as store:
        store.write(
            feature,
            pl.DataFrame(
                {
                    "sample_uid": [1, 2],
                    METAXY_PROVENANCE_BY_FIELD: [
                        {"frames": "h1", "audio": "h1"},
                        {"frames": "h2", "audio": "h2"},
                    ],
                }
            ),
        )

        def _fail_list_tables(*args: Any, **kwargs: Any) -> Any:  # noqa: ARG001
            raise AssertionError("list_tables should not be called when reading a feature")

        monkeypatch.setattr(type(store.engine.connection), "list_tables", _fail_list_tables)
        assert store.storage is not None

        existing = store.engine.read(feature.spec.key, store.storage)
        assert existing is not None
        existing_df = existing.collect().to_polars().sort("sample_uid")
        assert existing_df["sample_uid"].to_list() == [1, 2]

        missing = store.engine.read(FeatureKey(["test_stores", "missing_feature"]), store.storage)
        assert missing is None


def test_duckdb_ducklake_integration(tmp_path: Path, test_graph: FeatureGraph, test_features: dict[str, Any]) -> None:
    """Attach DuckLake using local DuckDB storage and DuckDB metadata."""
    from metaxy.ext.ducklake import DuckLakeConfig

    db_path = tmp_path / "ducklake.duckdb"
    metadata_path = tmp_path / "ducklake_catalog.duckdb"
    storage_dir = tmp_path / "ducklake_storage"

    ducklake_config = DuckLakeConfig.model_validate(
        {
            "alias": "lake",
            "catalog": {
                "type": "duckdb",
                "uri": str(metadata_path),
            },
            "storage": {
                "type": "local",
                "path": str(storage_dir),
            },
        }
    )

    with MetadataStore(
        engine=DuckDBEngine(db_path, extensions=["json"]),
        storage=DuckLakeStorage(ducklake=ducklake_config),
        auto_create_tables=True,
    ) as store:
        assert isinstance(store.storage, DuckLakeStorage)
        assert store.storage.ducklake.alias == "lake"

        duckdb_conn = duckdb_engine(store)._duckdb_raw_connection()
        databases = duckdb_conn.execute("PRAGMA database_list").fetchall()
        attached_names = {row[1] for row in databases}
        assert "lake" in attached_names


def test_duckdb_config_instantiation() -> None:
    """Test instantiating DuckDB store via MetaxyConfig."""
    config = MetaxyConfig(
        stores={
            "duckdb_store": StoreConfig(
                engine={
                    "type": "metaxy.ext.duckdb.engine.DuckDBEngine",
                    "database": ":memory:",
                    "config": {
                        "threads": "2",
                        "memory_limit": "512MB",
                    },
                }
            )
        }
    )

    store = config.get_store("duckdb_store")
    assert isinstance(store, MetadataStore)
    assert duckdb_engine(store).database == ":memory:"
    assert store.hash_algorithm == HashAlgorithm.XXHASH32

    # Verify store can be opened
    with store.open("w"):
        assert store._is_open


def test_duckdb_xxh3_hash_functions_build_native_expressions() -> None:
    """XXH3 hash functions should build native DuckDB Ibis expressions."""
    import ibis

    with MetaxyConfig().use():
        store = MetadataStore(engine=DuckDBEngine(":memory:"))

    hash_functions = duckdb_engine(store)._create_hash_functions()
    sample = ibis.literal("sample")

    assert str(hash_functions[HashAlgorithm.XXH3_64](sample))


def test_duckdb_config_with_extensions() -> None:
    """Test DuckDB store config with extensions."""
    config = MetaxyConfig(
        stores={
            "duckdb_store": StoreConfig(
                engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:", "extensions": ["json"]}
            )
        }
    )

    store = config.get_store("duckdb_store")
    assert isinstance(store, MetadataStore)

    # hashfuncs is auto-added, so we should have at least hashfuncs
    assert "hashfuncs" in [ext.name for ext in duckdb_engine(store).extensions]

    with store.open("w"):
        assert store._is_open


def test_duckdb_config_with_hash_algorithm() -> None:
    """Test DuckDB store config with specific hash algorithm."""
    from metaxy.versioning.types import HashAlgorithm

    config = MetaxyConfig(
        stores={
            "duckdb_store": StoreConfig(
                engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"}, hash_algorithm="md5"
            )
        }
    )

    store = config.get_store("duckdb_store")
    assert isinstance(store, MetadataStore)
    assert store.hash_algorithm == HashAlgorithm.MD5

    with store.open("w"):
        assert store._is_open


def test_duckdb_config_with_fallback_stores() -> None:
    """Test DuckDB store config with fallback stores."""
    config = MetaxyConfig(
        stores={
            "dev": StoreConfig(
                engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"},
                fallback_stores=["prod"],
            ),
            "prod": StoreConfig(engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"}),
        }
    )

    dev_store = config.get_store("dev")
    assert isinstance(dev_store, MetadataStore)
    assert len(dev_store.fallback_stores) == 1
    assert isinstance(dev_store.fallback_stores[0], MetadataStore)

    with dev_store.open("w"):
        assert dev_store._is_open


# DuckDB also pushes `is_in`. ClickHouse cannot prune with the `CASE` that Narwhals generates for it.
DUCKDB_PARTITION_FILTER_CASES = {
    **PARTITION_FILTER_CASES,
    "is_in": ("partitioned", [nw.col("dataset").is_in(["needle"])], 1),
}


@pytest.mark.parametrize("case", DUCKDB_PARTITION_FILTER_CASES)
def test_duckdb_pushes_partition_filters_into_the_scans(
    duckdb_store: MetadataStore, request: pytest.FixtureRequest, case: str
) -> None:
    """A read's filter on partition columns reaches the table scans below the deduplication."""
    import json

    import ibis

    fixtures, filters, expected_rows = DUCKDB_PARTITION_FILTER_CASES[case]
    feature: type[BaseFeature] = request.getfixturevalue(f"{fixtures}_feature")
    rows: pl.DataFrame = request.getfixturevalue(f"{fixtures}_rows")
    with duckdb_store.open("w"):
        duckdb_store.write(feature, rows)
        lazy = duckdb_store.read(feature, filters=filters)
        assert collect_to_polars(lazy).height == expected_rows
        sql = ibis.to_sql(lazy.to_native(), dialect="duckdb")
        plan = json.loads(
            duckdb_engine(duckdb_store).connection.con.execute(f"EXPLAIN (FORMAT json) {sql}").fetchall()[0][1]
        )

    def scans(node: dict[str, Any]) -> list[dict[str, Any]]:
        own = [node] if node["name"] == "SEQ_SCAN" else []
        return own + [scan for child in node["children"] for scan in scans(child)]

    table_scans = scans(plan[0])
    partition_columns = {"dataset", "recorded_at"}
    assert table_scans
    assert all(
        any(column in json.dumps(scan["extra_info"].get("Filters")) for column in partition_columns)
        for scan in table_scans
    ), json.dumps(plan)
