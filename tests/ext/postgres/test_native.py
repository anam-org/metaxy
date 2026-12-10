"""PostgreSQL metadata store tests."""

from collections.abc import Sequence
from typing import Any

import ibis.expr.datatypes as dt
import ibis.expr.schema as sch
import narwhals as nw
import polars as pl
import polars.testing
import pytest
from ibis.backends.sql import SQLBackend
from metaxy import BaseFeature, MetaxyConfig
from metaxy.ext.ibis import IbisStorage
from metaxy.ext.polars.versioning import PolarsVersioningEngine
from metaxy.ext.postgresql import PostgreSQLTableConnector
from metaxy.ext.postgresql.engine import PostgreSQLEngine
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.exceptions import HashAlgorithmNotSupportedError
from metaxy.metadata_store.table_ref import SQLTableRef
from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_MATERIALIZATION_ID, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature import FeatureGraph, current_graph
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_polars
from metaxy.utils._arrow_map import convert_maps_to_structs
from metaxy.versioning.types import HashAlgorithm

from tests.metadata_stores.shared import (
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
)


@pytest.mark.ibis
@pytest.mark.polars
@pytest.mark.postgresql
class TestPostgreSQL(
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
):
    @pytest.fixture
    def store(self, postgresql_db: str) -> MetadataStore:
        return MetadataStore(engine=PostgreSQLEngine(postgresql_db), hash_algorithm=HashAlgorithm.XXHASH64)


@pytest.fixture
def clean_postgres_db(postgresql_db: str, test_graph: FeatureGraph):
    """Provide a clean PostgreSQL database for each test."""
    with MetadataStore(engine=PostgreSQLEngine(postgresql_db)) as store:
        for table_name in store.engine.connection.list_tables():
            if table_name.startswith("test_stores__"):
                store.engine.connection.drop_table(table_name, force=True)
    yield postgresql_db


@pytest.fixture
def pg_store(postgresql_db: str) -> MetadataStore:
    """Unopened PostgreSQL store backed by the shared test database."""
    return MetadataStore(engine=PostgreSQLEngine(postgresql_db))


@pytest.fixture
def clean_pg_store(clean_postgres_db: str) -> MetadataStore:
    """Unopened PostgreSQL store backed by a clean (table-purged) test database."""
    return MetadataStore(engine=PostgreSQLEngine(clean_postgres_db))


@pytest.fixture
def clean_pg_store_auto_cast_on(clean_postgres_db: str) -> MetadataStore:
    """Unopened PostgreSQL store with auto_cast_struct_for_jsonb=True."""
    return MetadataStore(
        engine=PostgreSQLEngine(
            clean_postgres_db, connectors=[PostgreSQLTableConnector(auto_cast_struct_for_jsonb=True)]
        )
    )


@pytest.fixture
def clean_pg_store_auto_cast_off(clean_postgres_db: str) -> MetadataStore:
    """Unopened PostgreSQL store with auto_cast_struct_for_jsonb=False."""
    return MetadataStore(
        engine=PostgreSQLEngine(
            clean_postgres_db, connectors=[PostgreSQLTableConnector(auto_cast_struct_for_jsonb=False)]
        )
    )


@pytest.fixture
def pg_connector() -> PostgreSQLTableConnector:
    """PostgreSQL table connector for testing its pure JSON/Struct helpers (no connection needed)."""
    return PostgreSQLTableConnector()


def test_postgresql_native_implementation(pg_store: MetadataStore, test_graph: FeatureGraph) -> None:
    """Test that PostgreSQL store always uses Polars engine for versioning."""
    import narwhals as nw

    with pg_store as store:
        assert store.native_implementation() == nw.Implementation.POLARS


@pytest.fixture
def scoped_pg_store(postgresql_db: str) -> MetadataStore:
    class ScopedConnector(PostgreSQLTableConnector):
        def read(
            self,
            conn: SQLBackend,
            table_ref: SQLTableRef,
            *,
            filters: Sequence[nw.Expr] | None = None,
            columns: Sequence[str] | None = None,
        ) -> nw.LazyFrame[Any] | None:
            rows = super().read(conn, table_ref, filters=filters)
            if rows is None:
                return None
            if table_ref.table_name == "test_stores__upstream_b":
                rows = rows.filter(nw.col("visible"))
            return rows.select(columns) if columns is not None else rows

    return MetadataStore(
        engine=PostgreSQLEngine(postgresql_db, connectors=[ScopedConnector()]), auto_create_tables=True
    )


def test_materialization_count_honors_postgresql_connector_read(
    scoped_pg_store: MetadataStore, test_features: dict[str, type[BaseFeature]]
) -> None:
    feature = test_features["UpstreamFeatureB"]
    samples = pl.DataFrame(
        {"sample_uid": [1, 2], "visible": [True, False], METAXY_PROVENANCE_BY_FIELD: [{"default": "v1"}] * 2}
    )
    with MetaxyConfig(sync=False).use(), scoped_pg_store.open("w") as store:
        store.write(feature, samples, materialization_id="target")
        visible = store.read(feature, filters=[nw.col(METAXY_MATERIALIZATION_ID) == "target"])
        assert visible.select("sample_uid").collect().rows() == [(1,)]
        assert store._count_materialization_rows(feature, "target") == 1


def test_postgresql_matching_groups_can_hash_nullable_keys(
    pg_store: MetadataStore, pg_connector: PostgreSQLTableConnector, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ibis

    queries: list[str] = []
    with pg_store.open("w"):
        conn = pg_store.engine.connection
        conn.raw_sql("CREATE TABLE sample_keys (id int, kind text, tags int[], touched boolean)")
        conn.raw_sql("""
            INSERT INTO sample_keys VALUES
                (1, NULL, NULL, true), (2, NULL, NULL, false), (3, NULL, '{}', false),
                (4, NULL, '{1,NULL}', true), (5, NULL, '{1,NULL}', false), (6, '', NULL, false),
                (7, NULL, '[0:1]={1,NULL}', false)
        """)
        # Check hash-join eligibility independently of the size of this fixture.
        conn.raw_sql("SET enable_nestloop = off")
        conn.raw_sql("SET enable_mergejoin = off")
        monkeypatch.setattr(ibis.options, "verbose", True)
        monkeypatch.setattr(ibis.options, "verbose_log", queries.append)
        rows = pg_connector._read_materialization_candidates(
            conn,
            SQLTableRef("sample_keys"),
            filters=[],
            columns=["id", "kind", "tags", "touched"],
            predicate=nw.col("touched"),
            group_columns=["kind", "tags"],
        )
        assert rows is not None
        assert sorted(rows.collect().to_polars()["id"].to_list()) == [1, 2, 4, 5, 7]
        plan = conn.raw_sql(f"EXPLAIN {queries[-1]}").fetchall()
        assert any("Hash Cond:" in line and "kind" in line and "tags" in line for (line,) in plan), plan


@pytest.mark.parametrize(
    ("key", "decode_structs", "expected"),
    [("j", True, [1, 2]), ("jb", True, [1, 2]), ("j", False, [1]), ("local_time", True, [1, 2])],
)
def test_postgresql_matching_groups_after_decoding(
    pg_store: MetadataStore, key: str, decode_structs: bool, expected: list[int]
) -> None:
    connector = PostgreSQLTableConnector(auto_cast_struct_for_jsonb=decode_structs)
    with pg_store.open("w"):
        conn = pg_store.engine.connection
        conn.raw_sql("""
            CREATE TABLE sample_keys AS
            SELECT id, obj::json AS j, obj::jsonb AS jb, t::timetz AS local_time, touched FROM (VALUES
                (1, '{"a": 1}', '13:00+00', true),
                (2, '{"a": 1.0, "b": null}', '13:00+01', false),
                (3, '{"a": 2}', '14:00+01', false)
            ) AS samples(id, obj, t, touched)
        """)
        rows = connector._read_materialization_candidates(
            conn,
            SQLTableRef("sample_keys"),
            filters=[],
            columns=["id", key, "touched"],
            predicate=nw.col("touched"),
            group_columns=[key],
        )
        assert rows is not None
        assert rows.select("id").sort("id").collect().rows() == [(i,) for i in expected]


def test_postgresql_connection_string_init(pg_store: MetadataStore, test_graph: FeatureGraph) -> None:
    """Test initialization with connection string."""
    assert not pg_store._is_open

    with pg_store.open():
        assert pg_store._is_open
        assert pg_store.engine.connection is not None


def test_postgresql_connection_params_init() -> None:
    """Test initialization with connection params dict."""
    params = {
        "host": "localhost",
        "port": 5432,
        "database": "test_db",
        "user": "test_user",
        "password": "test_pass",
    }

    store = MetadataStore(engine=PostgreSQLEngine(connection_params=params))
    assert not store._is_open


def test_postgresql_requires_connection_info() -> None:
    """Test that store requires either connection_string or connection_params."""
    with pytest.raises(ValueError, match="Must provide either connection_string or connection_params"):
        MetadataStore(engine=PostgreSQLEngine())


def test_postgresql_struct_to_jsonb_roundtrip(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Test that struct columns serialize to JSONB and parse back correctly.

    This is critical for PostgreSQL - verifies the struct ↔ JSONB conversion layer works.
    """
    with clean_pg_store.open(mode="w") as store:
        # Write data with struct columns
        original_metadata = pl.DataFrame(
            {
                "sample_uid": [1, 2, 3],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "hash1", "audio": "hash2"},
                    {"frames": "hash3", "audio": "hash4"},
                    {"frames": "hash5", "audio": "hash6"},
                ],
            }
        )
        store.write(test_features["UpstreamFeatureA"], original_metadata)

        # Read data back and verify full roundtrip of user-provided columns.
        # The Metaxy system column comes back as pl.Map, so normalize it
        # back to Struct before comparing. JSONB does not preserve struct field
        # order, so compare with check_dtypes=False.
        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"]))
        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        result = convert_maps_to_structs(result, [METAXY_PROVENANCE_BY_FIELD])
        result_sorted = result.sort("sample_uid").select(original_metadata.columns)
        pl.testing.assert_frame_equal(result_sorted, original_metadata.sort("sample_uid"), check_dtypes=False)


def test_postgresql_uses_ibis_backend(pg_store: MetadataStore, test_graph: FeatureGraph) -> None:
    """Test that PostgreSQL store uses Ibis backend."""
    with pg_store as store:
        assert store.engine.connection.name == "postgres"


def test_postgresql_create_versioning_engine_uses_polars_without_hash_functions(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """PostgreSQL should construct PolarsVersioningEngine without hash_functions kwarg."""
    with clean_pg_store.open(mode="w") as store:
        plan = store._resolve_feature_plan(test_features["UpstreamFeatureA"].key)
        with store._create_native_versioning_engine(plan) as engine:
            assert isinstance(engine, PolarsVersioningEngine)


def test_postgresql_auto_cast_false_only_converts_system_columns(
    clean_pg_store_auto_cast_off: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """With auto_cast=False, transform_before_write leaves user Struct columns unchanged."""
    feature = test_features["UpstreamFeatureA"]
    with clean_pg_store_auto_cast_off.open(mode="w") as store:
        metadata = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                "user_struct": [
                    {"model": "resnet", "version": "1"},
                    {"model": "vgg", "version": "2"},
                ],
            }
        )
        connector = store.engine.find_connector(PostgreSQLTableConnector)
        assert connector is not None
        transformed = collect_to_polars(
            connector.transform_before_write(
                store.engine.connection, nw.from_native(metadata), store.get_table_ref(feature.key)
            )
        )

        assert transformed.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Utf8
        assert isinstance(transformed.schema["user_struct"], pl.Struct)
        assert transformed["user_struct"].to_list() == [
            {"model": "resnet", "version": "1"},
            {"model": "vgg", "version": "2"},
        ]


def test_postgresql_auto_cast_false_only_decodes_system_columns_on_read(
    clean_pg_store_auto_cast_off: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """With auto_cast=False, user TEXT JSON stays as text while system columns still decode."""
    feature = test_features["UpstreamFeatureA"]

    with clean_pg_store_auto_cast_off.open(mode="r") as store:
        table_name = store.get_table_name(feature.key)
        feature_version = current_graph().get_feature_version(feature.key)
        project_version = current_graph().project_version

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                user_struct TEXT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                metaxy_provenance TEXT,
                metaxy_feature_version TEXT,
                metaxy_project_version TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT,
                metaxy_data_version TEXT,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (
                sample_uid,
                user_struct,
                {METAXY_PROVENANCE_BY_FIELD},
                metaxy_provenance,
                metaxy_feature_version,
                metaxy_project_version,
                {METAXY_DATA_VERSION_BY_FIELD},
                metaxy_data_version,
                metaxy_created_at,
                metaxy_updated_at,
                metaxy_deleted_at,
                metaxy_materialization_id
            ) VALUES
            (
                1,
                '{{"model":"resnet","version":"1"}}',
                '{{"frames":"h1","audio":"h2"}}',
                'prov1',
                '{feature_version}',
                '{project_version}',
                '{{"frames":"v1","audio":"v1"}}',
                'dv1',
                now(),
                now(),
                NULL,
                'm1'
            ),
            (
                2,
                '{{"model":"vgg","version":"2"}}',
                '{{"frames":"h3","audio":"h4"}}',
                'prov2',
                '{feature_version}',
                '{project_version}',
                '{{"frames":"v2","audio":"v2"}}',
                'dv2',
                now(),
                now(),
                NULL,
                'm1'
            )
            """
        )

        result = collect_to_polars(store.read(feature)).sort("sample_uid")

        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert result.schema["user_struct"] == pl.Utf8
        assert result.sort("sample_uid")["user_struct"].to_list() == [
            '{"model":"resnet","version":"1"}',
            '{"model":"vgg","version":"2"}',
        ]


def test_postgresql_user_defined_jsonb_column(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """User-defined JSONB columns should decode back to Polars Struct on read."""
    feature = test_features["UpstreamFeatureA"]

    with clean_pg_store_auto_cast_on.open(mode="r") as store:
        table_name = store.get_table_name(feature.key)
        feature_version = current_graph().get_feature_version(feature.key)
        project_version = current_graph().project_version

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                user_metadata JSONB,
                {METAXY_PROVENANCE_BY_FIELD} JSONB,
                metaxy_provenance TEXT,
                metaxy_feature_version TEXT,
                metaxy_project_version TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} JSONB,
                metaxy_data_version TEXT,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (
                sample_uid,
                user_metadata,
                {METAXY_PROVENANCE_BY_FIELD},
                metaxy_provenance,
                metaxy_feature_version,
                metaxy_project_version,
                {METAXY_DATA_VERSION_BY_FIELD},
                metaxy_data_version,
                metaxy_created_at,
                metaxy_updated_at,
                metaxy_deleted_at,
                metaxy_materialization_id
            ) VALUES
            (
                1,
                '{{"source": "camera1", "quality": "high"}}'::jsonb,
                '{{"frames": "hash1", "audio": "hash2"}}'::jsonb,
                'prov1',
                '{feature_version}',
                '{project_version}',
                '{{"frames": "v1", "audio": "v1"}}'::jsonb,
                'dv1',
                now(),
                now(),
                NULL,
                'm1'
            ),
            (
                2,
                '{{"source": "camera2", "resolution": "4k"}}'::jsonb,
                '{{"frames": "hash3", "audio": "hash4"}}'::jsonb,
                'prov2',
                '{feature_version}',
                '{project_version}',
                '{{"frames": "v2", "audio": "v2"}}'::jsonb,
                'dv2',
                now(),
                now(),
                NULL,
                'm1'
            )
            """
        )

        result = collect_to_polars(store.read(feature)).sort("sample_uid")

        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert isinstance(result.schema["user_metadata"], pl.Struct)
        assert result["user_metadata"].to_list() == [
            {"source": "camera1", "quality": "high", "resolution": None},
            {"source": "camera2", "quality": None, "resolution": "4k"},
        ]


@pytest.mark.parametrize(
    ("user_column_type", "expected_pg_type"),
    [("JSONB", "jsonb"), ("JSON", "json")],
    ids=["jsonb", "json"],
)
def test_postgresql_auto_cast_struct_for_json_columns(
    clean_pg_store_auto_cast_on: MetadataStore,
    test_graph: FeatureGraph,
    test_features: dict,
    user_column_type: str,
    expected_pg_type: str,
) -> None:
    """auto_cast_struct_for_jsonb=True should adapt Structs to the target PostgreSQL JSON type."""
    feature = test_features["UpstreamFeatureA"]

    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        table_name = store.get_table_name(feature.key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                user_tags {user_column_type},
                {METAXY_PROVENANCE_BY_FIELD} JSONB,
                metaxy_provenance TEXT,
                metaxy_feature_version TEXT,
                metaxy_project_version TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} JSONB,
                metaxy_data_version TEXT,
                metaxy_created_at TIMESTAMPTZ,
                metaxy_updated_at TIMESTAMPTZ,
                metaxy_deleted_at TIMESTAMPTZ,
                metaxy_materialization_id TEXT
            )
            """
        )

        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                "user_tags": [
                    {"source": "camera1", "quality": "high"},
                    {"source": "camera2", "quality": "medium"},
                ],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
            }
        )
        store.write(feature, df)

        result = collect_to_polars(store.read(feature)).sort("sample_uid")
        raw_types = store.engine.connection.raw_sql(
            f"SELECT pg_typeof(user_tags)::text FROM {table_name} ORDER BY sample_uid"
        ).fetchall()

        assert isinstance(result.schema["user_tags"], pl.Struct)
        assert result["user_tags"].to_list() == [
            {"source": "camera1", "quality": "high"},
            {"source": "camera2", "quality": "medium"},
        ]
        assert raw_types == [(expected_pg_type,), (expected_pg_type,)]


def test_postgresql_default_hash_algorithm(pg_store: MetadataStore) -> None:
    """Test that PostgreSQL defaults to XXHASH32 (computed in Polars)."""
    with pg_store as store:
        assert store._get_default_hash_algorithm() == HashAlgorithm.XXHASH32


def test_postgresql_validate_hash_algorithm_uses_polars_public_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation should use PolarsVersioningEngine.supported_hash_algorithms()."""
    store = MetadataStore(
        engine=PostgreSQLEngine(connection_params={"host": "localhost", "database": "dummy"}),
        hash_algorithm=HashAlgorithm.SHA256,
    )

    monkeypatch.setattr(
        PolarsVersioningEngine,
        "supported_hash_algorithms",
        classmethod(lambda cls: frozenset({HashAlgorithm.MD5})),
    )

    with pytest.raises(HashAlgorithmNotSupportedError, match="Supported algorithms: md5"):
        store._validate_hash_algorithm_support()


def test_postgresql_hard_delete_with_single_filter(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Hard delete should remove rows matching a single Narwhals predicate."""
    feature = test_features["UpstreamFeatureA"]
    with clean_pg_store.open(mode="w") as store:
        store.write(
            feature,
            pl.DataFrame(
                {
                    "sample_uid": [1, 2, 3],
                    METAXY_PROVENANCE_BY_FIELD: [
                        {"frames": "h1", "audio": "h1"},
                        {"frames": "h2", "audio": "h2"},
                        {"frames": "h3", "audio": "h3"},
                    ],
                }
            ),
        )

        store.delete(
            feature,
            filters=[nw.col("sample_uid") == 2],
            soft=False,
            with_feature_history=True,
        )

        result = collect_to_polars(
            store.read(
                feature,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")
        assert result["sample_uid"].to_list() == [1, 3]


def test_postgresql_hard_delete_with_multiple_filters(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Hard delete should combine multiple Narwhals predicates with AND semantics."""
    feature = test_features["UpstreamFeatureA"]
    with clean_pg_store.open(mode="w") as store:
        store.write(
            feature,
            pl.DataFrame(
                {
                    "sample_uid": [1, 2, 3, 4],
                    METAXY_PROVENANCE_BY_FIELD: [
                        {"frames": "h1", "audio": "h1"},
                        {"frames": "h2", "audio": "h2"},
                        {"frames": "h3", "audio": "h3"},
                        {"frames": "h4", "audio": "h4"},
                    ],
                }
            ),
        )

        store.delete(
            feature,
            filters=[nw.col("sample_uid") >= 2, nw.col("sample_uid") < 4],
            soft=False,
            with_feature_history=True,
        )

        result = collect_to_polars(
            store.read(
                feature,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")
        assert result["sample_uid"].to_list() == [1, 4]


def test_postgresql_hard_delete_with_empty_filter_list_deletes_all(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Hard delete with an empty filter list should delete all rows without errors."""
    feature = test_features["UpstreamFeatureA"]
    with clean_pg_store.open(mode="w") as store:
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

        store.delete(
            feature,
            filters=[],
            soft=False,
            with_feature_history=True,
        )

        result = collect_to_polars(
            store.read(
                feature,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        )
        assert result.is_empty()


@pytest.mark.parametrize(
    ("filters", "expected_remaining"),
    [
        ([(nw.col("sample_uid") == 1) | (nw.col("sample_uid") == 4)], [2, 3, 5]),
        ([nw.col("sample_uid").is_in([1, 3])], [2, 4, 5]),
        (
            [((nw.col("sample_uid") >= 2) & (nw.col("sample_uid") <= 4)) | (nw.col("sample_uid") == 1)],
            [5],
        ),
    ],
    ids=["or_predicate", "in_predicate", "nested_boolean_predicate"],
)
def test_postgresql_hard_delete_with_complex_predicates(
    clean_pg_store: MetadataStore,
    test_graph: FeatureGraph,
    test_features: dict,
    filters: list[nw.Expr],
    expected_remaining: list[int],
) -> None:
    """Hard delete should support complex predicate shapes compiled through SQL WHERE extraction."""
    feature = test_features["UpstreamFeatureA"]
    with clean_pg_store.open(mode="w") as store:
        store.write(
            feature,
            pl.DataFrame(
                {
                    "sample_uid": [1, 2, 3, 4, 5],
                    METAXY_PROVENANCE_BY_FIELD: [
                        {"frames": "h1", "audio": "h1"},
                        {"frames": "h2", "audio": "h2"},
                        {"frames": "h3", "audio": "h3"},
                        {"frames": "h4", "audio": "h4"},
                        {"frames": "h5", "audio": "h5"},
                    ],
                }
            ),
        )

        store.delete(
            feature,
            filters=filters,
            soft=False,
            with_feature_history=True,
        )

        result = collect_to_polars(
            store.read(
                feature,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")
        assert result["sample_uid"].to_list() == expected_remaining


@pytest.mark.parametrize(
    ("col_name", "col_dtype", "auto_cast", "expected"),
    [
        # Metaxy system columns: always converted when JSON or String
        (METAXY_PROVENANCE_BY_FIELD, dt.JSON(), True, True),
        (METAXY_PROVENANCE_BY_FIELD, dt.JSON(), False, True),
        (METAXY_PROVENANCE_BY_FIELD, dt.String(), True, True),
        (METAXY_PROVENANCE_BY_FIELD, dt.String(), False, True),
        (METAXY_PROVENANCE_BY_FIELD, dt.Int64(), True, False),
        (METAXY_DATA_VERSION_BY_FIELD, dt.JSON(), True, True),
        (METAXY_DATA_VERSION_BY_FIELD, dt.JSON(), False, True),
        (METAXY_DATA_VERSION_BY_FIELD, dt.String(), True, True),
        (METAXY_DATA_VERSION_BY_FIELD, dt.String(), False, True),
        (METAXY_DATA_VERSION_BY_FIELD, dt.Int64(), True, False),
        # User columns: only dt.JSON is considered when auto_cast=True
        ("user_col", dt.JSON(), True, True),
        ("user_col", dt.JSON(), False, False),
        ("user_col", dt.String(), True, False),
        ("user_col", dt.String(), False, False),
        ("user_col", dt.Int64(), True, False),
        ("user_col", dt.Float64(), False, False),
    ],
    ids=[
        "metaxy-provenance-json-auto_on",
        "metaxy-provenance-json-auto_off",
        "metaxy-provenance-string-auto_on",
        "metaxy-provenance-string-auto_off",
        "metaxy-provenance-int64-auto_on",
        "metaxy-data-version-json-auto_on",
        "metaxy-data-version-json-auto_off",
        "metaxy-data-version-string-auto_on",
        "metaxy-data-version-string-auto_off",
        "metaxy-data-version-int64-auto_on",
        "user-json-auto_on",
        "user-json-auto_off",
        "user-string-auto_on",
        "user-string-auto_off",
        "user-int64-auto_on",
        "user-float64-auto_off",
    ],
)
def test_get_json_columns_for_struct(col_name: str, col_dtype: dt.DataType, auto_cast: bool, expected: bool) -> None:
    """Verify _get_json_columns_for_struct correctly identifies columns by type and auto_cast setting."""
    schema = sch.Schema.from_tuples([(col_name, col_dtype)])
    result = PostgreSQLTableConnector(auto_cast_struct_for_jsonb=auto_cast)._get_json_columns_for_struct(schema)
    assert (col_name in result) == expected


def test_postgresql_auto_create_struct_columns_use_jsonb(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Auto-created Struct columns should use JSONB instead of TEXT."""
    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(feature.key)
        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                "user_struct": pl.Series(
                    name="user_struct",
                    values=[
                        {"model": "resnet"},
                        {"model": "vgg"},
                    ],
                    dtype=pl.Struct(
                        [
                            pl.Field("model", pl.Utf8),
                        ]
                    ),
                ),
            }
        )
        store.write(feature, df)
        result = collect_to_polars(store.read(feature))
        result_sorted = result.sort("sample_uid")
        raw_types = store.engine.connection.raw_sql(
            f"SELECT pg_typeof(user_struct)::text FROM {table_name} ORDER BY sample_uid"
        ).fetchall()

        assert result_sorted.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert convert_maps_to_structs(result_sorted, [METAXY_PROVENANCE_BY_FIELD])[
            METAXY_PROVENANCE_BY_FIELD
        ].to_list() == [
            {"frames": "h1", "audio": "h2"},
            {"frames": "h3", "audio": "h4"},
        ]
        assert isinstance(result_sorted.schema["user_struct"], pl.Struct)
        assert result_sorted["user_struct"].to_list() == [{"model": "resnet"}, {"model": "vgg"}]
        assert raw_types == [("jsonb",), ("jsonb",)]


def test_postgresql_auto_cast_struct_for_jsonb_all_null_values(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """All-NULL user Struct values stored as JSONB remain nullable strings on read."""
    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(feature.key)
        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                METAXY_DATA_VERSION_BY_FIELD: [
                    {"frames": "v1", "audio": "v2"},
                    {"frames": "v3", "audio": "v4"},
                ],
                "user_struct": pl.Series(
                    name="user_struct",
                    values=[None, None],
                    dtype=pl.Struct(
                        [
                            pl.Field("model", pl.Utf8),
                            pl.Field("version", pl.Utf8),
                        ]
                    ),
                ),
            }
        )
        store.write(feature, df)
        result = collect_to_polars(store.read(feature)).sort("sample_uid")
        raw_types = store.engine.connection.raw_sql(
            f"SELECT pg_typeof(user_struct)::text FROM {table_name} ORDER BY sample_uid"
        ).fetchall()

        # Metaxy system columns should decode back to Map, with field names still
        # recoverable as Struct keys.
        for system_column in (METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD):
            assert result.schema[system_column] == pl.Map(pl.String(), pl.String())
        system_structs = convert_maps_to_structs(result, [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD])
        for system_column in (METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD):
            system_dtype = system_structs.schema[system_column]
            assert isinstance(system_dtype, pl.Struct)
            assert {field.name for field in system_dtype.fields} == {"frames", "audio"}

        assert result.schema["user_struct"] == pl.Utf8
        assert result["user_struct"].to_list() == ["null", "null"]
        assert raw_types == [("jsonb",), ("jsonb",)]


@pytest.mark.parametrize("auto_cast", [True, False], ids=["auto_cast_on", "auto_cast_off"])
def test_postgresql_system_struct_columns_all_null_roundtrip(
    clean_postgres_db: str, test_graph: FeatureGraph, test_features: dict, auto_cast: bool
) -> None:
    """All-null system JSON payloads should roundtrip without forcing a Struct schema."""
    with MetadataStore(
        engine=PostgreSQLEngine(
            clean_postgres_db, connectors=[PostgreSQLTableConnector(auto_cast_struct_for_jsonb=auto_cast)]
        )
    ).open(mode="w") as store:
        null_struct = pl.Series(
            name=METAXY_PROVENANCE_BY_FIELD,
            values=[None, None],
            dtype=pl.Struct([pl.Field("frames", pl.Utf8), pl.Field("audio", pl.Utf8)]),
        )
        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: null_struct,
                METAXY_DATA_VERSION_BY_FIELD: null_struct.rename(METAXY_DATA_VERSION_BY_FIELD),
            }
        )

        store.write(test_features["UpstreamFeatureA"], df)
        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"])).sort("sample_uid")

        for system_column in (METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD):
            assert result.schema[system_column] == pl.String
            assert result[system_column].to_list() == ["null", "null"]


def test_postgresql_auto_cast_struct_for_jsonb_user_jsonb_all_null_values(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """User JSONB columns with all SQL NULL values should roundtrip as nullable strings."""
    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        feature = test_features["UpstreamFeatureA"]
        table_name = store.get_table_name(feature.key)

        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                "user_struct": pl.Series(
                    name="user_struct",
                    values=[
                        {"model": "resnet", "version": "1"},
                        {"model": "vgg", "version": "2"},
                    ],
                    dtype=pl.Struct(
                        [
                            pl.Field("model", pl.Utf8),
                            pl.Field("version", pl.Utf8),
                        ]
                    ),
                ),
            }
        )
        store.write(feature, df)
        raw_types = store.engine.connection.raw_sql(
            f"SELECT pg_typeof(user_struct)::text FROM {table_name} ORDER BY sample_uid"
        ).fetchall()
        store.engine.connection.raw_sql(f"UPDATE {table_name} SET user_struct = NULL")

        result = collect_to_polars(store.read(feature)).sort("sample_uid")

        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert result.schema["user_struct"] == pl.Utf8
        assert result["user_struct"].to_list() == [None, None]
        assert raw_types == [("jsonb",), ("jsonb",)]


def test_postgresql_auto_cast_struct_for_jsonb_false_all_null_values(
    clean_pg_store_auto_cast_off: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """With auto_cast=False, all-NULL user JSON strings stay strings."""
    with clean_pg_store_auto_cast_off.open(mode="w") as store:
        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                METAXY_DATA_VERSION_BY_FIELD: [
                    {"frames": "v1", "audio": "v2"},
                    {"frames": "v3", "audio": "v4"},
                ],
                # auto_cast=False requires user data to be pre-encoded (or already string)
                "user_json": pl.Series(name="user_json", values=[None, None], dtype=pl.Utf8),
            }
        )
        store.write(test_features["UpstreamFeatureA"], df)
        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"])).sort("sample_uid")

        for system_column in (METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD):
            assert result.schema[system_column] == pl.Map(pl.String(), pl.String())
        system_structs = convert_maps_to_structs(result, [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD])
        for system_column in (METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD):
            system_dtype = system_structs.schema[system_column]
            assert isinstance(system_dtype, pl.Struct)
            assert {field.name for field in system_dtype.fields} == {"frames", "audio"}

        assert result.schema["user_json"] == pl.Utf8
        assert result["user_json"].to_list() == [None, None]


def test_postgresql_parse_json_user_column_all_null_values(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """All-NULL user JSON columns infer pl.Null when input is created without dtype hints."""
    pl_df = pl.DataFrame({"sample_uid": [1, 2], "user_json": [None, None]})

    result = pg_connector._parse_json_to_struct_columns(pl_df, ["user_json"])

    assert result.schema["user_json"] == pl.Null
    assert result["user_json"].null_count() == len(result)


def test_postgresql_parse_json_user_utf8_column_all_null_values(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """All-NULL nullable UTF8 user columns should remain UTF8 (not Struct) when parsing candidates."""
    pl_df = pl.DataFrame(
        {
            "sample_uid": [1, 2],
            "user_text": pl.Series(name="user_text", values=[None, None], dtype=pl.Utf8),
        }
    )

    result = pg_connector._parse_json_to_struct_columns(pl_df, ["user_text"])

    assert result.schema["user_text"] == pl.Utf8
    assert result["user_text"].to_list() == [None, None]


def test_postgresql_parse_json_user_utf8_literal_null_values(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Literal \"null\" values in UTF8 user columns should remain UTF8 strings."""
    pl_df = pl.DataFrame(
        {
            "sample_uid": [1, 2],
            "user_text": pl.Series(name="user_text", values=["null", None], dtype=pl.Utf8),
        }
    )

    result = pg_connector._parse_json_to_struct_columns(pl_df, ["user_text"])

    assert result.schema["user_text"] == pl.Utf8
    assert result["user_text"].to_list() == ["null", None]


def test_postgresql_plain_nullable_text_columns_remain_utf8_after_read(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Nullable plain TEXT columns should not be auto-converted to Struct on read."""
    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                METAXY_DATA_VERSION_BY_FIELD: [
                    {"frames": "v1", "audio": "v2"},
                    {"frames": "v3", "audio": "v4"},
                ],
                "plain_text_all_null": pl.Series(
                    name="plain_text_all_null",
                    values=[None, None],
                    dtype=pl.Utf8,
                ),
                "plain_text_with_literal_null": pl.Series(
                    name="plain_text_with_literal_null",
                    values=["null", None],
                    dtype=pl.Utf8,
                ),
                "plain_text_with_object_json": pl.Series(
                    name="plain_text_with_object_json",
                    values=['{"looks":"json"}', None],
                    dtype=pl.Utf8,
                ),
            }
        )
        store.write(test_features["UpstreamFeatureA"], df)
        result = collect_to_polars(store.read(test_features["UpstreamFeatureA"])).sort("sample_uid")

        assert result.schema["plain_text_all_null"] == pl.Utf8
        assert result.schema["plain_text_with_literal_null"] == pl.Utf8
        assert result.schema["plain_text_with_object_json"] == pl.Utf8
        assert result["plain_text_all_null"].to_list() == [None, None]
        assert result["plain_text_with_literal_null"].to_list() == ["null", None]
        assert result["plain_text_with_object_json"].to_list() == ['{"looks":"json"}', None]


def test_parse_json_to_struct_columns_missing_feature_in_graph_decodes_system_structs(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Missing feature definitions should still decode Metaxy system columns."""
    original_value = '{"frames":"h1","audio":"h2"}'
    df = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [
                original_value,
            ]
        }
    )

    result = pg_connector._parse_json_to_struct_columns(
        df,
        [METAXY_PROVENANCE_BY_FIELD],
    )
    assert isinstance(result.schema[METAXY_PROVENANCE_BY_FIELD], pl.Struct)
    assert result[METAXY_PROVENANCE_BY_FIELD].to_list() == [{"frames": "h1", "audio": "h2"}]


def test_postgresql_validate_required_system_columns_without_feature_schema(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Required system columns should validate after inference-based decode despite key-order differences."""
    missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
    df = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: ['{"frames":"h1","audio":"h2"}'],
            METAXY_DATA_VERSION_BY_FIELD: ['{"audio":"v2","frames":"v1"}'],
        }
    )
    parsed = pg_connector._parse_json_to_struct_columns(
        df,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )
    pg_connector._validate_required_system_struct_columns(
        parsed,
        missing_feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )
    assert isinstance(parsed.schema[METAXY_PROVENANCE_BY_FIELD], pl.Struct)
    assert isinstance(parsed.schema[METAXY_DATA_VERSION_BY_FIELD], pl.Struct)


def test_postgresql_read_missing_feature_schema_decodes_system_columns(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """Public read() should decode required system columns even when JSON key order differs."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (sample_uid, {METAXY_PROVENANCE_BY_FIELD}, {METAXY_DATA_VERSION_BY_FIELD})
            VALUES
                (1, '{{"frames":"h1","audio":"h2"}}', '{{"audio":"v2","frames":"v1"}}'),
                (2, '{{"audio":"h4","frames":"h3"}}', '{{"frames":"v3","audio":"v4"}}')
            """
        )

        result = collect_to_polars(
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")

        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert result.schema[METAXY_DATA_VERSION_BY_FIELD] == pl.Map(pl.String(), pl.String())
        system_structs = convert_maps_to_structs(result, [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD])
        assert system_structs[METAXY_PROVENANCE_BY_FIELD].to_list() == [
            {"frames": "h1", "audio": "h2"},
            {"frames": "h3", "audio": "h4"},
        ]
        assert system_structs[METAXY_DATA_VERSION_BY_FIELD].to_list() == [
            {"frames": "v1", "audio": "v2"},
            {"frames": "v3", "audio": "v4"},
        ]


def test_postgresql_read_missing_feature_schema_fails_fast_on_invalid_system_json(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """Public read() should fail early when required system columns are not decoded to Struct."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (sample_uid, {METAXY_PROVENANCE_BY_FIELD}, {METAXY_DATA_VERSION_BY_FIELD})
            VALUES
                (1, '[1,2,3]', '{{"frames":"v1","audio":"v2"}}')
            """
        )

        with pytest.raises(ValueError, match="Failed to decode or validate required Metaxy system JSON columns"):
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )


def test_postgresql_read_missing_feature_schema_allows_all_null_system_json(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """All-NULL required system columns should be treated as no payload and not fail."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (sample_uid, {METAXY_PROVENANCE_BY_FIELD}, {METAXY_DATA_VERSION_BY_FIELD})
            VALUES
                (1, NULL, NULL),
                (2, NULL, NULL)
            """
        )

        result = collect_to_polars(
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")

        assert result["sample_uid"].to_list() == [1, 2]
        assert result[METAXY_PROVENANCE_BY_FIELD].to_list() == [None, None]
        assert result[METAXY_DATA_VERSION_BY_FIELD].to_list() == [None, None]


@pytest.mark.parametrize("auto_cast", [True, False], ids=["auto_cast_on", "auto_cast_off"])
def test_postgresql_read_missing_feature_schema_all_null_system_json_auto_cast_modes(
    clean_postgres_db: str, test_graph: FeatureGraph, auto_cast: bool
) -> None:
    """All-NULL required system columns should not fail regardless of auto_cast mode."""
    with MetadataStore(
        engine=PostgreSQLEngine(
            clean_postgres_db, connectors=[PostgreSQLTableConnector(auto_cast_struct_for_jsonb=auto_cast)]
        )
    ).open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (sample_uid, {METAXY_PROVENANCE_BY_FIELD}, {METAXY_DATA_VERSION_BY_FIELD})
            VALUES
                (1, NULL, NULL),
                (2, NULL, NULL)
            """
        )

        result = collect_to_polars(
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        ).sort("sample_uid")
        assert result["sample_uid"].to_list() == [1, 2]
        assert result[METAXY_PROVENANCE_BY_FIELD].to_list() == [None, None]
        assert result[METAXY_DATA_VERSION_BY_FIELD].to_list() == [None, None]


def test_postgresql_validate_required_system_columns_allows_all_null_without_feature_schema(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Validation should allow all-NULL required system columns without feature schema context."""
    missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: pl.Series(
                name=METAXY_PROVENANCE_BY_FIELD,
                values=[None, None],
                dtype=pl.Utf8,
            ),
            METAXY_DATA_VERSION_BY_FIELD: pl.Series(
                name=METAXY_DATA_VERSION_BY_FIELD,
                values=[None, None],
                dtype=pl.Utf8,
            ),
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        missing_feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_postgresql_known_feature_empty_result_preserves_system_struct_schema(
    clean_pg_store: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Empty reads for known features should preserve Metaxy struct schemas."""
    feature = test_features["UpstreamFeatureA"]

    with clean_pg_store.open(mode="w") as store:
        store.write(
            feature,
            pl.DataFrame(
                {
                    "sample_uid": [1],
                    METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h2"}],
                }
            ),
        )

        result = collect_to_polars(
            store.read(
                feature,
                filters=[nw.col("sample_uid") == 999],
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        )

        assert result.is_empty()
        assert result.schema[METAXY_PROVENANCE_BY_FIELD] == pl.Map(pl.String(), pl.String())
        assert result.schema[METAXY_DATA_VERSION_BY_FIELD] == pl.Map(pl.String(), pl.String())


def test_postgresql_read_missing_feature_schema_empty_result_returns_empty(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """Missing-feature reads with zero rows should return empty results, not validation errors."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )

        result = collect_to_polars(
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        )
        assert result.is_empty()


def test_postgresql_read_missing_feature_schema_filter_to_zero_rows_returns_empty(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """Missing-feature reads filtered to zero rows should return empty results, not validation errors."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT,
                {METAXY_DATA_VERSION_BY_FIELD} TEXT
            )
            """
        )
        store.engine.connection.raw_sql(
            f"""
            INSERT INTO {table_name} (sample_uid, {METAXY_PROVENANCE_BY_FIELD}, {METAXY_DATA_VERSION_BY_FIELD})
            VALUES
                (1, '{{"frames":"h1","audio":"h2"}}', '{{"frames":"v1","audio":"v2"}}')
            """
        )

        result = collect_to_polars(
            store.read(
                missing_feature_key,
                filters=[nw.col("sample_uid") == 999],
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )
        )
        assert result.is_empty()


def test_postgresql_read_missing_required_system_columns_raises_schema_error(
    clean_pg_store: MetadataStore, test_graph
) -> None:
    """Missing required Metaxy system columns should raise a clear schema error on full reads."""
    with clean_pg_store.open(mode="r") as store:
        missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
        table_name = store.get_table_name(missing_feature_key)

        store.engine.connection.raw_sql(f"DROP TABLE IF EXISTS {table_name}")
        store.engine.connection.raw_sql(
            f"""
            CREATE TABLE {table_name} (
                sample_uid BIGINT,
                {METAXY_PROVENANCE_BY_FIELD} TEXT
            )
            """
        )

        with pytest.raises(ValueError, match="Required system columns are missing from the result set"):
            store.read(
                missing_feature_key,
                with_feature_history=True,
                with_sample_history=True,
                include_soft_deleted=True,
            )


def test_parse_json_system_columns_all_null_remain_null_without_forced_schema(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """All-NULL required system columns should not force a Struct schema."""
    feature_key = test_features["UpstreamFeatureA"].key
    df = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [None, None],
            METAXY_DATA_VERSION_BY_FIELD: [None, None],
        }
    )

    parsed = pg_connector._parse_json_to_struct_columns(
        df,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )
    pg_connector._validate_required_system_struct_columns(
        parsed,
        feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )

    assert parsed.schema[METAXY_PROVENANCE_BY_FIELD] in (pl.Null, pl.String)
    assert parsed.schema[METAXY_DATA_VERSION_BY_FIELD] in (pl.Null, pl.String)
    assert parsed[METAXY_PROVENANCE_BY_FIELD].to_list() == [None, None]
    assert parsed[METAXY_DATA_VERSION_BY_FIELD].to_list() == [None, None]


def test_validate_required_system_columns_allow_inferred_sparse_fields(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Required system columns should rely on inferred Struct fields without backfilling missing keys."""
    feature_key = test_features["UpstreamFeatureA"].key
    df = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: ['{"frames":"h1"}'],
            METAXY_DATA_VERSION_BY_FIELD: ['{"frames":"v1"}'],
        }
    )
    parsed = pg_connector._parse_json_to_struct_columns(
        df,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )
    pg_connector._validate_required_system_struct_columns(
        parsed,
        feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )

    assert isinstance(parsed.schema[METAXY_PROVENANCE_BY_FIELD], pl.Struct)
    assert isinstance(parsed.schema[METAXY_DATA_VERSION_BY_FIELD], pl.Struct)
    assert parsed[METAXY_PROVENANCE_BY_FIELD].to_list() == [{"frames": "h1"}]
    assert parsed[METAXY_DATA_VERSION_BY_FIELD].to_list() == [{"frames": "v1"}]


def test_validate_required_system_columns_ignores_field_order_with_feature_schema(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Field-name order should not matter for inferred Struct validation."""
    feature_key = test_features["UpstreamFeatureA"].key
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [{"audio": "h2", "frames": "h1"}],
            METAXY_DATA_VERSION_BY_FIELD: [{"frames": "v1", "audio": "v2"}],
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_validate_required_system_columns_allows_extra_fields_with_feature_schema(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph, test_features: dict
) -> None:
    """Extra inferred fields should remain valid when system JSON decodes to Struct."""
    feature_key = test_features["UpstreamFeatureA"].key
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h2", "extra": "x"}],
            METAXY_DATA_VERSION_BY_FIELD: [{"frames": "v1", "audio": "v2", "extra": "x"}],
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_validate_required_system_columns_without_feature_schema_allows_different_field_sets(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Required system columns should not need matching inferred field sets."""
    missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h2"}],
            METAXY_DATA_VERSION_BY_FIELD: [{"frames": "v1"}],
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        missing_feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_validate_required_system_columns_without_feature_schema_ignores_field_order(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Without feature schema lookup, decoded Struct validation ignores key order."""
    missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h2"}],
            METAXY_DATA_VERSION_BY_FIELD: [{"audio": "v2", "frames": "v1"}],
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        missing_feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_validate_required_system_columns_without_feature_schema_allows_consistent_extra_fields(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Without feature schema lookup, extra inferred fields should remain valid."""
    missing_feature_key = FeatureKey(["test_stores", "missing_feature"])
    parsed = pl.DataFrame(
        {
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h2", "extra": "x"}],
            METAXY_DATA_VERSION_BY_FIELD: [{"audio": "v2", "extra": "x", "frames": "v1"}],
        }
    )

    pg_connector._validate_required_system_struct_columns(
        parsed,
        missing_feature_key.table_name,
        [METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD],
    )


def test_parse_json_user_columns_do_not_require_feature_in_graph(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """User JSON decode should not require feature definition lookup."""
    df = pl.DataFrame({"user_json": ['{"model":"resnet","version":"1"}']})

    result = pg_connector._parse_json_to_struct_columns(df, ["user_json"])

    assert isinstance(result.schema["user_json"], pl.Struct)
    assert result["user_json"].to_list() == [{"model": "resnet", "version": "1"}]


def test_parse_json_user_columns_infers_from_full_column(
    pg_connector: PostgreSQLTableConnector, test_graph: FeatureGraph
) -> None:
    """Schema inference for user JSON should include sparse keys from all rows."""
    df = pl.DataFrame({"user_json": ['{"a":1}', '{"a":2,"b":"x"}']})

    result = pg_connector._parse_json_to_struct_columns(df, ["user_json"])

    assert isinstance(result.schema["user_json"], pl.Struct)
    assert result["user_json"].to_list() == [{"a": 1, "b": None}, {"a": 2, "b": "x"}]


def test_parse_json_user_columns_with_incompatible_shapes_fallback_to_strings(
    pg_connector: PostgreSQLTableConnector, test_graph
) -> None:
    """Incompatible user JSON rows should remain strings instead of failing decode."""
    original_values = ['{"a":1}', '{"a":{"nested":2}}']
    df = pl.DataFrame({"user_json": original_values})

    result = pg_connector._parse_json_to_struct_columns(df, ["user_json"])

    assert result.schema["user_json"] == pl.Utf8
    assert result["user_json"].to_list() == original_values


def test_postgresql_user_jsonb_infers_schema_from_all_rows(
    clean_pg_store_auto_cast_on: MetadataStore, test_graph: FeatureGraph, test_features: dict
) -> None:
    """User JSONB decode should infer schema across all rows without dropping sparse fields."""
    with clean_pg_store_auto_cast_on.open(mode="w") as store:
        feature = test_features["UpstreamFeatureA"]

        df = pl.DataFrame(
            {
                "sample_uid": [1, 2],
                METAXY_PROVENANCE_BY_FIELD: [
                    {"frames": "h1", "audio": "h2"},
                    {"frames": "h3", "audio": "h4"},
                ],
                "user_json": pl.Series(
                    name="user_json",
                    values=[
                        {"a": 1},
                        {"a": 2, "b": "x"},
                    ],
                    dtype=pl.Struct([pl.Field("a", pl.Int64), pl.Field("b", pl.Utf8)]),
                ),
            }
        )
        store.write(feature, df)

        result = collect_to_polars(store.read(feature)).sort("sample_uid")
        assert isinstance(result.schema["user_json"], pl.Struct)
        assert result["user_json"].to_list() == [{"a": 1, "b": None}, {"a": 2, "b": "x"}]


def test_postgresql_storage_database_keeps_tables_in_schema(
    clean_postgres_db: str, test_graph: FeatureGraph, test_features: dict
) -> None:
    import psycopg

    with psycopg.connect(clean_postgres_db, autocommit=True) as conn:
        conn.execute("CREATE SCHEMA analytics")

    feature = test_features["UpstreamFeatureA"]
    store = MetadataStore(
        engine=PostgreSQLEngine(clean_postgres_db),
        storage=IbisStorage(database="analytics"),
        auto_create_tables=True,
    )
    df = pl.DataFrame(
        {
            "sample_uid": [1, 2],
            METAXY_PROVENANCE_BY_FIELD: [{"frames": "h1", "audio": "h1"}, {"frames": "h2", "audio": "h2"}],
        }
    )

    with store.open("w"):
        store.write(feature, df)
        table_name = store.get_table_name(feature.spec.key)
        assert table_name in store.engine.connection.list_tables(database="analytics")
        assert table_name not in store.engine.connection.list_tables()

        store.write(feature, df.with_columns(pl.col("sample_uid") + 2))
        store.delete(feature, filters=nw.col("sample_uid") == 1, soft=False)
        assert sorted(collect_to_polars(store.read(feature))["sample_uid"].to_list()) == [2, 3, 4]

        store.drop_feature_metadata(feature)
        assert not store.has_feature(feature)
