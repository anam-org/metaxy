"""Tests for the multi-connector registry on QueryEngine."""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Self

import duckdb
import narwhals as nw
import polars as pl
import pytest
from metaxy.ext.delta import DeltaStorage, DeltaTableIdentifier
from metaxy.ext.duckdb.connectors.lance import DuckDBLanceConnector
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ibis import IbisStorage
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.ext.lance import LanceStorage
from metaxy.ext.polars.connectors.delta import PolarsDeltaConnector
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.exceptions import NoConnectorError
from metaxy.metadata_store.storage import Storage
from metaxy.metadata_store.table_ref import SQLTableIdentifier, TableRef
from metaxy.metadata_store.types import AccessMode
from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_polars
from narwhals.typing import Frame
from pydantic import ValidationError


class UnhandledStorage(Storage):
    """Storage that no built-in connector serves."""

    def resolve(self, key: FeatureKey) -> TableRef:
        raise NotImplementedError


@pytest.mark.ibis
@pytest.mark.duckdb
class TestConnectorRegistry:
    """Test the flat connector registry on QueryEngine."""

    def test_default_connectors_loaded_lazily(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        assert not engine._defaults_loaded
        sc = IbisStorage()
        connector = engine.get_connector(sc)
        assert engine._defaults_loaded
        assert isinstance(connector, IbisTableConnector)

    def test_get_connector_returns_capable_connector(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        sc = IbisStorage()
        connector = engine.get_connector(sc)
        assert isinstance(connector, IbisTableConnector)

    def test_get_connector_raises_no_connector_error(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        sc = UnhandledStorage()
        with pytest.raises(NoConnectorError, match="No connector registered for UnhandledStorage"):
            engine.get_connector(sc)

    def test_user_override_takes_priority(self) -> None:
        custom_connector = IbisTableConnector()
        engine = DuckDBEngine(
            database=":memory:",
            connectors=[custom_connector],
        )
        sc = IbisStorage()
        # User-provided connector comes first
        assert engine.get_connector(sc) is custom_connector

    def test_lance_default_connector(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        sc = LanceStorage(location="/tmp/lance")
        connector = engine.get_connector(sc)
        assert isinstance(connector, DuckDBLanceConnector)

    def test_lance_user_override(self) -> None:
        custom_lance = DuckDBLanceConnector()
        engine = DuckDBEngine(
            database=":memory:",
            connectors=[custom_lance],
        )
        sc = LanceStorage(location="/tmp/lance")
        assert engine.get_connector(sc) is custom_lance

    def test_defaults_loaded_only_once(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        engine._ensure_defaults()
        count_after_first = len(engine._connectors)
        engine._ensure_defaults()
        assert len(engine._connectors) == count_after_first

    def test_supports(self) -> None:
        engine = DuckDBEngine(database=":memory:")
        assert engine.supports(IbisStorage())
        assert engine.supports(LanceStorage(location="/tmp/lance"))


@pytest.mark.ibis
@pytest.mark.duckdb
class TestMultiStorageConnectorResolution:
    """Test that a DuckDB engine can work with both SQL and Lance storages."""

    @pytest.fixture
    def multi_store(self, tmp_path: Path) -> MetadataStore:
        engine = DuckDBEngine(database=":memory:")
        return MetadataStore(
            engine=engine,
            storage=IbisStorage(),
            fallback_storage=[LanceStorage(location=str(tmp_path / "lance_data"))],
        )

    def test_connector_resolution_for_sql_storage(self, multi_store: MetadataStore) -> None:
        assert multi_store.storage is not None
        connector = multi_store.engine.get_connector(multi_store.storage)
        assert isinstance(connector, IbisTableConnector)

    def test_connector_resolution_for_lance_storage(self, multi_store: MetadataStore) -> None:
        connector = multi_store.engine.get_connector(multi_store.fallback_storage[0])
        assert isinstance(connector, DuckDBLanceConnector)


def _metadata(sample_uids: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "sample_uid": sample_uids,
            METAXY_PROVENANCE_BY_FIELD: [{"frames": f"h{uid}", "audio": f"h{uid}"} for uid in sample_uids],
        }
    )


@pytest.mark.ibis
@pytest.mark.duckdb
@pytest.mark.usefixtures("test_graph")
class TestFallbackStorage:
    """A store reads from its primary storage first, then from its fallback storages, and writes only to the primary."""

    @pytest.fixture
    def database(self, tmp_path: Path) -> Path:
        database = tmp_path / "metadata.duckdb"
        with duckdb.connect(database) as conn:
            conn.execute("CREATE SCHEMA prod")
            conn.execute("CREATE SCHEMA dev")
        return database

    @pytest.fixture
    def prod_storage(self) -> IbisStorage:
        return IbisStorage(database="prod")

    @pytest.fixture
    def dev_storage(self) -> IbisStorage:
        return IbisStorage(database="dev")

    @pytest.fixture
    def make_store(self, database: Path) -> Callable[..., MetadataStore]:
        def make(storage: Storage | None = None, fallback_storage: Sequence[Storage] = ()) -> MetadataStore:
            return MetadataStore(
                engine=DuckDBEngine(database=database),
                storage=storage,
                fallback_storage=fallback_storage,
                auto_create_tables=True,
            )

        return make

    @pytest.fixture
    def upstream(self, test_features: dict[str, Any]) -> Any:
        return test_features["UpstreamFeatureA"]

    @pytest.fixture
    def prod_with_upstream(
        self, make_store: Callable[..., MetadataStore], prod_storage: IbisStorage, upstream: Any
    ) -> None:
        with make_store(prod_storage).open("w") as prod:
            prod.write(upstream, _metadata([1, 2]))

    @pytest.fixture
    def dev_store(
        self,
        make_store: Callable[..., MetadataStore],
        dev_storage: IbisStorage,
        prod_storage: IbisStorage,
    ) -> MetadataStore:
        return make_store(dev_storage, [prod_storage])

    @pytest.mark.usefixtures("prod_with_upstream")
    def test_reads_from_fallback_storage(self, dev_store: MetadataStore, upstream: Any) -> None:
        with dev_store:
            assert dev_store.has_feature(upstream)
            assert sorted(collect_to_polars(dev_store.read(upstream))["sample_uid"].to_list()) == [1, 2]

    @pytest.mark.usefixtures("prod_with_upstream")
    def test_primary_storage_takes_precedence(self, dev_store: MetadataStore, upstream: Any) -> None:
        with dev_store.open("w"):
            dev_store.write(upstream, _metadata([3]))
            assert collect_to_polars(dev_store.read(upstream))["sample_uid"].to_list() == [3]

    def test_writes_go_to_primary_storage_only(
        self,
        dev_store: MetadataStore,
        make_store: Callable[..., MetadataStore],
        prod_storage: IbisStorage,
        upstream: Any,
    ) -> None:
        with dev_store.open("w"):
            dev_store.write(upstream, _metadata([1]))

        with make_store(prod_storage) as prod:
            assert not prod.has_feature(upstream)

    def test_has_feature_is_false_when_no_storage_has_it(self, dev_store: MetadataStore, upstream: Any) -> None:
        with dev_store:
            assert not dev_store.has_feature(upstream)

    def test_storage_defaults_to_engine_native_storage(
        self, make_store: Callable[..., MetadataStore], database: Path, upstream: Any
    ) -> None:
        store = make_store()
        assert store.storage == IbisStorage()

        with store.open("w"):
            store.write(upstream, _metadata([1]))
            assert collect_to_polars(store.read(upstream))["sample_uid"].to_list() == [1]

    def test_table_identifier_comes_from_primary_storage(self, dev_store: MetadataStore, upstream: Any) -> None:
        assert dev_store.get_table_identifier(upstream.spec.key) == SQLTableIdentifier(
            upstream.spec.key.table_name, database="dev"
        )

    def test_table_name_requires_sql_storage(self, tmp_path: Path, upstream: Any) -> None:
        store = MetadataStore(engine=DuckDBEngine(database=":memory:"), storage=LanceStorage(location=str(tmp_path)))
        with pytest.raises(TypeError, match="LanceStorage does not store features in SQL tables"):
            store.get_table_name(upstream.spec.key)

    def test_unhandled_fallback_storage_fails_at_construction(
        self, make_store: Callable[..., MetadataStore], dev_storage: IbisStorage
    ) -> None:
        with pytest.raises(NoConnectorError, match="UnhandledStorage"):
            make_store(dev_storage, [UnhandledStorage()])


class UnusedStorage(IbisStorage):
    """Storage that no store in these tests uses."""


class RecordingSQLConnector(IbisTableConnector):
    """Table connector that records its lifecycle events."""

    def __init__(self, events: list[str], *, storage_type: type[Storage] = IbisStorage) -> None:
        super().__init__()
        self.events = events
        self.storage_type = storage_type

    def supports(self, storage: Storage) -> bool:
        return type(storage) is self.storage_type

    def on_open(self, conn: Any, mode: AccessMode, storage: Storage) -> None:  # noqa: ARG002
        assert isinstance(storage, IbisStorage)
        self.events.append(f"on_open:{mode}:{storage.database}")

    def on_close(self, conn: Any, storage: Storage) -> None:  # noqa: ARG002
        assert isinstance(storage, IbisStorage)
        self.events.append(f"on_close:{storage.database}")

    @contextmanager
    def write_scope(self, conn: Any) -> Generator[Self]:  # noqa: ARG002
        self.events.append("write_scope:enter")
        yield self
        self.events.append("write_scope:exit")


@pytest.mark.ibis
@pytest.mark.duckdb
@pytest.mark.usefixtures("test_graph")
class TestConnectorLifecycle:
    """The engine opens each storage of the store once per connection with its connector and scopes each write."""

    @pytest.fixture
    def events(self) -> list[str]:
        return []

    @pytest.fixture
    def unused_events(self) -> list[str]:
        return []

    @pytest.fixture
    def database(self, tmp_path: Path) -> Path:
        database = tmp_path / "metadata.duckdb"
        with duckdb.connect(database) as conn:
            conn.execute("CREATE SCHEMA primary_schema")
        return database

    @pytest.fixture
    def engine(self, database: Path, events: list[str], unused_events: list[str]) -> DuckDBEngine:
        return DuckDBEngine(
            database=database,
            connectors=[
                RecordingSQLConnector(unused_events, storage_type=UnusedStorage),
                RecordingSQLConnector(events),
            ],
        )

    @pytest.fixture
    def primary_storage(self) -> IbisStorage:
        return IbisStorage(database="primary_schema")

    @pytest.fixture
    def fallback_storage(self) -> IbisStorage:
        return IbisStorage(database="fallback_schema")

    @pytest.fixture
    def store(self, engine: DuckDBEngine, primary_storage: IbisStorage) -> MetadataStore:
        return MetadataStore(engine=engine, storage=primary_storage, auto_create_tables=True)

    def test_hooks_wrap_the_connection_and_each_write(
        self, store: MetadataStore, events: list[str], test_features: dict[str, Any]
    ) -> None:
        upstream = test_features["UpstreamFeatureA"]
        with store.open("w"):
            store.write(upstream, _metadata([1]))
            store.write(upstream, _metadata([2]))
            assert store.has_feature(upstream)
            collect_to_polars(store.read(upstream))

        assert events == [
            "on_open:w:primary_schema",
            *["write_scope:enter", "write_scope:exit"] * 2,
            "on_close:primary_schema",
        ]

    def test_hooks_run_once_per_storage_served_by_the_connector(
        self,
        engine: DuckDBEngine,
        primary_storage: IbisStorage,
        fallback_storage: IbisStorage,
        events: list[str],
    ) -> None:
        store = MetadataStore(engine=engine, storage=primary_storage, fallback_storage=[fallback_storage])
        with store:
            pass

        assert events == [
            "on_open:r:primary_schema",
            "on_open:r:fallback_schema",
            "on_close:fallback_schema",
            "on_close:primary_schema",
        ]

    def test_connectors_without_a_storage_are_not_opened(self, store: MetadataStore, unused_events: list[str]) -> None:
        with store:
            pass

        assert unused_events == []

    def test_connector_resolved_while_open_is_opened(self, engine: DuckDBEngine, unused_events: list[str]) -> None:
        with engine.session("r"):
            engine.get_connector(UnusedStorage(database="unused"))
            assert unused_events == ["on_open:r:unused"]

        assert unused_events == ["on_open:r:unused", "on_close:unused"]


class CapturingDeltaConnector(PolarsDeltaConnector):
    """Delta connector that records the schema of every frame it writes."""

    def __init__(self) -> None:
        super().__init__()
        self.schemas: list[nw.Schema] = []

    def write(
        self,
        conn: None,
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        self.schemas.append(nw.from_native(df).collect_schema())
        super().write(conn, table_id, df, auto_create_tables=auto_create_tables, partitions=partitions)


@pytest.mark.delta
@pytest.mark.polars
@pytest.mark.usefixtures("test_graph")
class TestWriteFrameContract:
    """Connectors receive `*_by_field` columns as `Map`, whatever form the caller passes."""

    @pytest.fixture
    def connector(self) -> CapturingDeltaConnector:
        return CapturingDeltaConnector()

    @pytest.fixture
    def store(self, tmp_path: Path, connector: CapturingDeltaConnector) -> MetadataStore:
        return MetadataStore(engine=PolarsEngine(connectors=[connector]), storage=DeltaStorage(location=str(tmp_path)))

    @pytest.mark.parametrize(
        "to_native",
        [
            pytest.param(lambda df: df, id="polars"),
            pytest.param(pl.DataFrame.lazy, id="polars-lazy"),
            pytest.param(pl.DataFrame.to_arrow, id="pyarrow"),
        ],
    )
    def test_struct_columns_arrive_as_maps(
        self,
        store: MetadataStore,
        connector: CapturingDeltaConnector,
        test_features: dict[str, Any],
        to_native: Callable[[pl.DataFrame], Any],
    ) -> None:
        upstream = test_features["UpstreamFeatureA"]
        with store.open("w"):
            store.write(upstream, to_native(_metadata([1])))
            read_schema = store.read(upstream).collect_schema()

        (written_schema,) = connector.schemas
        for schema in (written_schema, read_schema):
            assert isinstance(schema[METAXY_PROVENANCE_BY_FIELD], nw.Map)
            assert isinstance(schema[METAXY_DATA_VERSION_BY_FIELD], nw.Map)


@pytest.mark.ibis
@pytest.mark.duckdb
@pytest.mark.usefixtures("test_graph")
class TestQualifiedSQLStorage:
    """An `IbisStorage` with a `database` keeps every table in that schema."""

    @pytest.fixture
    def database(self, tmp_path: Path) -> Path:
        database = tmp_path / "metadata.duckdb"
        with duckdb.connect(database) as conn:
            conn.execute("CREATE SCHEMA analytics")
        return database

    @pytest.fixture
    def store(self, database: Path) -> MetadataStore:
        return MetadataStore(
            engine=DuckDBEngine(database=database),
            storage=IbisStorage(database="analytics"),
            auto_create_tables=True,
        )

    @pytest.fixture
    def upstream(self, test_features: dict[str, Any]) -> Any:
        return test_features["UpstreamFeatureA"]

    def test_crud_stays_in_schema(self, store: MetadataStore, upstream: Any) -> None:
        table_id = store.get_table_identifier(upstream.spec.key)
        assert table_id == SQLTableIdentifier(upstream.spec.key.table_name, database="analytics")

        with store.open("w"):
            store.write(upstream, _metadata([1, 2]))
            assert table_id.table_name in store.engine.connection.list_tables(database="analytics")
            assert table_id.table_name not in store.engine.connection.list_tables()
            assert store.has_feature(upstream)

            store.delete(upstream, filters=nw.col("sample_uid") == 1, soft=False)
            assert collect_to_polars(store.read(upstream))["sample_uid"].to_list() == [2]

            store.drop_feature_metadata(upstream)
            assert not store.has_feature(upstream)

    def test_store_metadata_names_database(self, store: MetadataStore, upstream: Any) -> None:
        with store.open("w"):
            store.write(upstream, _metadata([1]))
            assert store.get_store_metadata(upstream)["resolved_from"]["database"] == "analytics"

    def test_display_names_database(self, store: MetadataStore) -> None:
        assert store.display() == (f"MetadataStore(engine={store.engine.display()}, storage=[analytics.*])")


class TestStorageValidation:
    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="location"):
            IbisStorage(location="metadata.duckdb")  # ty: ignore[unknown-argument]

    def test_storage_is_abstract(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            Storage()  # ty: ignore[abstract-class-instantiation]


@pytest.mark.ibis
@pytest.mark.duckdb
class TestStoreAccessors:
    def test_accessors_return_components(self, tmp_path: Path) -> None:
        engine = DuckDBEngine(database=":memory:")
        storage = IbisStorage(database="dev")
        fallback = LanceStorage(location=str(tmp_path))
        store = MetadataStore(engine=engine, storage=storage, fallback_storage=[fallback])

        assert store.engine is engine
        assert store.storage is storage
        assert store.fallback_storage == (fallback,)
