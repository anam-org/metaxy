"""Read-only and read-write connectors: the storages they serve, and which storages of a store they can serve."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import narwhals as nw
import polars as pl
import pytest
from metaxy import FeatureDefinition, MetadataStore
from metaxy.ext.delta import DeltaStorage, DeltaTableRef
from metaxy.ext.iceberg import IcebergStorage
from metaxy.ext.lance import LanceStorage
from metaxy.ext.polars.connectors.delta import PolarsDeltaConnector
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.metadata_store.connector import Connector, ReadOnlyConnector, _filter_to_matching_groups
from metaxy.metadata_store.exceptions import ReadOnlyStorageError
from metaxy.metadata_store.storage import Storage
from metaxy.metadata_store.table_ref import TableRef
from metaxy.utils import collect_to_polars
from narwhals.typing import Frame

StorageT = TypeVar("StorageT", bound=Storage)


class GenericConnector(Connector[None, StorageT, TableRef]):
    """A connector class that leaves its storage type to subclasses."""

    def read(
        self,
        conn: None,
        table_ref: TableRef,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        raise NotImplementedError

    def write(
        self, conn: None, table_ref: TableRef, df: Frame, *, auto_create_tables: bool, partitions: Any = None
    ) -> None:
        raise NotImplementedError

    def has_table(self, conn: None, table_ref: TableRef) -> bool:
        raise NotImplementedError

    def drop(self, conn: None, table_ref: TableRef) -> None:
        raise NotImplementedError

    def delete(self, conn: None, table_ref: TableRef, filters: Sequence[nw.Expr] | None) -> None:
        raise NotImplementedError


class DeltaOnlyConnector(GenericConnector[DeltaStorage]):
    pass


class DeltaOrIcebergConnector(GenericConnector[DeltaStorage | IcebergStorage]):
    pass


class InheritingConnector(DeltaOnlyConnector):
    pass


@pytest.fixture
def delta_storage() -> DeltaStorage:
    return DeltaStorage(location="s3://bucket/delta")


@pytest.fixture
def iceberg_storage() -> IcebergStorage:
    return IcebergStorage.model_construct()


@pytest.fixture
def lance_storage() -> LanceStorage:
    return LanceStorage(location="s3://bucket/lance")


def test_connector_serves_its_storage_type(delta_storage: DeltaStorage, iceberg_storage: IcebergStorage) -> None:
    connector = DeltaOnlyConnector()

    assert connector.supports(delta_storage)
    assert not connector.supports(iceberg_storage)


def test_connector_serves_every_type_of_a_union(
    delta_storage: DeltaStorage, iceberg_storage: IcebergStorage, lance_storage: LanceStorage
) -> None:
    connector = DeltaOrIcebergConnector()

    assert connector.supports(delta_storage)
    assert connector.supports(iceberg_storage)
    assert not connector.supports(lance_storage)


def test_subclass_inherits_the_storage_type(delta_storage: DeltaStorage, lance_storage: LanceStorage) -> None:
    connector = InheritingConnector()

    assert connector.supports(delta_storage)
    assert not connector.supports(lance_storage)


def test_matching_groups_on_a_native_duckdb_frame() -> None:
    import duckdb

    with duckdb.connect() as conn:
        history = conn.sql("""
            SELECT * FROM (VALUES (1, NULL, true), (2, NULL, false), (3, 'other', false)) t(id, sample, touched)
        """)
        rows = _filter_to_matching_groups(nw.from_native(history), nw.col("touched"), ["sample"])
        assert rows.select("id").sort("id").collect().rows() == [(1,), (2,)]


def test_connector_without_storage_type_fails(delta_storage: DeltaStorage) -> None:
    with pytest.raises(TypeError, match="GenericConnector does not set the storage type of ReadOnlyConnector"):
        GenericConnector().supports(delta_storage)


class ReadOnlyDeltaStorage(DeltaStorage):
    """Delta tables that the test store only reads."""


class DeltaReadOnlyConnector(ReadOnlyConnector[None, ReadOnlyDeltaStorage, DeltaTableRef]):
    """Reads Delta tables, but does not write them."""

    def __init__(self) -> None:
        self._delta = PolarsDeltaConnector()

    def read(
        self,
        conn: None,
        table_ref: DeltaTableRef,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        return self._delta.read(conn, table_ref, filters=filters, columns=columns)

    def has_table(self, conn: None, table_ref: DeltaTableRef) -> bool:
        return self._delta.has_table(conn, table_ref)


@pytest.fixture
def upstream(test_features: dict[str, FeatureDefinition]) -> FeatureDefinition:
    return test_features["UpstreamFeatureA"]


@pytest.fixture
def prod_location(tmp_path: Path, upstream: FeatureDefinition) -> str:
    """A directory of Delta tables with two rows of `upstream`, written by a full connector."""
    location = str(tmp_path / "prod")
    with MetadataStore(engine=PolarsEngine(), storage=DeltaStorage(location=location)).open("w") as prod:
        prod.write(
            upstream,
            pl.DataFrame({"sample_uid": [1, 2], "metaxy_provenance_by_field": [{"frames": "h", "audio": "h"}] * 2}),
        )
    return location


def test_read_only_connector_serves_a_fallback_storage(
    tmp_path: Path, prod_location: str, upstream: FeatureDefinition
) -> None:
    store = MetadataStore(
        engine=PolarsEngine(connectors=[DeltaReadOnlyConnector()]),
        storage=DeltaStorage(location=str(tmp_path / "dev")),
        fallback_storage=[ReadOnlyDeltaStorage(location=prod_location)],
    )

    with store:
        assert sorted(collect_to_polars(store.read(upstream))["sample_uid"].to_list()) == [1, 2]


def test_read_only_connector_cannot_serve_the_primary_storage(prod_location: str) -> None:
    with pytest.raises(ReadOnlyStorageError, match="DeltaReadOnlyConnector only reads ReadOnlyDeltaStorage"):
        MetadataStore(
            engine=PolarsEngine(connectors=[DeltaReadOnlyConnector()]),
            storage=ReadOnlyDeltaStorage(location=prod_location),
        )
