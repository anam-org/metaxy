"""IO readers and handlers: the storages they serve, and which storages of a store they can serve."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import narwhals as nw
import polars as pl
import pytest
from metaxy import FeatureDefinition, MetadataStore
from metaxy.ext.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.ext.iceberg import IcebergStorageConfig
from metaxy.ext.lance import LanceStorageConfig
from metaxy.ext.polars.engine import PolarsEngine
from metaxy.ext.polars.handlers.delta import PolarsDeltaHandler
from metaxy.metadata_store.exceptions import ReadOnlyStorageError
from metaxy.metadata_store.io_handler import IOHandler, IOReader
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.utils import collect_to_polars
from narwhals.typing import Frame

StorageT = TypeVar("StorageT", bound=StorageConfig)


class GenericHandler(IOHandler[None, StorageT, TableRef]):
    """A handler class that leaves its storage type to subclasses."""

    def read(
        self,
        conn: None,
        table_id: TableRef,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        raise NotImplementedError

    def write(
        self, conn: None, table_id: TableRef, df: Frame, *, auto_create_tables: bool, partitions: Any = None
    ) -> None:
        raise NotImplementedError

    def has_table(self, conn: None, table_id: TableRef) -> bool:
        raise NotImplementedError

    def drop(self, conn: None, table_id: TableRef) -> None:
        raise NotImplementedError

    def delete(self, conn: None, table_id: TableRef, filters: Sequence[nw.Expr] | None) -> None:
        raise NotImplementedError


class DeltaOnlyHandler(GenericHandler[DeltaStorageConfig]):
    pass


class DeltaOrIcebergHandler(GenericHandler[DeltaStorageConfig | IcebergStorageConfig]):
    pass


class InheritingHandler(DeltaOnlyHandler):
    pass


@pytest.fixture
def delta_storage() -> DeltaStorageConfig:
    return DeltaStorageConfig(location="s3://bucket/delta")


@pytest.fixture
def iceberg_storage() -> IcebergStorageConfig:
    return IcebergStorageConfig.model_construct()


@pytest.fixture
def lance_storage() -> LanceStorageConfig:
    return LanceStorageConfig(location="s3://bucket/lance")


def test_handler_serves_its_storage_type(
    delta_storage: DeltaStorageConfig, iceberg_storage: IcebergStorageConfig
) -> None:
    handler = DeltaOnlyHandler()

    assert handler.can_handle(delta_storage)
    assert not handler.can_handle(iceberg_storage)


def test_handler_serves_every_type_of_a_union(
    delta_storage: DeltaStorageConfig, iceberg_storage: IcebergStorageConfig, lance_storage: LanceStorageConfig
) -> None:
    handler = DeltaOrIcebergHandler()

    assert handler.can_handle(delta_storage)
    assert handler.can_handle(iceberg_storage)
    assert not handler.can_handle(lance_storage)


def test_subclass_inherits_the_storage_type(
    delta_storage: DeltaStorageConfig, lance_storage: LanceStorageConfig
) -> None:
    handler = InheritingHandler()

    assert handler.can_handle(delta_storage)
    assert not handler.can_handle(lance_storage)


def test_handler_without_storage_type_fails(delta_storage: DeltaStorageConfig) -> None:
    with pytest.raises(TypeError, match="GenericHandler does not set the storage type of IOReader"):
        GenericHandler().can_handle(delta_storage)


class ReadOnlyDeltaStorageConfig(DeltaStorageConfig):
    """Delta tables that the test store only reads."""


class DeltaReader(IOReader[None, ReadOnlyDeltaStorageConfig, DeltaTableIdentifier]):
    """Reads Delta tables, but does not write them."""

    def __init__(self) -> None:
        self._delta = PolarsDeltaHandler()

    def read(
        self,
        conn: None,
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        return self._delta.read(conn, table_id, filters=filters, columns=columns)

    def has_table(self, conn: None, table_id: DeltaTableIdentifier) -> bool:
        return self._delta.has_table(conn, table_id)


@pytest.fixture
def upstream(test_features: dict[str, FeatureDefinition]) -> FeatureDefinition:
    return test_features["UpstreamFeatureA"]


@pytest.fixture
def prod_location(tmp_path: Path, upstream: FeatureDefinition) -> str:
    """A directory of Delta tables with two rows of `upstream`, written by a full handler."""
    location = str(tmp_path / "prod")
    with MetadataStore(engine=PolarsEngine(), storage=DeltaStorageConfig(location=location)).open("w") as prod:
        prod.write(
            upstream,
            pl.DataFrame({"sample_uid": [1, 2], "metaxy_provenance_by_field": [{"frames": "h", "audio": "h"}] * 2}),
        )
    return location


def test_reader_serves_a_fallback_storage(tmp_path: Path, prod_location: str, upstream: FeatureDefinition) -> None:
    store = MetadataStore(
        engine=PolarsEngine(handlers=[DeltaReader()]),
        storage=DeltaStorageConfig(location=str(tmp_path / "dev")),
        fallback_storage=[ReadOnlyDeltaStorageConfig(location=prod_location)],
    )

    with store:
        assert sorted(collect_to_polars(store.read(upstream))["sample_uid"].to_list()) == [1, 2]


def test_reader_cannot_serve_the_primary_storage(prod_location: str) -> None:
    with pytest.raises(ReadOnlyStorageError, match="DeltaReader only reads ReadOnlyDeltaStorageConfig"):
        MetadataStore(
            engine=PolarsEngine(handlers=[DeltaReader()]),
            storage=ReadOnlyDeltaStorageConfig(location=prod_location),
        )
