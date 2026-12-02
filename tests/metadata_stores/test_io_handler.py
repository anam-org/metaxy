"""The storage type of IO handlers, which selects the storages that a handler serves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar

import narwhals as nw
import pytest
from metaxy.ext.delta import DeltaStorageConfig
from metaxy.ext.iceberg import IcebergStorageConfig
from metaxy.ext.lance import LanceStorageConfig
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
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
    with pytest.raises(TypeError, match="GenericHandler does not set the storage type of IOHandler"):
        GenericHandler().can_handle(delta_storage)
