"""Abstract base classes for storage handlers.

An `IOReader` reads one storage format through one compute engine, and an `IOHandler` also writes it.
The compute engine's connection is passed to each method call.

Examples of concrete handlers:

- `IbisTableHandler` — Ibis engines reading and writing SQL tables
- `DuckDBDuckLakeHandler` — the DuckDB engine reading and writing DuckLake tables
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar, Generic, Self, TypeVar, get_args, get_origin

import narwhals as nw
from narwhals.typing import Frame
from typing_extensions import NoDefault

from metaxy._decorators import public
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition

ConnectionT = TypeVar("ConnectionT", contravariant=True)
StorageT = TypeVar("StorageT", bound=StorageConfig, contravariant=True)
TableRefT = TypeVar("TableRefT", bound=TableRef)


@public
class IOReader(ABC, Generic[ConnectionT, StorageT, TableRefT]):
    """Reads a specific storage format via a specific compute engine.

    A reader serves only the fallback storages of a store, which the store does not write to.
    An [`IOHandler`][metaxy.metadata_store.io_handler.IOHandler] also writes the storage, so it can serve the primary
    storage too.

    Type parameters:

    - `ConnectionT`: the connection type of the
      [compute engine][metaxy.metadata_store.compute_engine.ComputeEngine], for example an Ibis [`SQLBackend`](https://ibis-project.org/reference/connection). It is
      contravariant: a reader that accepts any `SQLBackend` can serve a DuckDB engine,
      but a reader that requires a DuckDB connection cannot serve a ClickHouse engine.

    - `StorageT`: the [`StorageConfig`][metaxy.metadata_store.storage_config.StorageConfig] type that the reader
      serves, for example [`DeltaStorageConfig`][metaxy.ext.delta.DeltaStorageConfig], or a union of storage types.

    - `TableRefT`: the [`TableRef`][metaxy.metadata_store.table_ref.TableRef] type, for example
      [`SQLTableIdentifier`][metaxy.metadata_store.table_ref.SQLTableIdentifier].
    """

    # The `StorageT` argument of the class, or a type variable of a generic reader class.
    _storage_type: ClassVar[Any] = StorageT

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            origin = get_origin(base)
            if not (isinstance(origin, type) and issubclass(origin, IOReader)):
                continue
            # A type variable of `origin` takes the argument at its position in `origin`'s parameters.
            storage_type = origin._storage_type
            if isinstance(storage_type, TypeVar) and storage_type in origin.__parameters__:
                storage_type = get_args(base)[origin.__parameters__.index(storage_type)]
            cls._storage_type = storage_type
            return

    def can_handle(self, storage_config: StorageConfig) -> bool:
        """Whether this reader can handle I/O for `storage_config`.

        By default, whether `storage_config` is an instance of the reader's `StorageT`.
        """
        storage_type = type(self)._storage_type
        if isinstance(storage_type, TypeVar):
            storage_type = getattr(storage_type, "__default__", NoDefault)
            if storage_type is NoDefault:
                raise TypeError(f"{type(self).__name__} does not set the storage type of IOReader")
        return isinstance(storage_config, storage_type)

    @abstractmethod
    def read(
        self,
        conn: ConnectionT,
        table_id: TableRefT,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        """Read from `table_id` using `conn`.

        Returns `None` when the table does not exist.
        """
        ...

    @abstractmethod
    def has_table(
        self,
        conn: ConnectionT,
        table_id: TableRefT,
    ) -> bool:
        """Whether `table_id` exists."""
        ...

    def get_store_metadata(
        self,
        table_id: TableRefT,
    ) -> dict[str, Any]:
        """Return backend-specific metadata for `table_id`.

        Default returns an empty dict.
        """
        return {}

    def on_open(self, conn: ConnectionT, mode: AccessMode, storage_config: StorageT) -> None:
        """Called after the compute engine connects, once for each storage this reader serves.

        Override to prepare the connection for `storage_config` (e.g. load extensions, attach catalogs).
        """

    def on_close(self, conn: ConnectionT, storage_config: StorageT) -> None:
        """Called before the compute engine disconnects, once for each storage this reader serves."""


@public
class IOHandler(IOReader[ConnectionT, StorageT, TableRefT]):
    """Reads and writes a specific storage format via a specific compute engine.

    A handler implements every operation of a metadata store on its storage: reading, writing, dropping tables and
    deleting rows. Type parameters are the same as for [`IOReader`][metaxy.metadata_store.io_handler.IOReader].
    """

    @abstractmethod
    def write(
        self,
        conn: ConnectionT,
        table_id: TableRefT,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Write `df` to `table_id` using `conn`.

        Missing tables are created if `auto_create_tables` is set or if the storage format creates them on write.
        Storage formats with native partitioning partition the tables they create by `partitions`.

        The store passes `metaxy_provenance_by_field` and `metaxy_data_version_by_field` as `Map` columns,
        except in lazy SQL frames, where they can still be `Struct` columns.
        """
        ...

    @abstractmethod
    def drop(
        self,
        conn: ConnectionT,
        table_id: TableRefT,
    ) -> None:
        """Drop the table identified by `table_id`."""
        ...

    @abstractmethod
    def delete(
        self,
        conn: ConnectionT,
        table_id: TableRefT,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        """Hard-delete rows matching `filters` from `table_id`."""
        ...

    @contextmanager
    def write_scope(self, conn: ConnectionT) -> Generator[Self]:  # noqa: ARG002
        """Scope around a single `write` call.

        Override to acquire and release resources (e.g. transactions) for one write.
        """
        yield self
