"""Abstract base classes for storage connectors.

A `ReadOnlyConnector` reads one storage format through one query engine, and a `Connector` also writes it.
The query engine's connection is passed to each method call.

Examples of concrete connectors:

- `IbisTableConnector` — Ibis engines reading and writing SQL tables
- `DuckDBDuckLakeConnector` — the DuckDB engine reading and writing DuckLake tables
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
from metaxy.metadata_store.storage import Storage
from metaxy.metadata_store.table_ref import TableRef
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition

ConnectionT = TypeVar("ConnectionT", contravariant=True)
StorageT = TypeVar("StorageT", bound=Storage, contravariant=True)
TableRefT = TypeVar("TableRefT", bound=TableRef)


@public
class ReadOnlyConnector(ABC, Generic[ConnectionT, StorageT, TableRefT]):
    """Reads a specific storage format via a specific query engine.

    A read-only connector serves only the fallback storages of a store, which the store does not write to.
    A [`Connector`][metaxy.metadata_store.connector.Connector] also writes the storage, so it can serve the primary
    storage too.

    Type parameters:

    - `ConnectionT`: the connection type of the
      [query engine][metaxy.metadata_store.query_engine.QueryEngine], for example an Ibis [`SQLBackend`](https://ibis-project.org/reference/connection). It is
      contravariant: a connector that accepts any `SQLBackend` can serve a DuckDB engine,
      but a connector that requires a DuckDB connection cannot serve a ClickHouse engine.

    - `StorageT`: the [`Storage`][metaxy.metadata_store.storage.Storage] type that the connector
      serves, for example [`DeltaStorage`][metaxy.ext.delta.DeltaStorage], or a union of storage types.

    - `TableRefT`: the [`TableRef`][metaxy.metadata_store.table_ref.TableRef] type, for example
      [`SQLTableRef`][metaxy.metadata_store.table_ref.SQLTableRef].
    """

    # The `StorageT` argument of the class, or a type variable of a generic connector class.
    _storage_type: ClassVar[Any] = StorageT

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for base in getattr(cls, "__orig_bases__", ()):
            origin = get_origin(base)
            if not (isinstance(origin, type) and issubclass(origin, ReadOnlyConnector)):
                continue
            # A type variable of `origin` takes the argument at its position in `origin`'s parameters.
            storage_type = origin._storage_type
            if isinstance(storage_type, TypeVar) and storage_type in origin.__parameters__:
                storage_type = get_args(base)[origin.__parameters__.index(storage_type)]
            cls._storage_type = storage_type
            return

    def supports(self, storage: Storage) -> bool:
        """Whether this connector supports `storage`.

        By default, whether `storage` is an instance of the connector's `StorageT`.
        """
        storage_type = type(self)._storage_type
        if isinstance(storage_type, TypeVar):
            storage_type = getattr(storage_type, "__default__", NoDefault)
            if storage_type is NoDefault:
                raise TypeError(f"{type(self).__name__} does not set the storage type of ReadOnlyConnector")
        return isinstance(storage, storage_type)

    @abstractmethod
    def read(
        self,
        conn: ConnectionT,
        table_ref: TableRefT,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        """Read from `table_ref` using `conn`.

        Returns `None` when the table does not exist.
        """
        ...

    @abstractmethod
    def has_table(
        self,
        conn: ConnectionT,
        table_ref: TableRefT,
    ) -> bool:
        """Whether `table_ref` exists."""
        ...

    def _read_candidate_groups(
        self,
        conn: ConnectionT,
        table_ref: TableRefT,
        *,
        filters: Sequence[nw.Expr],
        columns: Sequence[str],
        predicate: nw.Expr,
        group_columns: list[str],
    ) -> nw.LazyFrame[Any] | None:
        """Read the rows of every group that has a row matching `predicate`. The result may include other groups.

        `columns` must include the group columns and the columns of `predicate`.
        """
        history = self.read(conn, table_ref, filters=filters, columns=columns)
        if history is None:
            return None
        return self._filter_candidate_groups(history, predicate, group_columns)

    def _filter_candidate_groups(
        self, history: nw.LazyFrame[Any], predicate: nw.Expr, group_columns: list[str]
    ) -> nw.LazyFrame[Any]:
        """Keep every row of the groups that have a row matching `predicate`. The result may include other groups."""
        # The joins match GROUP BY semantics for nullable keys.
        if history.implementation == nw.Implementation.POLARS:
            # Collected keys keep the optimizer from sharing one scan between the keys and the history,
            # which would buffer the whole history.
            keys = history.filter(predicate).select(group_columns).unique().collect().to_native().lazy()
            return nw.from_native(history.to_native().join(keys, on=group_columns, how="semi", nulls_equal=True))
        if history.implementation == nw.Implementation.IBIS:
            rows = history.to_native()
            keys = history.filter(predicate).select(group_columns).to_native()
            return nw.from_native(rows.semi_join(keys, [rows[col].identical_to(keys[col]) for col in group_columns]))
        return history.filter(predicate.any().over(group_columns))

    def get_store_metadata(
        self,
        table_ref: TableRefT,
    ) -> dict[str, Any]:
        """Return backend-specific metadata for `table_ref`.

        Default returns an empty dict.
        """
        return {}

    def on_open(self, conn: ConnectionT, mode: AccessMode, storage: StorageT) -> None:
        """Called after the query engine connects, once for each storage this connector serves.

        Override to prepare the connection for `storage` (e.g. load extensions, attach catalogs).
        """

    def on_close(self, conn: ConnectionT, storage: StorageT) -> None:
        """Called before the query engine disconnects, once for each storage this connector serves."""


@public
class Connector(ReadOnlyConnector[ConnectionT, StorageT, TableRefT]):
    """Reads and writes a specific storage format via a specific query engine.

    A connector implements every operation of a metadata store on its storage: reading, writing, dropping tables and
    deleting rows. Type parameters are the same as for [`ReadOnlyConnector`][metaxy.metadata_store.connector.ReadOnlyConnector].
    """

    @abstractmethod
    def write(
        self,
        conn: ConnectionT,
        table_ref: TableRefT,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Write `df` to `table_ref` using `conn`.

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
        table_ref: TableRefT,
    ) -> None:
        """Drop the table identified by `table_ref`."""
        ...

    @abstractmethod
    def delete(
        self,
        conn: ConnectionT,
        table_ref: TableRefT,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        """Hard-delete rows matching `filters` from `table_ref`."""
        ...

    @contextmanager
    def write_scope(self, conn: ConnectionT) -> Generator[Self]:  # noqa: ARG002
        """Scope around a single `write` call.

        Override to acquire and release resources (e.g. transactions) for one write.
        """
        yield self
