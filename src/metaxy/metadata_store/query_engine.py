"""Abstract base class for query engines.

A `QueryEngine` maintains a flat connector registry of
[`ReadOnlyConnector`][metaxy.metadata_store.connector.ReadOnlyConnector] and [`Connector`][metaxy.metadata_store.connector.Connector]
instances.
User-provided connectors take priority; defaults are lazily appended
via `_create_default_connectors`.

```python
import metaxy as mx
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.lance import LanceStorage

mx.MetadataStore(
    engine=DuckDBEngine(database=":memory:"),
    fallback_storage=[LanceStorage(location="s3://bucket/prod")],
)
```

The store opens the engine with [`QueryEngine.session`][metaxy.metadata_store.query_engine.QueryEngine.session].
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.metadata_store.connector import Connector, ReadOnlyConnector
from metaxy.metadata_store.storage import Storage
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.versioning import VersioningEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from metaxy.models.plan import FeaturePlan

ConnectorT = TypeVar("ConnectorT", bound=ReadOnlyConnector[Any, Any, Any])
ConnT = TypeVar("ConnT")


@public
class QueryEngine(ABC, Generic[ConnT]):
    """Abstract query engine with a flat connector registry.

    Subclasses provide a ``connection``, default connectors, and versioning support.
    Only connectors that accept the engine's connection type `ConnT` can be registered.
    """

    # Subclasses must set this to the VersioningEngine class they support.
    _versioning_engine_cls: type[VersioningEngine]

    _connectors: list[ReadOnlyConnector[ConnT, Any, Any]]
    _defaults_loaded: bool

    def __init__(self, *, connectors: Sequence[ReadOnlyConnector[ConnT, Any, Any]] | None = None) -> None:
        self._connectors = list(connectors or [])
        self._defaults_loaded = False
        self._storages: dict[int, tuple[Storage, ReadOnlyConnector[ConnT, Any, Any]]] = {}
        self._mode: AccessMode = "r"
        self._exit_stack: ExitStack | None = None

    # --- session -------------------------------------------------------------

    @contextmanager
    def session(self, mode: AccessMode) -> Generator[Self]:
        """Open the engine in `mode` for the duration of the context.

        The [`on_open`][metaxy.metadata_store.connector.ReadOnlyConnector.on_open] hook of a connector runs once for each
        storage it serves, and [`on_close`][metaxy.metadata_store.connector.ReadOnlyConnector.on_close] runs before the
        engine closes. Storages resolved while the session is open are opened on first use.
        """
        with ExitStack() as stack:
            self._mode = mode
            self.open(mode)
            stack.callback(self.close)
            self._exit_stack = stack
            try:
                for storage, connector in list(self._storages.values()):
                    self._open_storage(storage, connector)
                yield self
            finally:
                self._exit_stack = None

    def _open_storage(self, storage: Storage, connector: ReadOnlyConnector[ConnT, Any, Any]) -> None:
        """Run the hooks of `connector` for `storage` while the engine is open."""
        assert self._exit_stack is not None
        connector.on_open(self.connection, self._mode, storage)
        self._exit_stack.callback(connector.on_close, self.connection, storage)

    # --- connector registry ----------------------------------------------------

    def _ensure_defaults(self) -> None:
        """Lazily append default connectors (once)."""
        if not self._defaults_loaded:
            self._connectors.extend(self._create_default_connectors())
            self._defaults_loaded = True

    def get_connector(self, storage: Storage) -> ReadOnlyConnector[ConnT, Any, Any]:
        """Return the first connector that supports `storage`."""
        registered = self._storages.get(id(storage))
        if registered is not None:
            return registered[1]
        self._ensure_defaults()
        for h in self._connectors:
            if h.supports(storage):
                self._storages[id(storage)] = (storage, h)
                if self._exit_stack is not None:
                    self._open_storage(storage, h)
                return h
        from metaxy.metadata_store.exceptions import NoConnectorError

        raise NoConnectorError(f"No connector registered for {type(storage).__name__}")

    def get_writer(self, storage: Storage) -> Connector[ConnT, Any, Any]:
        """Return the connector of `storage`, which must also write it.

        Raises:
            ReadOnlyStorageError: If the engine only has a read-only connector for `storage`.
        """
        connector = self.get_connector(storage)
        if not isinstance(connector, Connector):
            from metaxy.metadata_store.exceptions import ReadOnlyStorageError

            raise ReadOnlyStorageError(
                f"{type(connector).__name__} only reads {type(storage).__name__}, "
                "so it can serve this storage only as a fallback storage."
            )
        return connector

    def supports(self, storage: Storage) -> bool:
        """Whether any registered connector supports this storage."""
        self._ensure_defaults()
        return any(h.supports(storage) for h in self._connectors)

    def find_connector(self, connector_cls: type[ConnectorT]) -> ConnectorT | None:
        """Return the first registered connector that is an instance of ``connector_cls``."""
        self._ensure_defaults()
        return next((h for h in self._connectors if isinstance(h, connector_cls)), None)

    @abstractmethod
    def _create_default_connectors(self) -> list[ReadOnlyConnector[ConnT, Any, Any]]:
        """Return default connectors for this engine. Called once, lazily."""
        ...

    def native_storage(self) -> Storage | None:
        """Return the storage the engine owns natively, or `None` if it has none.

        A store without an explicit primary storage reads and writes here.
        """
        return None

    @property
    @abstractmethod
    def connection(self) -> ConnT:
        """The query engine's active connection."""
        ...

    # --- lifecycle -----------------------------------------------------------

    @abstractmethod
    def open(self, mode: AccessMode) -> None:
        """Open/connect to the backend."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Close/disconnect from the backend."""
        ...

    # --- CRUD (delegated to connector) -----------------------------------------

    def read(
        self,
        key: FeatureKey,
        storage: Storage,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        return self.get_connector(storage).read(self.connection, storage.resolve(key), filters=filters, columns=columns)

    def _read_candidate_groups(
        self,
        key: FeatureKey,
        storage: Storage,
        *,
        filters: Sequence[nw.Expr],
        columns: Sequence[str],
        predicate: nw.Expr,
        group_columns: list[str],
    ) -> nw.LazyFrame[Any] | None:
        """Read the rows of every group that has a row matching `predicate`. The result may include other groups.

        `columns` must include the group columns and the columns of `predicate`.
        """
        connector = self.get_connector(storage)
        if type(self).read is QueryEngine.read:
            return connector._read_candidate_groups(
                self.connection,
                storage.resolve(key),
                filters=filters,
                columns=columns,
                predicate=predicate,
                group_columns=group_columns,
            )
        # An engine with its own `read` decides which rows are visible.
        history = self.read(key, storage, filters=filters, columns=columns)
        if history is None:
            return None
        return connector._filter_candidate_groups(history, predicate, group_columns)

    def write(
        self,
        key: FeatureKey,
        df: Frame,
        storage: Storage,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        with self.get_writer(storage).write_scope(self.connection) as connector:
            connector.write(
                self.connection,
                storage.resolve(key),
                df,
                auto_create_tables=auto_create_tables,
                partitions=partitions,
            )

    def has_feature(
        self,
        key: FeatureKey,
        storage: Storage,
    ) -> bool:
        return self.get_connector(storage).has_table(self.connection, storage.resolve(key))

    def drop(
        self,
        key: FeatureKey,
        storage: Storage,
    ) -> None:
        self.get_writer(storage).drop(self.connection, storage.resolve(key))

    def delete(
        self,
        key: FeatureKey,
        storage: Storage,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        self.get_writer(storage).delete(self.connection, storage.resolve(key), filters)

    def get_store_metadata(
        self,
        key: FeatureKey,
        storage: Storage,
    ) -> dict[str, Any]:
        return self.get_connector(storage).get_store_metadata(storage.resolve(key))

    # --- hashing / versioning ------------------------------------------------

    @abstractmethod
    def get_default_hash_algorithm(self) -> HashAlgorithm:
        """Return the default hash algorithm for this backend."""
        ...

    def validate_hash_algorithm_support(self, algorithm: HashAlgorithm) -> None:
        """Raise if `algorithm` is not supported.

        The default implementation is a no-op (all algorithms assumed supported).
        Override in backends with limited hash support.
        """

    @abstractmethod
    @contextmanager
    def _create_versioning_engine(self, plan: FeaturePlan) -> Generator[VersioningEngine]:
        """Create and yield a backend-specific ``VersioningEngine``."""
        ...

    # --- display / config ----------------------------------------------------

    @abstractmethod
    def display(self) -> str:
        """Human-readable description of the backend (for logs/CLI)."""
        ...
