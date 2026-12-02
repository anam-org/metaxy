"""Abstract base class for compute engines.

A `ComputeEngine` maintains a flat handler registry of
[`IOReader`][metaxy.metadata_store.io_handler.IOReader] and [`IOHandler`][metaxy.metadata_store.io_handler.IOHandler]
instances.
User-provided handlers take priority; defaults are lazily appended
via `_create_default_handlers`.

```python
import metaxy as mx
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.lance import LanceStorageConfig

mx.MetadataStore(
    engine=DuckDBEngine(database=":memory:"),
    fallback_storage=[LanceStorageConfig(location="s3://bucket/prod")],
)
```

The store opens the engine with [`ComputeEngine.session`][metaxy.metadata_store.compute_engine.ComputeEngine.session].
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.metadata_store.io_handler import IOHandler, IOReader
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.types import AccessMode
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.versioning import VersioningEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from metaxy.models.plan import FeaturePlan

HandlerT = TypeVar("HandlerT", bound=IOReader[Any, Any, Any])
ConnT = TypeVar("ConnT")


@public
class ComputeEngine(ABC, Generic[ConnT]):
    """Abstract compute engine with a flat handler registry.

    Subclasses provide a ``connection``, default handlers, and versioning support.
    Only handlers that accept the engine's connection type `ConnT` can be registered.
    """

    # Subclasses must set this to the VersioningEngine class they support.
    _versioning_engine_cls: type[VersioningEngine]

    _handlers: list[IOReader[ConnT, Any, Any]]
    _defaults_loaded: bool

    def __init__(self, *, handlers: Sequence[IOReader[ConnT, Any, Any]] | None = None) -> None:
        self._handlers = list(handlers or [])
        self._defaults_loaded = False
        self._storages: dict[int, tuple[StorageConfig, IOReader[ConnT, Any, Any]]] = {}
        self._mode: AccessMode = "r"
        self._exit_stack: ExitStack | None = None

    # --- session -------------------------------------------------------------

    @contextmanager
    def session(self, mode: AccessMode) -> Generator[Self]:
        """Open the engine in `mode` for the duration of the context.

        The [`on_open`][metaxy.metadata_store.io_handler.IOReader.on_open] hook of a handler runs once for each
        storage it serves, and [`on_close`][metaxy.metadata_store.io_handler.IOReader.on_close] runs before the
        engine closes. Storages resolved while the session is open are opened on first use.
        """
        with ExitStack() as stack:
            self._mode = mode
            self.open(mode)
            stack.callback(self.close)
            self._exit_stack = stack
            try:
                for storage_config, handler in list(self._storages.values()):
                    self._open_storage(storage_config, handler)
                yield self
            finally:
                self._exit_stack = None

    def _open_storage(self, storage_config: StorageConfig, handler: IOReader[ConnT, Any, Any]) -> None:
        """Run the hooks of `handler` for `storage_config` while the engine is open."""
        assert self._exit_stack is not None
        handler.on_open(self.connection, self._mode, storage_config)
        self._exit_stack.callback(handler.on_close, self.connection, storage_config)

    # --- handler registry ----------------------------------------------------

    def _ensure_defaults(self) -> None:
        """Lazily append default handlers (once)."""
        if not self._defaults_loaded:
            self._handlers.extend(self._create_default_handlers())
            self._defaults_loaded = True

    def get_handler(self, storage_config: StorageConfig) -> IOReader[ConnT, Any, Any]:
        """Return the first reader or handler that can handle `storage_config`."""
        registered = self._storages.get(id(storage_config))
        if registered is not None:
            return registered[1]
        self._ensure_defaults()
        for h in self._handlers:
            if h.can_handle(storage_config):
                self._storages[id(storage_config)] = (storage_config, h)
                if self._exit_stack is not None:
                    self._open_storage(storage_config, h)
                return h
        from metaxy.metadata_store.exceptions import NoHandlerError

        raise NoHandlerError(f"No handler registered for {type(storage_config).__name__}")

    def get_writer(self, storage_config: StorageConfig) -> IOHandler[ConnT, Any, Any]:
        """Return the handler of `storage_config`, which must also write it.

        Raises:
            ReadOnlyStorageError: If the engine only has a reader for `storage_config`.
        """
        handler = self.get_handler(storage_config)
        if not isinstance(handler, IOHandler):
            from metaxy.metadata_store.exceptions import ReadOnlyStorageError

            raise ReadOnlyStorageError(
                f"{type(handler).__name__} only reads {type(storage_config).__name__}, "
                "so it can serve this storage only as a fallback storage."
            )
        return handler

    def can_handle(self, storage_config: StorageConfig) -> bool:
        """Whether any registered handler can handle this storage_config."""
        self._ensure_defaults()
        return any(h.can_handle(storage_config) for h in self._handlers)

    def find_handler(self, handler_cls: type[HandlerT]) -> HandlerT | None:
        """Return the first registered handler that is an instance of ``handler_cls``."""
        self._ensure_defaults()
        return next((h for h in self._handlers if isinstance(h, handler_cls)), None)

    @abstractmethod
    def _create_default_handlers(self) -> list[IOReader[ConnT, Any, Any]]:
        """Return default handlers for this engine. Called once, lazily."""
        ...

    def native_storage(self) -> StorageConfig | None:
        """Return the storage the engine owns natively, or `None` if it has none.

        A store without an explicit primary storage reads and writes here.
        """
        return None

    @property
    @abstractmethod
    def connection(self) -> ConnT:
        """The compute engine's active connection."""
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

    # --- CRUD (delegated to handler) -----------------------------------------

    def read(
        self,
        key: FeatureKey,
        storage_config: StorageConfig,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        return self.get_handler(storage_config).read(
            self.connection, storage_config.resolve(key), filters=filters, columns=columns
        )

    def write(
        self,
        key: FeatureKey,
        df: Frame,
        storage_config: StorageConfig,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        with self.get_writer(storage_config).write_scope(self.connection) as handler:
            handler.write(
                self.connection,
                storage_config.resolve(key),
                df,
                auto_create_tables=auto_create_tables,
                partitions=partitions,
            )

    def has_feature(
        self,
        key: FeatureKey,
        storage_config: StorageConfig,
    ) -> bool:
        return self.get_handler(storage_config).has_table(self.connection, storage_config.resolve(key))

    def drop(
        self,
        key: FeatureKey,
        storage_config: StorageConfig,
    ) -> None:
        self.get_writer(storage_config).drop(self.connection, storage_config.resolve(key))

    def delete(
        self,
        key: FeatureKey,
        storage_config: StorageConfig,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        self.get_writer(storage_config).delete(self.connection, storage_config.resolve(key), filters)

    def get_store_metadata(
        self,
        key: FeatureKey,
        storage_config: StorageConfig,
    ) -> dict[str, Any]:
        return self.get_handler(storage_config).get_store_metadata(storage_config.resolve(key))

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
