"""Ibis-based query engine for SQL databases."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, TypeVar, cast

from metaxy._decorators import public
from metaxy.ext.ibis import IbisStorage
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.ext.ibis.versioning import IbisVersioningEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.metadata_store.exceptions import (
    HashAlgorithmNotSupportedError,
    StoreNotOpenError,
)
from metaxy.metadata_store.query_engine import QueryEngine
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from ibis.backends.sql import SQLBackend

    from metaxy.metadata_store.types import AccessMode
    from metaxy.models.plan import FeaturePlan


IbisConnT = TypeVar("IbisConnT", bound="SQLBackend")


# ---------------------------------------------------------------------------
# Ibis query engine
# ---------------------------------------------------------------------------


@public
class IbisEngine(QueryEngine[IbisConnT], ABC):
    """Abstract query engine for SQL backends using Ibis.

    Concrete subclasses (DuckDB, ClickHouse, PostgreSQL, BigQuery) bind `IbisConnT` to their
    Ibis backend, must implement ``_create_hash_functions`` and may provide custom connectors.

    Args:
        connection_string: Ibis connection string, for example `clickhouse://host:9000/db`.
        backend: Ibis backend name, for example `clickhouse`, `postgres` or `duckdb`. Used with `connection_params`
            if `connection_string` is not set.
        connection_params: Backend-specific connection parameters.
        connectors: Extra connectors, tried before the default ones.
        keep_connection_open: Whether the connection stays open after the store closes.
            A kept connection is opened once and reused by every session of the store, so lazy frames read from the
            store can still be collected after it closes. For a database server, a kept connection holds a
            connection slot for the life of the engine.
    """

    _versioning_engine_cls = IbisVersioningEngine

    def __init__(
        self,
        *,
        connection_string: str | None = None,
        backend: str | None = None,
        connection_params: dict[str, Any] | None = None,
        connectors: Sequence[ReadOnlyConnector[IbisConnT, Any, Any]] | None = None,
        keep_connection_open: bool = False,
    ) -> None:
        super().__init__(connectors=connectors)
        self.keep_connection_open = keep_connection_open
        self.connection_string = connection_string
        self.backend = backend
        self.connection_params = connection_params or {}
        self._conn: IbisConnT | None = None

    @property
    def connection(self) -> IbisConnT:
        if self._conn is None:
            raise StoreNotOpenError("Ibis connection is not open. Store must be used as a context manager.")
        return self._conn

    # --- lifecycle -----------------------------------------------------------

    def _create_default_connectors(self) -> list[ReadOnlyConnector[IbisConnT, Any, Any]]:
        return [IbisTableConnector()]

    def native_storage(self) -> IbisStorage:
        return IbisStorage()

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        import ibis

        if self.keep_connection_open and self._conn is not None:
            return
        if self.connection_string:
            self._conn = cast(IbisConnT, ibis.connect(self.connection_string))
        else:
            assert self.backend is not None, "backend must be set if connection_string is None"
            backend_module = getattr(ibis, self.backend)
            self._conn = cast(IbisConnT, backend_module.connect(**self.connection_params))

    def close(self) -> None:
        if self.keep_connection_open:
            return
        if self._conn is not None:
            self._conn.disconnect()
        self._conn = None

    def __getstate__(self) -> dict[str, Any]:
        # A kept connection belongs to this process.
        return {**self.__dict__, "_conn": None}

    # --- properties ----------------------------------------------------------

    @property
    def sqlalchemy_url(self) -> str:
        if self.connection_string:
            return self.connection_string
        raise ValueError(
            "SQLAlchemy URL not available. Store was initialized with backend + connection_params "
            "instead of a connection string."
        )

    # --- hashing / versioning ------------------------------------------------

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.MD5

    def validate_hash_algorithm_support(self, algorithm: HashAlgorithm) -> None:
        hash_functions = self._create_hash_functions()
        if algorithm not in hash_functions:
            supported = [algo.value for algo in hash_functions]
            raise HashAlgorithmNotSupportedError(
                f"Hash algorithm '{algorithm.value}' not supported. Supported algorithms: {', '.join(supported)}"
            )

    @abstractmethod
    def _create_hash_functions(self) -> dict:
        """Return a mapping of HashAlgorithm to Ibis hash function callables.

        Must be implemented by each concrete backend.
        """
        ...

    @contextmanager
    def _create_versioning_engine(self, plan: FeaturePlan) -> Generator[IbisVersioningEngine]:
        if self._conn is None:
            raise RuntimeError("Cannot create versioning engine: adapter is not open.")

        hash_functions = self._create_hash_functions()
        engine = self._versioning_engine_cls(
            plan=plan,
            hash_functions=hash_functions,  # ty: ignore[unknown-argument]
        )
        try:
            yield engine  # ty: ignore[invalid-yield]
        finally:
            pass

    # --- display / config ----------------------------------------------------

    def display(self) -> str:
        from metaxy.metadata_store.utils import sanitize_uri

        backend_info = self.connection_string or f"{self.backend}"
        sanitized_info = sanitize_uri(backend_info)
        return f"{self.__class__.__name__}(backend={sanitized_info})"
