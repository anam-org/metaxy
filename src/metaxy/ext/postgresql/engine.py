"""PostgreSQL query engine using Ibis with Polars versioning."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.ext.polars.versioning import PolarsVersioningEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.metadata_store.exceptions import HashAlgorithmNotSupportedError
from metaxy.models.plan import FeaturePlan
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from ibis.backends.postgres import Backend as PostgresBackend


@public
class PostgreSQLEngine(IbisEngine["PostgresBackend"]):
    """Query engine for PostgreSQL backends using Ibis with Polars versioning.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.postgresql.engine.PostgreSQLEngine"
        connection_string = "postgresql://user:pass@localhost:5432/metaxy"
        ```
    """

    _versioning_engine_cls = PolarsVersioningEngine

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        connection_params: dict[str, Any] | None = None,
        connectors: Sequence[ReadOnlyConnector[PostgresBackend, Any, Any]] | None = None,
        keep_connection_open: bool = False,
    ) -> None:
        """Initialize the engine.

        Args:
            connection_string: PostgreSQL connection string.
            connection_params: Ibis connection parameters, used if `connection_string` is not set.
            connectors: Extra connectors, tried before the default ones.
            keep_connection_open: Whether the connection stays open after the store closes. See
                [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine].
        """
        if connection_string is None and connection_params is None:
            raise ValueError("Must provide either connection_string or connection_params for PostgreSQL")

        super().__init__(
            connection_string=connection_string,
            backend="postgres" if connection_string is None else None,
            connection_params=connection_params,
            connectors=connectors,
            keep_connection_open=keep_connection_open,
        )

    def _create_default_connectors(self) -> list[ReadOnlyConnector[PostgresBackend, Any, Any]]:
        from metaxy.ext.postgresql.connectors.native import PostgreSQLTableConnector

        return [PostgreSQLTableConnector()]

    def _create_hash_functions(self) -> dict:
        return {}

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH32

    @contextmanager
    def _create_versioning_engine(self, plan: FeaturePlan) -> Generator[PolarsVersioningEngine]:
        yield PolarsVersioningEngine(plan=plan)

    def validate_hash_algorithm_support(self, algorithm: HashAlgorithm) -> None:
        supported = PolarsVersioningEngine.supported_hash_algorithms()
        if algorithm not in supported:
            raise HashAlgorithmNotSupportedError(
                f"Hash algorithm '{algorithm.value}' not supported. "
                f"Supported algorithms: {', '.join(a.value for a in sorted(supported, key=lambda a: a.value))}"
            )

    def display(self) -> str:
        from metaxy.metadata_store.utils import sanitize_uri

        location = self.connection_string or "postgresql"
        return f"PostgreSQLEngine(connection={sanitize_uri(location)})"
