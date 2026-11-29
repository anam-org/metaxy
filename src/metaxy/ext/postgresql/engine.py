"""PostgreSQL compute engine using Ibis with Polars versioning."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisComputeEngine
from metaxy.ext.polars.versioning import PolarsVersioningEngine
from metaxy.metadata_store.exceptions import HashAlgorithmNotSupportedError
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.models.plan import FeaturePlan
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from ibis.backends.postgres import Backend as PostgresBackend


@public
class PostgreSQLEngine(IbisComputeEngine["PostgresBackend"]):
    """Compute engine for PostgreSQL backends using Ibis with Polars versioning."""

    versioning_engine_cls = PolarsVersioningEngine

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        connection_params: dict[str, Any] | None = None,
        auto_cast_struct_for_jsonb: bool = True,
        handlers: Sequence[IOHandler[PostgresBackend, Any]] | None = None,
    ) -> None:
        """Initialize the engine.

        Args:
            connection_string: PostgreSQL connection string.
            connection_params: Ibis connection parameters, used if `connection_string` is not set.
            auto_cast_struct_for_jsonb: Whether to store all Struct columns as JSONB.
                Metaxy system columns are always stored as JSONB.
            handlers: Extra IO handlers, tried before the default ones.
        """
        if connection_string is None and connection_params is None:
            raise ValueError("Must provide either connection_string or connection_params for PostgreSQL")

        super().__init__(
            connection_string=connection_string,
            backend="postgres" if connection_string is None else None,
            connection_params=connection_params,
            handlers=handlers,
        )
        self.auto_cast_struct_for_jsonb = auto_cast_struct_for_jsonb

    def _create_default_handlers(self) -> list[IOHandler[PostgresBackend, Any]]:
        from metaxy.ext.postgresql.handlers.native import PostgreSQLSQLHandler

        return [PostgreSQLSQLHandler(auto_cast_struct_for_jsonb=self.auto_cast_struct_for_jsonb)]

    def _create_hash_functions(self) -> dict:
        return {}

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH32

    @contextmanager
    def create_versioning_engine(self, plan: FeaturePlan) -> Generator[PolarsVersioningEngine]:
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
