"""Ibis-based I/O adapter for SQL databases.

Provides ``IbisTableAdapter`` (the compute engine) and ``IbisSQLHandler``
(the native SQL storage handler).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.ibis.versioning import IbisVersioningEngine, _build_ibis_map
from metaxy.metadata_store.compute_engine import ComputeEngine
from metaxy.metadata_store.exceptions import (
    FeatureNotFoundError,
    HashAlgorithmNotSupportedError,
    StoreNotOpenError,
    TableNotFoundError,
)
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    import ibis
    import ibis.expr.types
    from ibis.backends.sql import SQLBackend

    from metaxy.metadata_store.types import AccessMode
    from metaxy.models.plan import FeaturePlan

from metaxy.metadata_store.table_ref import SQLTableIdentifier

IbisConnT = TypeVar("IbisConnT", bound="SQLBackend")


@public
class IbisStorageConfig(StorageConfig):
    """Storage configuration for SQL tables in the database of an Ibis compute engine.

    Attributes:
        database: Dotted `catalog.schema` path (or only a schema) that holds the tables.
            If not set, the default of the connection is used.
        table_prefix: Prefix added to the table name of every feature.
    """

    database: str | None = None
    table_prefix: str = ""

    def resolve(self, key: FeatureKey) -> SQLTableIdentifier:
        return SQLTableIdentifier(table_name=f"{self.table_prefix}{key.table_name}", database=self.database)

    def display(self) -> str:
        return f"{self.database or 'default'}.{self.table_prefix}*"


# ---------------------------------------------------------------------------
# Storage handler: Ibis SQL tables
# ---------------------------------------------------------------------------


@public
class IbisSQLHandler(IOHandler["SQLBackend", SQLTableIdentifier]):
    """Reads and writes native SQL tables via an Ibis connection."""

    # Build Map keys per row for backends that reject a constant key array next to column values.
    _broadcast_map_keys: ClassVar[bool] = False

    # --- capability ----------------------------------------------------------

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, IbisStorageConfig)

    @staticmethod
    def is_table_not_found_error(e: Exception) -> bool:
        """Whether `e`, raised by an insert, indicates a missing table. Override for backend-specific errors."""
        import ibis.common.exceptions

        return isinstance(e, ibis.common.exceptions.TableNotFound)

    # --- helpers -------------------------------------------------------------

    def _get_filtered_ibis_lazy(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        import ibis.common.exceptions

        try:
            ibis_table = conn.table(table_id.table_name, database=table_id.database)
        except ibis.common.exceptions.TableNotFound:
            return None

        ibis_table = self.transform_after_read(conn, ibis_table, table_id)

        nw_frame = nw.from_native(ibis_table, eager_only=False)
        if not isinstance(nw_frame, nw.LazyFrame):
            raise TypeError(f"Expected narwhals LazyFrame from Ibis table, got {type(nw_frame)}")
        nw_lazy: nw.LazyFrame[Any] = nw_frame

        if filters:
            nw_lazy = nw_lazy.filter(*filters)

        return nw_lazy

    # --- CRUD ----------------------------------------------------------------

    def read(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        nw_lazy = self._get_filtered_ibis_lazy(conn, table_id, filters=filters)
        if nw_lazy is None:
            return None
        if columns is not None:
            nw_lazy = nw_lazy.select(columns)
        return nw_lazy

    def write(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        table_name, database = table_id.table_name, table_id.database
        df = self.transform_before_write(conn, df, table_id)
        df = self._handle_map_columns(conn, df, table_id)

        if df.implementation == nw.Implementation.IBIS:
            df_to_insert = df.to_native()
        else:
            df_to_insert = (df.collect() if isinstance(df, nw.LazyFrame) else df).to_arrow()

        try:
            conn.insert(table_name, obj=df_to_insert, database=database)
        except Exception as e:
            if not self.is_table_not_found_error(e):
                raise
            if auto_create_tables:
                import warnings

                warnings.warn(
                    f"AUTO_CREATE_TABLES is enabled - automatically creating table '{table_id.qualified_name}'. "
                    "Do not use in production! "
                    "Use proper database migration tools like Alembic for production deployments.",
                    UserWarning,
                    stacklevel=4,
                )
                self.create_table(conn, table_id, df_to_insert, partitions=partitions)
            else:
                raise TableNotFoundError(
                    f"Table '{table_id.qualified_name}' does not exist. "
                    f"Enable auto_create_tables=True to automatically create tables, "
                    f"or use proper database migration tools like Alembic to create the table first."
                ) from e

    def create_table(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,  # noqa: ARG002
    ) -> None:
        """Create `table_id` with the rows of `obj`.

        Override to partition the table by `partitions`.
        """
        conn.create_table(table_id.table_name, obj=obj, database=table_id.database)

    def has_table(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
    ) -> bool:
        return table_id.table_name in conn.list_tables(database=table_id.database)

    def drop(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
    ) -> None:
        if self.has_table(conn, table_id):
            conn.drop_table(table_id.table_name, database=table_id.database)

    def delete(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        from sqlglot import exp

        table_name, database = table_id.table_name, table_id.database
        filter_list = list(filters or [])

        if not filter_list:
            if not self.has_table(conn, table_id):
                raise TableNotFoundError(f"Table '{table_id.qualified_name}' does not exist.")
            conn.truncate_table(table_name, database=database)
            return

        where_clause = self.filters_to_sql_predicate(conn, table_id, filter_list)
        *database_parts, _ = table_id.table_parts()
        schema = database_parts[-1] if database_parts else None
        catalog = database_parts[-2] if len(database_parts) > 1 else None
        qualified_name = exp.table_(table_name, db=schema, catalog=catalog).sql(dialect=conn.name)
        conn.raw_sql(f"DELETE FROM {qualified_name} WHERE {where_clause}")  # ty: ignore[missing-attribute]

    def filters_to_sql_predicate(
        self, conn: SQLBackend, table_id: SQLTableIdentifier, filters: Sequence[nw.Expr]
    ) -> str:
        """Compile `filters` on the table `table_id` into a SQL predicate with unqualified column names."""
        from metaxy.metadata_store.utils import (
            _extract_where_expression,
            _strip_table_qualifiers,
        )

        nw_lazy = self._get_filtered_ibis_lazy(conn, table_id, filters=filters)
        if nw_lazy is None:
            raise FeatureNotFoundError(f"Table '{table_id.qualified_name}' not found in store")

        import ibis

        ibis_filtered = nw_lazy.to_native()
        if not isinstance(ibis_filtered, ibis.expr.types.Table):
            raise TypeError(f"Expected nw_lazy.to_native() to return an Ibis Table, got {type(ibis_filtered)!r}")
        select_sql = str(ibis_filtered.compile())

        dialect = conn.name
        predicate = _extract_where_expression(select_sql, dialect=dialect)
        if predicate is None:
            raise ValueError(f"Cannot extract WHERE clause for DELETE on {self.__class__.__name__}")

        predicate = predicate.transform(_strip_table_qualifiers())
        return predicate.sql(dialect=dialect) if dialect else predicate.sql()

    def get_store_metadata(
        self,
        table_id: SQLTableIdentifier,
    ) -> dict[str, Any]:
        return {"table_name": table_id.table_name, **({"database": table_id.database} if table_id.database else {})}

    # --- Map column handling -------------------------------------------------

    def _handle_map_columns(self, conn: SQLBackend, df: Frame, table_id: SQLTableIdentifier) -> Frame:
        """Convert metaxy system Struct columns to native Map format.

        Runs after ``transform_before_write``: backends that JSON-encode these
        columns first (e.g. PostgreSQL) leave no Struct columns here, so this is
        a no-op for them; native-Map backends convert them to Map storage.
        """
        import ibis.expr.datatypes as dt

        from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_PROVENANCE_BY_FIELD

        map_columns: set[str] = {METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD}

        # Also convert any user-defined Map columns if table already exists with Map schema
        table_schema: dict[str, dt.DataType] = {}
        if self.has_table(conn, table_id):
            schema = conn.table(table_id.table_name, database=table_id.database).schema()
            table_schema = {name: dtype for name, dtype in schema.items() if isinstance(dtype, dt.Map)}
            map_columns |= set(table_schema)

        if df.implementation == nw.Implementation.IBIS:
            return self._handle_ibis_map_columns(df, map_columns, table_schema, broadcast_keys=self._broadcast_map_keys)

        return self._handle_polars_frame_map_columns(df, map_columns)

    @staticmethod
    def _handle_ibis_map_columns(
        df: Frame,
        map_columns: set[str],
        table_schema: dict[str, Any],
        *,
        broadcast_keys: bool = False,
    ) -> Frame:
        """Convert Ibis Struct columns to Map(String, value_type) expressions (stays lazy)."""
        from typing import cast as typing_cast

        import ibis
        import ibis.expr.datatypes as dt

        ibis_table = typing_cast("ibis.Table", df.to_native())
        schema = ibis_table.schema()

        mutations: dict[str, ibis.Expr] = {}
        for col_name in map_columns:
            if col_name not in schema:
                continue
            col_dtype = schema[col_name]
            if not isinstance(col_dtype, dt.Struct):
                continue

            field_names = list(col_dtype.names)  # ty: ignore[invalid-argument-type]

            if col_name in table_schema:
                value_type = table_schema[col_name].value_type
            else:
                value_type = col_dtype.types[0] if col_dtype.types else dt.String()  # ty: ignore[not-subscriptable]

            if not field_names:
                mutations[col_name] = ibis.literal(
                    {},
                    type=dt.Map(dt.String(), value_type),  # ty: ignore[invalid-argument-type, missing-argument]
                )
                continue

            values = {name: ibis_table[col_name][name].cast(value_type) for name in field_names}
            mutations[col_name] = _build_ibis_map(values, broadcast_keys=broadcast_keys)

        if not mutations:
            return df

        return nw.from_native(ibis_table.mutate(**mutations), eager_only=False)  # ty: ignore[invalid-argument-type]

    @staticmethod
    def _handle_polars_frame_map_columns(df: Frame, map_columns: set[str]) -> Frame:
        """Convert Polars Struct columns to native Arrow Map columns."""
        from metaxy.utils import collect_to_polars
        from metaxy.utils._arrow_map import convert_structs_to_maps

        polars_df = collect_to_polars(df)
        polars_df = convert_structs_to_maps(polars_df, columns=list(map_columns))
        return nw.from_native(polars_df.to_arrow(), eager_only=False)

    # --- transform hooks (override in subclasses) ----------------------------

    def transform_after_read(
        self,
        conn: SQLBackend,
        table: ibis.Table,
        table_id: SQLTableIdentifier,
    ) -> ibis.Table:
        """Transform the Ibis table of `table_id` after it is read, e.g. to cast unsupported column types."""
        return table

    def transform_before_write(
        self,
        conn: SQLBackend,
        df: Frame,
        table_id: SQLTableIdentifier,
    ) -> Frame:
        """Transform `df` before it is written to `table_id`, e.g. to encode unsupported column types."""
        return df

    def ibis_type_to_polars(self, ibis_type: Any) -> Any:
        """Convert an Ibis data type to the corresponding Polars data type."""
        import ibis.expr.datatypes as dt
        import polars as pl

        try:
            return ibis_type.to_polars()
        except NotImplementedError:
            if isinstance(ibis_type, dt.Float16):
                return pl.Float32
            elif isinstance(ibis_type, dt.UUID):
                return pl.String
            elif isinstance(ibis_type, dt.JSON):
                return pl.String
            elif isinstance(ibis_type, dt.MACADDR):
                return pl.String
            elif isinstance(ibis_type, dt.INET):
                return pl.String
            elif isinstance(ibis_type, dt.GeoSpatial):
                return pl.Binary
            else:
                raise


# ---------------------------------------------------------------------------
# Ibis compute engine
# ---------------------------------------------------------------------------


@public
class IbisComputeEngine(ComputeEngine[IbisConnT], ABC):
    """Abstract compute engine for SQL backends using Ibis.

    Concrete subclasses (DuckDB, ClickHouse, PostgreSQL, BigQuery) bind `IbisConnT` to their
    Ibis backend, must implement ``_create_hash_functions`` and may provide custom handlers.
    """

    _versioning_engine_cls = IbisVersioningEngine

    def __init__(
        self,
        *,
        connection_string: str | None = None,
        backend: str | None = None,
        connection_params: dict[str, Any] | None = None,
        handlers: Sequence[IOHandler[IbisConnT, Any]] | None = None,
    ) -> None:
        super().__init__(handlers=handlers)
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

    def _create_default_handlers(self) -> list[IOHandler[IbisConnT, Any]]:
        return [IbisSQLHandler()]

    def native_storage(self) -> IbisStorageConfig:
        return IbisStorageConfig()

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        import ibis

        if self.connection_string:
            self._conn = cast(IbisConnT, ibis.connect(self.connection_string))
        else:
            assert self.backend is not None, "backend must be set if connection_string is None"
            backend_module = getattr(ibis, self.backend)
            self._conn = cast(IbisConnT, backend_module.connect(**self.connection_params))

    def close(self) -> None:
        if self._conn is not None:
            self._conn.disconnect()
        self._conn = None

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
