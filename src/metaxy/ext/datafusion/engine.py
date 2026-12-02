"""Apache DataFusion compute engine."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import narwhals as nw
import pyarrow as pa
from datafusion import SessionContext

from metaxy._decorators import public
from metaxy.ext.datafusion.versioning import DataFusionVersioningEngine, _wrap_native
from metaxy.metadata_store.compute_engine import ComputeEngine
from metaxy.metadata_store.exceptions import HashAlgorithmNotSupportedError, TableNotFoundError
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.metadata_store.types import AccessMode
from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_spec import Partition
from metaxy.models.types import FeatureKey
from metaxy.utils import collect_to_arrow, collect_to_polars
from metaxy.utils._arrow_map import convert_structs_to_maps
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from narwhals.typing import Frame

    from metaxy.models.plan import FeaturePlan
    from metaxy.versioning import VersioningEngine


@public
class DataFusionStorageConfig(StorageConfig):
    """Storage configuration for tables registered in a DataFusion context."""

    database: str | None = None
    table_prefix: str = ""

    def resolve(self, key: FeatureKey) -> SQLTableIdentifier:
        return SQLTableIdentifier(table_name=f"{self.table_prefix}{key.table_name}", database=self.database)

    def display(self) -> str:
        return f"{self.database or 'default'}.{self.table_prefix}*"


def _quote_sql_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_name(table_id: SQLTableIdentifier) -> str:
    return ".".join(_quote_sql_identifier(part) for part in table_id.table_parts())


@public
class DataFusionIOHandler(IOHandler[SessionContext, SQLTableIdentifier]):
    """Read and write registered DataFusion tables."""

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DataFusionStorageConfig)

    def has_table(self, conn: SessionContext, table_id: SQLTableIdentifier) -> bool:
        return conn.table_exist(_table_name(table_id))

    def read(
        self,
        conn: SessionContext,
        table_id: SQLTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_id):
            return None

        frame = _wrap_native(conn.table(_table_name(table_id)))
        if filters:
            frame = frame.filter(*filters)
        if columns is not None:
            frame = frame.select(columns)
        return frame

    def write(
        self,
        conn: SessionContext,
        table_id: SQLTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,  # noqa: ARG002
    ) -> None:
        table_name = _table_name(table_id)
        target_schema = conn.table(table_name).schema() if conn.table_exist(table_name) else None
        if target_schema is None and not auto_create_tables:
            raise TableNotFoundError(
                f"Table '{table_id.qualified_name}' does not exist. "
                "Enable auto_create_tables=True to create it automatically."
            )

        schema = df.collect_schema()
        map_fields = {METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD}
        if target_schema is not None:
            map_fields.update(field.name for field in target_schema if pa.types.is_map(field.type))
        if any(isinstance(schema.get(name), nw.Struct) for name in map_fields):
            arrow_table = convert_structs_to_maps(collect_to_polars(df), list(map_fields)).to_arrow()
        else:
            arrow_table = collect_to_arrow(df)

        if target_schema is None:
            conn.from_arrow(arrow_table, name=table_name)
            return

        # An insert can read from its own target. Materialize the source before acquiring the target's write lock.
        columns = ", ".join(_quote_sql_identifier(name) for name in arrow_table.column_names)
        temporary_name = f"__metaxy_write_{uuid4().hex}"
        conn.from_arrow(arrow_table, name=temporary_name)
        try:
            conn.sql(f"INSERT INTO {table_name} ({columns}) SELECT {columns} FROM {temporary_name}").collect()
        finally:
            conn.deregister_table(temporary_name)

    def drop(self, conn: SessionContext, table_id: SQLTableIdentifier) -> None:
        conn.deregister_table(_table_name(table_id))

    def delete(
        self,
        conn: SessionContext,  # noqa: ARG002
        table_id: SQLTableIdentifier,  # noqa: ARG002
        filters: Sequence[nw.Expr] | None,  # noqa: ARG002
    ) -> None:
        raise NotImplementedError(
            "DataFusion does not support hard deletion; use MetadataStore.delete(..., soft=True) instead."
        )

    def get_store_metadata(self, table_id: SQLTableIdentifier) -> dict[str, Any]:
        return {"table_name": table_id.table_name, **({"database": table_id.database} if table_id.database else {})}


@public
class DataFusionEngine(ComputeEngine[SessionContext]):
    """Compute engine for Apache DataFusion.

    Tables live in the session context. Pass an existing context to share
    registered tables with other DataFusion code.
    """

    _versioning_engine_cls = DataFusionVersioningEngine

    def __init__(
        self,
        context: SessionContext | None = None,
        *,
        handlers: Sequence[IOHandler[SessionContext, Any]] | None = None,
    ) -> None:
        super().__init__(handlers=handlers)
        self._context = context if context is not None else SessionContext()

    @property
    def connection(self) -> SessionContext:
        return self._context

    def native_storage(self) -> DataFusionStorageConfig:
        return DataFusionStorageConfig()

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        pass

    def close(self) -> None:
        pass

    def _create_default_handlers(self) -> list[IOHandler[SessionContext, Any]]:
        return [DataFusionIOHandler()]

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH64

    def validate_hash_algorithm_support(self, algorithm: HashAlgorithm) -> None:
        if algorithm not in (HashAlgorithm.MD5, HashAlgorithm.XXHASH64):
            raise HashAlgorithmNotSupportedError(
                f"Hash algorithm '{algorithm.value}' is not supported by DataFusion. Supported algorithms: md5, xxhash64"
            )

    @contextmanager
    def _create_versioning_engine(self, plan: FeaturePlan) -> Generator[VersioningEngine]:
        yield DataFusionVersioningEngine(plan)

    def display(self) -> str:
        return "DataFusionEngine()"
