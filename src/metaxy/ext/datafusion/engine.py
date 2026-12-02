"""Apache DataFusion compute engine using Ibis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import narwhals as nw

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisComputeEngine, IbisSQLHandler
from metaxy.ext.ibis.versioning import IbisVersioningEngine
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from datafusion import SessionContext
    from ibis.backends.datafusion import Backend as DataFusionBackend
    from ibis.backends.sql import SQLBackend

    from metaxy.metadata_store.table_ref import SQLTableIdentifier
    from metaxy.metadata_store.types import AccessMode
    from metaxy.models.feature_spec import Partition


class DataFusionVersioningEngine(IbisVersioningEngine):
    """Ibis versioning operations supported by DataFusion."""

    _broadcast_map_keys = True


class DataFusionSQLHandler(IbisSQLHandler):
    """SQL table handler for DataFusion's in-memory tables."""

    _broadcast_map_keys = True

    def create_table(
        self,
        conn: SQLBackend,
        table_id: SQLTableIdentifier,
        obj: Any,
        *,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        import ibis.expr.types

        # Ibis emits nested type casts that the DataFusion SQL parser rejects.
        if isinstance(obj, ibis.expr.types.Table) and any(dtype.is_nested() for dtype in obj.schema().types):
            obj = conn.to_pyarrow(obj)
        super().create_table(conn, table_id, obj, partitions=partitions)

    def delete(self, conn: SQLBackend, table_id: SQLTableIdentifier, filters: Sequence[nw.Expr] | None) -> None:
        raise NotImplementedError(
            "DataFusion does not support hard deletion; use MetadataStore.delete(..., soft=True) instead."
        )


@public
class DataFusionEngine(IbisComputeEngine["DataFusionBackend"]):
    """Compute engine for Apache DataFusion through Ibis.

    DataFusion tables live in its session context. Pass a ``SessionContext`` to
    share registered tables with other DataFusion code.
    """

    _versioning_engine_cls = DataFusionVersioningEngine

    def __init__(
        self,
        context: SessionContext | None = None,
        *,
        handlers: Sequence[IOHandler[DataFusionBackend, Any]] | None = None,
    ) -> None:
        if context is None:
            from datafusion import SessionContext

            context = SessionContext()
        super().__init__(backend="datafusion", connection_params={"config": context}, handlers=handlers)

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        from metaxy.ext.datafusion._ibis import connect

        self._conn = connect(self.connection_params["config"])

    def _create_default_handlers(self) -> list[IOHandler[DataFusionBackend, Any]]:
        return [DataFusionSQLHandler()]

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH64

    def _create_hash_functions(self) -> dict:
        import ibis
        import polars as pl
        import polars_hash
        import pyarrow as pa

        @ibis.udf.scalar.builtin(name="md5")
        def md5(value: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.pyarrow(signature=(("string",), "uint64"), volatility="immutable")
        def metaxy_xxhash64(values: pa.Array) -> pa.Array:
            # Spark's xxhash64 uses seed 42. Reuse Metaxy's seed-zero hash.
            return (
                pl.DataFrame({"value": values})
                .select(polars_hash.col("value").nchash.xxhash64())
                .to_series()
                .to_arrow()
            )

        return {
            HashAlgorithm.MD5: lambda expr: md5(expr.cast("string")),
            HashAlgorithm.XXHASH64: lambda expr: metaxy_xxhash64(expr.cast("string")).cast("string"),
        }
