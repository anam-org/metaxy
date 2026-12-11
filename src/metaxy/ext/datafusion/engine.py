"""Apache DataFusion query engine using Ibis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from metaxy._decorators import public
from metaxy.ext.datafusion.connectors.native import DataFusionTableConnector
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from datafusion import SessionContext
    from ibis.backends.datafusion import Backend as DataFusionBackend

    from metaxy.metadata_store.types import AccessMode


@public
class DataFusionEngine(IbisEngine["DataFusionBackend"]):
    """Query engine for Apache DataFusion through Ibis.

    DataFusion tables live in its session context. Pass a ``SessionContext`` to
    share registered tables with other DataFusion code.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev]
        auto_create_tables = true

        [stores.dev.engine]
        type = "metaxy.ext.datafusion.DataFusionEngine"
        ```
    """

    def __init__(
        self,
        context: SessionContext | None = None,
        *,
        connectors: Sequence[ReadOnlyConnector[DataFusionBackend, Any, Any]] | None = None,
    ) -> None:
        if context is None:
            from datafusion import SessionContext

            context = SessionContext()
        super().__init__(backend="datafusion", connection_params={"config": context}, connectors=connectors)

    def open(self, mode: AccessMode) -> None:  # noqa: ARG002
        from metaxy.ext.datafusion._ibis import connect

        self._conn = connect(self.connection_params["config"])

    def _create_default_connectors(self) -> list[ReadOnlyConnector[DataFusionBackend, Any, Any]]:
        return [DataFusionTableConnector()]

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
