"""ClickHouse query engine using Ibis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import narwhals as nw
from narwhals.typing import FrameT

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.ext.ibis.versioning import IbisVersioningEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.metadata_store.types import AccessMode
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    import ibis
    import ibis.expr.types
    from ibis.backends.clickhouse import Backend as ClickHouseBackend


class ClickHouseVersioningEngine(IbisVersioningEngine):
    """Versioning engine for ClickHouse backend.

    Overrides concat_strings_by_group because ClickHouse does not support an
    ordered `group_concat`. It sorts a `groupArray` of tuples instead.
    """

    def concat_strings_over_groups(
        self,
        df: FrameT,
        source_column: str,
        target_column: str,
        group_by_columns: list[str],
        order_by_columns: list[str],
        separator: str = "|",
    ) -> FrameT:
        """Concatenate string values within groups using ClickHouse window functions.

        Uses collect() (groupArray) + arrayStringConcat instead of group_concat().over()
        which generates invalid SQL for ClickHouse.
        """
        import ibis
        import ibis.expr.types

        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())

        @ibis.udf.scalar.builtin
        def arrayStringConcat(arr: list[str], sep: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            """ClickHouse arrayStringConcat() function."""
            ...

        effective_order_by = order_by_columns if order_by_columns else group_by_columns
        window = ibis.window(
            group_by=group_by_columns,
            order_by=[ibis_table[col] for col in effective_order_by],
        )

        arr_expr = ibis_table[source_column].cast("string").collect().over(window)
        concat_expr = arrayStringConcat(arr_expr, separator)

        ibis_table = ibis_table.mutate(**{target_column: concat_expr})

        return cast(FrameT, nw.from_native(ibis_table))

    def concat_strings_by_group(
        self,
        df: FrameT,
        columns: Mapping[str, str],
        group_by_columns: list[str],
        order_by_columns: list[str],
        separator: str = "|",
    ) -> FrameT:
        """Reduce to one row per group and concatenate string values in sorted order."""
        import ibis
        import ibis.expr.types

        assert df.implementation == nw.Implementation.IBIS, "Only Ibis DataFrames are accepted"
        ibis_table: ibis.expr.types.Table = cast(ibis.expr.types.Table, df.to_native())

        # One sorted array per group holds all source columns. Tuples sort lexicographically:
        # order columns first, then the values as tiebreaker. arraySort puts NULL members last,
        # like the other engines. arrayStringConcat skips NULL values, like group_concat.
        members = {f"__o{i}": ibis_table[col] for i, col in enumerate(order_by_columns)}
        members.update({f"__v{i}": ibis_table[source].cast("string") for i, source in enumerate(columns)})
        sorted_members = ibis.struct(members).collect().sort()
        result = ibis_table.group_by(group_by_columns).aggregate(
            **{
                target: sorted_members.map(lambda m, i=i: m[f"__v{i}"]).join(separator)
                for i, target in enumerate(columns.values())
            }
        )
        return cast(FrameT, nw.from_native(result))


@public
class ClickHouseEngine(IbisEngine["ClickHouseBackend"]):
    """Query engine for ClickHouse backends using Ibis.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.clickhouse.engine.ClickHouseEngine"
        connection_string = "clickhouse://localhost:8443/default"
        ```

    Args:
        connection_string: ClickHouse connection string, for example `clickhouse://localhost:8443/default`.
        connection_params: Ibis connection parameters, used if `connection_string` is not set.
        connectors: Extra connectors, tried before the default ones.
        keep_connection_open: Whether the connection stays open after the store closes. See
            [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine].
    """

    _versioning_engine_cls = ClickHouseVersioningEngine

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        connection_params: dict[str, Any] | None = None,
        connectors: Sequence[ReadOnlyConnector[ClickHouseBackend, Any, Any]] | None = None,
        keep_connection_open: bool = False,
    ) -> None:
        if connection_string is None and connection_params is None:
            raise ValueError(
                "Must provide either connection_string or connection_params. "
                "Example: connection_string='clickhouse://localhost:8443/default'"
            )

        super().__init__(
            connection_string=connection_string,
            backend="clickhouse" if connection_string is None else None,
            connection_params=connection_params,
            connectors=connectors,
            keep_connection_open=keep_connection_open,
        )

    def _create_default_connectors(self) -> list[ReadOnlyConnector[ClickHouseBackend, Any, Any]]:
        from metaxy.ext.clickhouse.connectors.delta import ClickHouseDeltaConnector
        from metaxy.ext.clickhouse.connectors.native import ClickHouseTableConnector

        return [ClickHouseTableConnector(), ClickHouseDeltaConnector()]

    def open(self, mode: AccessMode) -> None:
        super().open(mode)
        # Unmatched LEFT JOIN rows must produce NULLs (not type defaults) for the native
        # versioning engine to agree with the Polars engine on optional dependencies.
        self.connection.con.set_client_setting("join_use_nulls", 1)

    def _create_hash_functions(self) -> dict:
        import ibis

        hash_functions = {}

        @ibis.udf.scalar.builtin
        def MD5(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def HEX(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def lower(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        def md5_hash(col_expr):  # noqa: ANN001, ANN202
            return lower(HEX(MD5(col_expr.cast(str))))

        hash_functions[HashAlgorithm.MD5] = md5_hash

        @ibis.udf.scalar.builtin
        def xxh3(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def xxHash32(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def xxHash64(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        @ibis.udf.scalar.builtin
        def toString(x: int) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
            ...

        def xxh3_64_hash(col_expr):  # noqa: ANN001, ANN202
            return toString(xxh3(col_expr))

        def xxhash32_hash(col_expr):  # noqa: ANN001, ANN202
            return toString(xxHash32(col_expr))

        def xxhash64_hash(col_expr):  # noqa: ANN001, ANN202
            return toString(xxHash64(col_expr))

        hash_functions[HashAlgorithm.XXH3_64] = xxh3_64_hash
        hash_functions[HashAlgorithm.XXHASH32] = xxhash32_hash
        hash_functions[HashAlgorithm.XXHASH64] = xxhash64_hash

        return hash_functions

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH32

    @property
    def sqlalchemy_url(self) -> str:
        from sqlalchemy.engine.url import make_url

        base_url = super().sqlalchemy_url
        url = make_url(base_url)

        is_secure = url.port == 8443 or (url.query and url.query.get("secure") == "True")

        if url.port == 8443:
            native_port = 9440
        elif url.port == 8123:
            native_port = 9000
        else:
            native_port = 9440 if is_secure else 9000

        url = url.set(
            drivername="clickhouse+native",
            port=native_port,
        )

        if is_secure:
            new_query = {k: v for k, v in (url.query or {}).items() if k != "protocol"}
            new_query["secure"] = "True"
            url = url.set(query=new_query)

        return url.render_as_string(hide_password=False)
