"""ClickHouse Delta Lake handler — reads and appends to Delta tables in S3 with ClickHouse's `deltaLake` table function."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import narwhals as nw
from narwhals.typing import Frame

from metaxy._decorators import public
from metaxy.ext.ibis.engine import IbisSQLHandler
from metaxy.ext.polars.handlers.delta import DeltaHandler, DeltaStorageConfig, DeltaTableIdentifier
from metaxy.metadata_store.io_handler import IOHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.types import AccessMode
from metaxy.models.constants import METAXY_DATA_VERSION_BY_FIELD, METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_spec import Partition

if TYPE_CHECKING:
    import ibis
    from ibis.backends.clickhouse import Backend as ClickHouseBackend

# The first ClickHouse version with the `allow_delta_lake_writes` setting.
_MIN_CLICKHOUSE_VERSION = (26, 7)


def _sql_literal(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _storage_option(options: dict[str, Any], *names: str) -> str | None:
    """The first of `names` in the delta-rs `options`, whose keys are case-insensitive."""
    lowered = {key.lower(): value for key, value in options.items()}
    return next((str(lowered[name]) for name in names if name in lowered), None)


@public
class ClickHouseDeltaHandler(IOHandler["ClickHouseBackend", DeltaTableIdentifier]):
    """Reads and writes Delta Lake tables in S3 through a ClickHouse connection.

    ClickHouse reads the tables with its `deltaLake` table function, so versioning runs in ClickHouse, and appends
    the results of ClickHouse queries to them. Tables are created, written from local frames, and deleted from with
    delta-rs, because ClickHouse cannot create Delta tables on insert or delete their rows.
    Requires ClickHouse 26.7 or later, and the `delta` extras.

    Args:
        endpoint_url: S3 endpoint as the ClickHouse server reaches it, for example `http://minio:9000`.
            If not set, the `AWS_ENDPOINT_URL` storage option is used, and without it the AWS S3 endpoint.
    """

    def __init__(self, *, endpoint_url: str | None = None) -> None:
        self.endpoint_url = endpoint_url
        self._delta = DeltaHandler()

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, DeltaStorageConfig)

    def on_open(self, conn: ClickHouseBackend, mode: AccessMode, storage_config: StorageConfig) -> None:  # noqa: ARG002
        assert isinstance(storage_config, DeltaStorageConfig)
        if urlsplit(storage_config.location).scheme not in {"s3", "s3a"}:
            raise ValueError(
                f"ClickHouse can only read Delta Lake tables in S3, got location {storage_config.display()!r}."
            )
        version = tuple(int(part) for part in str(conn.version).split(".")[:2])
        if version < _MIN_CLICKHOUSE_VERSION:
            raise RuntimeError(f"Delta Lake storage requires ClickHouse 26.7 or later, got ClickHouse {conn.version}.")

    def table_function(self, table_id: DeltaTableIdentifier) -> str:
        """The `deltaLake` table function call that reads and writes `table_id`."""
        options = table_id.storage_options
        location = urlsplit(str(table_id.uri))
        endpoint = self.endpoint_url or _storage_option(options, "aws_endpoint_url", "aws_endpoint", "endpoint_url")
        url = (
            f"{endpoint.rstrip('/')}/{location.netloc}{location.path}/"
            if endpoint
            else f"https://{location.netloc}.s3.amazonaws.com{location.path}/"
        )
        args = [_sql_literal(url)]
        key_id = _storage_option(options, "aws_access_key_id", "access_key_id")
        secret = _storage_option(options, "aws_secret_access_key", "secret_access_key")
        if key_id is not None and secret is not None:
            args += [_sql_literal(key_id), _sql_literal(secret)]
        return f"deltaLake({', '.join(args)})"

    def read(
        self,
        conn: ClickHouseBackend,
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_id):
            return None
        import ibis.expr.datatypes as dt
        import pyarrow as pa

        table = conn.sql(f"SELECT * FROM {self.table_function(table_id)}")
        # ClickHouse reads Delta `timestamp` columns, which are in UTC, without their time zone.
        delta_schema = self._delta._open_table(table_id, without_files=True).schema().to_arrow()
        utc_columns = [
            field.name
            for field in pa.schema(delta_schema)
            if pa.types.is_timestamp(field.type) and field.type.tz is not None and field.name in table.columns
        ]
        if utc_columns:
            table = table.mutate(
                **{column: table[column].cast(dt.Timestamp(timezone="UTC", scale=6)) for column in utc_columns}
            )
        frame = nw.from_native(table, eager_only=False)
        if not isinstance(frame, nw.LazyFrame):
            raise TypeError(f"Expected a Narwhals LazyFrame from the Ibis table, got {type(frame)}")
        lazy: nw.LazyFrame[Any] = frame
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def write(
        self,
        conn: ClickHouseBackend,
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        """Append `df` to the table, in ClickHouse if `df` is a ClickHouse query whose columns the table has."""
        if df.implementation != nw.Implementation.IBIS:
            self._delta.write(None, table_id, df, auto_create_tables=auto_create_tables, partitions=partitions)
            return
        df = IbisSQLHandler._handle_ibis_map_columns(df, {METAXY_PROVENANCE_BY_FIELD, METAXY_DATA_VERSION_BY_FIELD}, {})
        expr = cast("ibis.Table", df.to_native())
        if not self.has_table(conn, table_id):
            self._create_table(table_id, expr, partitions)
        table_columns = set(conn.sql(f"SELECT * FROM {self.table_function(table_id)}").columns)
        if not set(expr.columns) <= table_columns:
            # New columns are added to the table schema by delta-rs.
            self._delta.write(None, table_id, df, auto_create_tables=auto_create_tables, partitions=partitions)
            return
        columns = ", ".join(f"`{column}`" for column in expr.columns)
        conn.raw_sql(
            f"INSERT INTO TABLE FUNCTION {self.table_function(table_id)} ({columns}) "
            f"SETTINGS allow_delta_lake_writes = 1 {conn.compile(expr)}"
        )

    def _create_table(
        self, table_id: DeltaTableIdentifier, expr: ibis.Table, partitions: Sequence[Partition] | None
    ) -> None:
        """Create an empty Delta table with the schema of `expr`."""
        import deltalake

        if partitions and (transformed := [p.name for p in partitions if p.transform != "identity"]):
            raise ValueError(f"Delta Lake tables support only identity partitions, got transforms for {transformed}.")
        deltalake.write_deltalake(
            str(table_id.uri),
            expr.schema().to_pyarrow().empty_table(),
            mode="append",
            storage_options=table_id.storage_options or None,
            partition_by=[p.column for p in partitions] if partitions else None,
        )

    def has_table(self, conn: ClickHouseBackend, table_id: DeltaTableIdentifier) -> bool:  # noqa: ARG002
        return self._delta.has_table(None, table_id)

    def drop(self, conn: ClickHouseBackend, table_id: DeltaTableIdentifier) -> None:  # noqa: ARG002
        self._delta.drop(None, table_id)

    def delete(
        self,
        conn: ClickHouseBackend,  # noqa: ARG002
        table_id: DeltaTableIdentifier,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        self._delta.delete(None, table_id, filters)

    def get_store_metadata(self, table_id: DeltaTableIdentifier) -> dict[str, Any]:
        return self._delta.get_store_metadata(table_id)
