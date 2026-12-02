"""DuckDB Delta Lake reader — reads Delta tables with DuckDB's `delta` extension."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import narwhals as nw

from metaxy._decorators import public
from metaxy.ext.delta import DeltaStorageConfig, DeltaTableIdentifier
from metaxy.ext.duckdb.engine import DuckDBHandler, ExtensionSpec
from metaxy.metadata_store.io_handler import IOReader
from metaxy.metadata_store.types import AccessMode

if TYPE_CHECKING:
    from ibis.backends.duckdb import Backend as DuckDBBackend


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _storage_option(options: dict[str, Any], *names: str) -> str | None:
    """The first of `names` in the delta-rs `options`, whose keys are case-insensitive."""
    lowered = {key.lower(): value for key, value in options.items()}
    return next((str(lowered[name]) for name in names if name in lowered), None)


def _is_s3(location: str) -> bool:
    return urlsplit(location).scheme in {"s3", "s3a"}


@public
class DuckDBDeltaReader(
    DuckDBHandler[DeltaStorageConfig], IOReader["DuckDBBackend", DeltaStorageConfig, DeltaTableIdentifier]
):
    """Reads Delta Lake tables with DuckDB's [`delta`](https://duckdb.org/docs/stable/core_extensions/delta) extension.

    DuckDB scans the tables, so versioning computations on them run in DuckDB. The tables can be local or in S3.
    For S3, the reader creates a DuckDB secret for the bucket from the storage options of the storage: the
    `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION` and `AWS_ENDPOINT_URL` options.
    Without credentials, DuckDB uses the AWS credential chain.

    Example:
        ```py
        import metaxy as mx
        from metaxy.ext.delta import DeltaStorageConfig
        from metaxy.ext.duckdb.engine import DuckDBEngine

        store = mx.MetadataStore(
            engine=DuckDBEngine(database=":memory:"),
            fallback_storage=[DeltaStorageConfig(location="s3://prod-bucket/metaxy")],
        )
        ```

    !!! warning "Read only"
        DuckDB cannot create Delta Lake tables, delete their rows or drop them, so a Delta Lake storage can only be
        a fallback storage of a store with the DuckDB engine.
    """

    def required_extensions(self, storage_config: DeltaStorageConfig) -> list[ExtensionSpec]:
        if not _is_s3(storage_config.location):
            return [ExtensionSpec(name="delta")]
        has_keys = _storage_option(storage_config.storage_options, "aws_access_key_id", "access_key_id") is not None
        return [ExtensionSpec(name=name) for name in ["delta", "httpfs", *([] if has_keys else ["aws"])]]

    def on_open(self, conn: DuckDBBackend, mode: AccessMode, storage_config: DeltaStorageConfig) -> None:
        super().on_open(conn, mode, storage_config)
        if _is_s3(storage_config.location):
            conn.con.execute(self.secret_sql(storage_config))

    def secret_sql(self, storage_config: DeltaStorageConfig) -> str:
        """The `CREATE SECRET` statement that gives DuckDB access to the S3 bucket of `storage_config`."""
        options = storage_config.storage_options
        bucket = urlsplit(storage_config.location).netloc
        name = f"metaxy_delta_{hashlib.sha256(storage_config.location.encode()).hexdigest()[:12]}"
        parameters = {
            "KEY_ID": _storage_option(options, "aws_access_key_id", "access_key_id"),
            "SECRET": _storage_option(options, "aws_secret_access_key", "secret_access_key"),
            "SESSION_TOKEN": _storage_option(options, "aws_session_token", "session_token"),
            "REGION": _storage_option(options, "aws_region", "region"),
        }
        endpoint = _storage_option(options, "aws_endpoint_url", "aws_endpoint", "endpoint_url", "endpoint")
        if endpoint is not None:
            url = urlsplit(endpoint)
            parameters |= {"ENDPOINT": url.netloc, "URL_STYLE": "path"}
            clauses = [f"USE_SSL {str(url.scheme == 'https').lower()}"]
        else:
            clauses = []
        if parameters["KEY_ID"] is None:
            clauses.append("PROVIDER credential_chain")
        clauses += [f"{key} {_sql_literal(value)}" for key, value in parameters.items() if value is not None]
        clauses.append(f"SCOPE {_sql_literal(f's3://{bucket}')}")
        return f"CREATE OR REPLACE SECRET {name} (TYPE s3, {', '.join(clauses)})"

    def read(
        self,
        conn: DuckDBBackend,
        table_id: DeltaTableIdentifier,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not self.has_table(conn, table_id):
            return None
        frame = nw.from_native(
            conn.sql(f"SELECT * FROM delta_scan({_sql_literal(str(table_id.uri))})"), eager_only=False
        )
        if not isinstance(frame, nw.LazyFrame):
            raise TypeError(f"Expected a Narwhals LazyFrame from the Ibis table, got {type(frame)}")
        lazy: nw.LazyFrame[Any] = frame
        if filters:
            lazy = lazy.filter(*filters)
        if columns is not None:
            lazy = lazy.select(columns)
        return lazy

    def has_table(self, conn: DuckDBBackend, table_id: DeltaTableIdentifier) -> bool:
        log = _sql_literal(f"{str(table_id.uri).rstrip('/')}/_delta_log/*.json")
        row = conn.con.execute(f"SELECT count(*) FROM glob({log})").fetchone()
        return row is not None and row[0] > 0

    def get_store_metadata(self, table_id: DeltaTableIdentifier) -> dict[str, Any]:
        return {"uri": str(table_id.uri)}
