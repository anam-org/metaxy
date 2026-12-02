"""DuckDB Quack storage handler — reads and writes the tables of a remote DuckDB server through the Quack protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from packaging.version import Version
from pydantic import Field, SecretStr

from metaxy._decorators import public
from metaxy.ext.duckdb.engine import DuckDBHandler, ExtensionSpec
from metaxy.ext.ibis.engine import IbisSQLHandler
from metaxy.metadata_store.storage_config import StorageConfig
from metaxy.metadata_store.table_ref import SQLTableIdentifier
from metaxy.metadata_store.types import AccessMode

if TYPE_CHECKING:
    from metaxy.models.types import FeatureKey


def _sql_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@public
class QuackStorageConfig(StorageConfig):
    """Storage configuration for the tables of a remote DuckDB server, accessed through the [Quack](https://duckdb.org/quack/) protocol.

    The server is attached to the DuckDB connection of the compute engine as the catalog `alias`, so its tables
    are read and written with SQL. If `token` is not set, DuckDB uses a `quack` secret whose scope matches `uri`.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.storage]
        type = "metaxy.ext.duckdb.QuackStorageConfig"
        uri = "quack:metadata.example.com"
        ```
    """

    uri: str = Field(description="URI of the Quack server, for example `quack:localhost:9494`.")
    token: SecretStr | None = Field(default=None, description="Authentication token of the Quack server.")
    alias: str = Field(default="quack", description="DuckDB catalog alias for the attached server.")
    disable_ssl: bool | None = Field(
        default=None,
        description="Connect over plain HTTP. If not set, DuckDB uses HTTP for local servers and HTTPS otherwise.",
    )

    def resolve(self, key: FeatureKey) -> SQLTableIdentifier:
        return SQLTableIdentifier(table_name=key.table_name, database=f"{self.alias}.main")

    def display(self) -> str:
        return self.uri

    def attach_sql(self) -> str:
        """The `ATTACH` statement for the server."""
        options = ["TYPE quack"]
        if self.token is not None:
            options.append(f"TOKEN {_sql_literal(self.token.get_secret_value())}")
        if self.disable_ssl is not None:
            options.append(f"DISABLE_SSL {str(self.disable_ssl).lower()}")
        return f"ATTACH IF NOT EXISTS {_sql_literal(self.uri)} AS {self.alias} ({', '.join(options)})"


@public
class DuckDBQuackHandler(DuckDBHandler, IbisSQLHandler):
    """Storage handler for the tables of a remote DuckDB server, accessed through a DuckDB connection.

    The server of each storage is attached when the engine opens it and stays attached for the lifetime of the
    connection. Requires DuckDB 2 or later.
    """

    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, QuackStorageConfig)

    def required_extensions(self, storage_config: StorageConfig) -> list[ExtensionSpec]:  # noqa: ARG002
        return [ExtensionSpec(name="quack")]

    def on_open(self, conn: Any, mode: AccessMode, storage_config: StorageConfig) -> None:
        import duckdb

        if Version(duckdb.__version__) < Version("2"):
            raise RuntimeError(
                f"Quack storage requires DuckDB 2 or later, got DuckDB {duckdb.__version__}. "
                "DuckDB 1.5 cannot scan several Quack tables in one query."
            )
        super().on_open(conn, mode, storage_config)
        assert isinstance(storage_config, QuackStorageConfig)
        conn.con.execute(storage_config.attach_sql())
