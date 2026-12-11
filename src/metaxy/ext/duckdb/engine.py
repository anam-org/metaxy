"""DuckDB query engine using Ibis."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, TypeVar
from urllib.parse import urlsplit

from duckdb import DuckDBPyConnection  # noqa: TID253
from packaging.version import Version
from pydantic import BaseModel

from metaxy._decorators import public
from metaxy.ext.ibis.connectors.native import IbisTableConnector
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.metadata_store.connector import ReadOnlyConnector
from metaxy.metadata_store.storage import Storage
from metaxy.metadata_store.types import AccessMode
from metaxy.versioning.types import HashAlgorithm

if TYPE_CHECKING:
    from ibis.backends.duckdb import Backend as DuckDBBackend


@public
class ExtensionSpec(BaseModel):
    """DuckDB extension specification accepted by [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine]."""

    name: str
    repository: str = "core"
    """Extension repository: `"core"` for official extensions, `"community"` for community extensions,
    or the name of a third-party repository registered with `repository_url`."""
    repository_url: str | None = None
    """URL of a third-party extension repository. When set, the repository is registered under the
    `repository` name before the extension is installed. This enables DuckDB's `allow_extension_repositories`
    setting for the connection."""
    init_sql: Sequence[str] = ()
    """SQL statements to execute immediately after loading the extension."""


def _hashfuncs_extension() -> ExtensionSpec:
    """Return the `hashfuncs` extension spec for the installed DuckDB version.

    From DuckDB 2.0, `hashfuncs` is distributed from the Query.Farm repository instead of the community repository.
    """
    import duckdb

    if Version(duckdb.__version__).major >= 2:
        return ExtensionSpec(
            name="hashfuncs", repository="query_farm", repository_url="https://duckdb-extensions.query.farm"
        )
    return ExtensionSpec(name="hashfuncs", repository="community")


def load_extensions(conn: DuckDBPyConnection, extensions: Iterable[ExtensionSpec]) -> None:
    """Install and load `extensions` on `conn`."""
    for ext in extensions:
        if ext.repository_url is None:
            conn.install_extension(ext.name, repository=ext.repository)
            conn.load_extension(ext.name)
        else:
            conn.execute("SET allow_extension_repositories = 'allowed'")
            conn.execute(
                f"CREATE EXTENSION REPOSITORY IF NOT EXISTS {ext.repository} WITH PREFIX '{ext.repository_url}'"
            )
            conn.execute(f"INSTALL {ext.name} FROM {ext.repository}")
            conn.execute(f"LOAD {ext.name} FROM {ext.repository}")
        for sql in ext.init_sql:
            conn.execute(sql)


def _is_local_file(database: str) -> bool:
    if database in {"", ":memory:"}:
        return False
    scheme = urlsplit(database).scheme
    return scheme == "" or (len(scheme) == 1 and bool(Path(database).drive))


DuckDBStorageT = TypeVar("DuckDBStorageT", bound=Storage, contravariant=True)


@public
class DuckDBConnector(Generic[DuckDBStorageT]):
    """Mixin for DuckDB connectors that declare the DuckDB extensions they need.

    The extensions are loaded when the engine opens a storage that the connector serves. Put the mixin before
    [`Connector`][metaxy.metadata_store.connector.Connector] (or a connector class) in the bases, with the same
    storage type, and call `super().on_open(...)` when overriding `on_open`.
    """

    def required_extensions(self, storage: DuckDBStorageT) -> list[ExtensionSpec]:  # noqa: ARG002
        """The DuckDB extensions needed to read and write `storage`."""
        return []

    def on_open(self, conn: DuckDBBackend, mode: AccessMode, storage: DuckDBStorageT) -> None:  # noqa: ARG002
        load_extensions(conn.con, self.required_extensions(storage))


def _normalise_extensions(
    extensions: Iterable[str | ExtensionSpec],
) -> list[ExtensionSpec]:
    """Coerce extension inputs into ExtensionSpec instances."""
    normalised: list[ExtensionSpec] = []
    for ext in extensions:
        if isinstance(ext, str):
            normalised.append(ExtensionSpec(name=ext))
        elif isinstance(ext, ExtensionSpec):
            normalised.append(ext)
        else:
            raise TypeError(f"DuckDB extensions must be strings or ExtensionSpec instances, got {type(ext).__name__}.")
    return normalised


@public
class DuckDBEngine(IbisEngine["DuckDBBackend"]):
    """Query engine for DuckDB backends using Ibis.

    Example:
        ```toml title="metaxy.toml"
        [stores.dev.engine]
        type = "metaxy.ext.duckdb.engine.DuckDBEngine"
        database = "metadata.db"
        extensions = ["spatial"]

        [stores.dev.engine.config]
        threads = "4"
        ```

    Args:
        database: Database path: `:memory:`, a file path, or a remote database such as `md:my_database`.
        config: [DuckDB configuration settings](https://duckdb.org/docs/stable/configuration/overview),
            for example `{"threads": "4"}`.
        extensions: DuckDB extensions to install and load on open. A string names an extension
            from the `core` repository.
        connectors: Extra connectors, tried before the default ones.
        keep_connection_open: Whether the DuckDB connection stays open after the store closes.
            A kept connection is opened read-write once and reused by every session of the store, so lazy frames
            read from the store can still be collected after it closes, and an in-memory database keeps its data.
            Defaults to `True` for in-memory and remote databases such as MotherDuck. A local database file is
            closed with the store by default, which releases its file lock for other processes.
    """

    def __init__(
        self,
        database: str | Path,
        *,
        config: dict[str, str] | None = None,
        extensions: Sequence[str | ExtensionSpec] | None = None,
        connectors: Sequence[ReadOnlyConnector[DuckDBBackend, Any, Any]] | None = None,
        keep_connection_open: bool | None = None,
    ) -> None:
        self.database = str(database)
        self.keep_connection_open = (
            not _is_local_file(self.database) if keep_connection_open is None else keep_connection_open
        )
        self.extensions: list[ExtensionSpec] = _normalise_extensions(extensions or [])

        if "hashfuncs" not in {ext.name for ext in self.extensions}:
            self.extensions.append(_hashfuncs_extension())

        connection_params: dict[str, Any] = {"database": self.database}
        if config:
            connection_params.update(config)

        super().__init__(
            backend="duckdb",
            connection_params=connection_params,
            connectors=connectors,
        )

    def open(self, mode: AccessMode) -> None:
        if self.keep_connection_open and self._conn is not None:
            return
        # Concurrent readers of a local database file share its lock only through read-only connections.
        if (
            mode == "r"
            and not self.keep_connection_open
            and _is_local_file(self.database)
            and Path(self.database).exists()
        ):
            self.connection_params["read_only"] = True
        else:
            self.connection_params.pop("read_only", None)

        super().open(mode)
        self._load_extensions()

    def close(self) -> None:
        if not self.keep_connection_open:
            super().close()

    def __getstate__(self) -> dict[str, Any]:
        # A kept connection belongs to this process.
        return {**self.__dict__, "_conn": None}

    def _create_default_connectors(self) -> list[ReadOnlyConnector[DuckDBBackend, Any, Any]]:
        from metaxy.ext.duckdb.connectors.delta import DuckDBDeltaReadOnlyConnector
        from metaxy.ext.duckdb.connectors.ducklake import DuckDBDuckLakeConnector
        from metaxy.ext.duckdb.connectors.lance import DuckDBLanceConnector

        return [
            DuckDBDuckLakeConnector(),
            IbisTableConnector(),
            DuckDBLanceConnector(),
            DuckDBDeltaReadOnlyConnector(),
        ]

    def _create_hash_functions(self) -> dict:
        import ibis

        hash_functions = {}

        @ibis.udf.scalar.builtin
        def MD5(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]  # noqa: N802
            ...

        @ibis.udf.scalar.builtin
        def HEX(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]  # noqa: N802
            ...

        @ibis.udf.scalar.builtin
        def LOWER(x: str) -> str:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]  # noqa: N802
            ...

        def md5_hash(col_expr):  # noqa: ANN001, ANN202
            return LOWER(MD5(col_expr.cast(str)))

        hash_functions[HashAlgorithm.MD5] = md5_hash

        if "hashfuncs" in {ext.name for ext in self.extensions}:

            @ibis.udf.scalar.builtin
            def xxh3_64(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
                ...

            @ibis.udf.scalar.builtin
            def xxh32(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
                ...

            @ibis.udf.scalar.builtin
            def xxh64(x: str) -> int:  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
                ...

            def xxh3_64_hash(col_expr):  # noqa: ANN001, ANN202
                return xxh3_64(col_expr.cast(str)).cast(str)

            def xxhash32_hash(col_expr):  # noqa: ANN001, ANN202
                return xxh32(col_expr.cast(str)).cast(str)

            def xxhash64_hash(col_expr):  # noqa: ANN001, ANN202
                return xxh64(col_expr.cast(str)).cast(str)

            hash_functions[HashAlgorithm.XXH3_64] = xxh3_64_hash
            hash_functions[HashAlgorithm.XXHASH32] = xxhash32_hash
            hash_functions[HashAlgorithm.XXHASH64] = xxhash64_hash

        return hash_functions

    def get_default_hash_algorithm(self) -> HashAlgorithm:
        return HashAlgorithm.XXHASH32

    def _duckdb_raw_connection(self) -> DuckDBPyConnection:
        if self._conn is None:
            raise RuntimeError("DuckDB connection is not open.")

        candidate = self._conn.con

        if not isinstance(candidate, DuckDBPyConnection):
            raise TypeError(f"Expected DuckDB backend 'con' to be DuckDBPyConnection, got {type(candidate).__name__}")

        return candidate

    def _load_extensions(self) -> None:
        load_extensions(self._duckdb_raw_connection(), self.extensions)

    @property
    def sqlalchemy_url(self) -> str:
        return f"duckdb:///{self.database}"

    def display(self) -> str:
        from metaxy.metadata_store.utils import sanitize_uri

        return f"DuckDBEngine(database={sanitize_uri(self.database)})"
