"""DuckDB + Quack storage handler tests."""

import socket
from collections.abc import Iterator

import duckdb
import pytest
from metaxy import HashAlgorithm
from metaxy.ext.duckdb import DuckDBQuackHandler, QuackStorageConfig
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.metadata_store import MetadataStore
from packaging.version import Version

from tests.metadata_stores.shared import (
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
)

QUACK_TOKEN = "metaxy-test-token"

requires_duckdb_2 = pytest.mark.skipif(
    Version(duckdb.__version__) < Version("2"), reason="Quack storage requires DuckDB 2"
)


@pytest.fixture
def quack_uri() -> Iterator[str]:
    """URI of a Quack server with an empty in-memory database, served from this process.

    The server loads `hashfuncs`, because queries on Quack tables, including their hash functions, run on the server.
    """
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    uri = f"quack:localhost:{port}"
    server = duckdb.connect()
    server.execute("INSTALL quack")
    server.execute("LOAD quack")
    server.execute("INSTALL hashfuncs FROM community")
    server.execute("LOAD hashfuncs")
    server.execute("CALL quack_serve(?, token := ?)", [uri, QUACK_TOKEN])
    yield uri
    server.execute("CALL quack_stop(?)", [uri])
    server.close()


def test_attach_sql_with_token_and_ssl() -> None:
    storage = QuackStorageConfig(uri="quack:example.com", token="it's-secret", alias="remote", disable_ssl=True)

    assert storage.attach_sql() == (
        "ATTACH IF NOT EXISTS 'quack:example.com' AS remote (TYPE quack, TOKEN 'it''s-secret', DISABLE_SSL true)"
    )


def test_attach_sql_without_token() -> None:
    assert QuackStorageConfig(uri="quack:localhost").attach_sql() == (
        "ATTACH IF NOT EXISTS 'quack:localhost' AS quack (TYPE quack)"
    )


def test_token_is_hidden() -> None:
    storage = QuackStorageConfig(uri="quack:localhost", token="secret-token")

    assert "secret-token" not in repr(storage)
    assert storage.display() == "quack:localhost"


@pytest.mark.skipif(Version(duckdb.__version__) >= Version("2"), reason="tests the error on DuckDB 1")
def test_open_fails_before_duckdb_2() -> None:
    store = MetadataStore(engine=DuckDBEngine(database=":memory:"), storage=QuackStorageConfig(uri="quack:localhost"))

    with pytest.raises(RuntimeError, match="Quack storage requires DuckDB 2"), store.open("w"):
        pass


@requires_duckdb_2
@pytest.mark.ibis
@pytest.mark.native
@pytest.mark.duckdb
@pytest.mark.quack
class TestDuckDBQuack(
    CRUDTests,
    DeletionTests,
    DisplayTests,
    FilterTests,
    ResolveUpdateTests,
    VersioningTests,
    WriteTests,
):
    @pytest.fixture
    def store(self, quack_uri: str) -> MetadataStore:
        return MetadataStore(
            engine=DuckDBEngine(database=":memory:", handlers=[DuckDBQuackHandler()]),
            storage=QuackStorageConfig(uri=quack_uri, token=QUACK_TOKEN),
            hash_algorithm=HashAlgorithm.XXHASH64,
        )
