"""Common fixtures for Dagster integration tests."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import dagster as dg
import metaxy as mx
import metaxy.ext.dagster as mxd
import pytest
from pytest_cases import fixture, parametrize_with_cases

from tests.conftest import require_fixture


class DagsterStoreConfigCases:
    """Store configuration cases for Dagster tests."""

    @pytest.mark.delta
    def case_delta(self, tmp_path: Path) -> mx.StoreConfig:
        """Delta Lake store configuration."""
        return mx.StoreConfig(
            engine={"type": "metaxy.ext.polars.engine.PolarsEngine"},
            storage={
                "type": "metaxy.ext.delta.DeltaStorage",
                "location": str(tmp_path / "delta_store"),
            },
        )

    @pytest.mark.clickhouse
    def case_clickhouse(self, request) -> mx.StoreConfig:
        """ClickHouse store configuration."""
        return mx.StoreConfig(
            engine={
                "type": "metaxy.ext.clickhouse.engine.ClickHouseEngine",
                "connection_string": require_fixture(request, "clickhouse_db"),
            },
        )


@fixture
@parametrize_with_cases("store_config", cases=DagsterStoreConfigCases)
def metaxy_config(store_config: mx.StoreConfig) -> Iterator[mx.MetaxyConfig]:
    """Parametrized metaxy config fixture.

    This fixture is parametrized to run tests with both:
    - Polars engine with Delta Lake storage (file-based)
    - ClickHouse engine (SQL-based, requires clickhouse binary)
    """
    with mx.MetaxyConfig(project="test", stores={"dev": store_config}).use() as config:
        yield config


@pytest.fixture
def resources(metaxy_config: mx.MetaxyConfig) -> dict[str, Any]:
    """Dagster resources using the parametrized store."""
    store = mxd.MetaxyStoreFromConfigResource(name="dev")
    return {
        "store": store,
        "metaxy_io_manager": mxd.MetaxyIOManager(store=store),
    }


@pytest.fixture
def duckdb_in_memory_resources() -> Iterator[dict[str, Any]]:
    """Dagster resources configured with an in-memory DuckDB metadata store."""
    store_config = mx.StoreConfig(engine={"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"})
    with mx.MetaxyConfig(stores={"dev": store_config}).use():
        store = mxd.MetaxyStoreFromConfigResource(name="dev")
        yield {
            "store": store,
            "metaxy_io_manager": mxd.MetaxyIOManager(store=store),
        }


@pytest.fixture(params=["in_memory", "kept_local_file"])
def kept_duckdb_resources(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Dagster resources with a DuckDB store whose connection stays open after the store closes."""
    engine: dict[str, Any] = {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": ":memory:"}
    if request.param == "kept_local_file":
        engine |= {"database": str(tmp_path / "store.duckdb"), "keep_connection_open": True}
    with mx.MetaxyConfig(stores={"dev": mx.StoreConfig(engine=engine, auto_create_tables=True)}).use():
        store = mxd.MetaxyStoreFromConfigResource(name="dev")
        yield {
            "store": store,
            "metaxy_io_manager": mxd.MetaxyIOManager(store=store),
        }


@pytest.fixture
def instance() -> Iterator[dg.DagsterInstance]:
    """Ephemeral Dagster instance for testing."""
    with dg.DagsterInstance.ephemeral() as instance:
        yield instance
