"""Tests for configuring a composed `MetadataStore` from Metaxy config."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from metaxy.config import InvalidConfigError, MetaxyConfig, StoreConfig
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.polars.engine import PolarsComputeEngine
from metaxy.ext.polars.handlers.delta import DeltaHandler, DeltaStorageConfig, DeltaTableIdentifier
from metaxy.metadata_store import MetadataStore
from metaxy.metadata_store.exceptions import TableNotFoundError
from metaxy.models.constants import METAXY_PROVENANCE_BY_FIELD
from metaxy.models.feature_spec import Partition
from metaxy.utils import collect_to_polars
from narwhals.typing import Frame

DELTA_STORAGE = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"


class RecordingDeltaHandler(DeltaHandler):
    """A user-defined handler, configured by import path."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.written: list[str] = []

    def write(
        self,
        conn: None,
        table_id: DeltaTableIdentifier,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        self.written.append(str(table_id.uri))
        super().write(conn, table_id, df, auto_create_tables=auto_create_tables, partitions=partitions)


POLARS_ENGINE = "metaxy.ext.polars.engine.PolarsComputeEngine"


@pytest.fixture
def make_config() -> Callable[..., MetaxyConfig]:
    def make(**stores: dict[str, Any]) -> MetaxyConfig:
        return MetaxyConfig(
            stores={name: StoreConfig(type="metaxy.MetadataStore", config=config) for name, config in stores.items()}
        )

    return make


@pytest.fixture
def upstream(test_features: dict[str, Any]) -> Any:
    return test_features["UpstreamFeatureA"]


@pytest.mark.delta
@pytest.mark.polars
@pytest.mark.usefixtures("test_graph")
def test_store_is_built_from_engine_and_storages(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any
) -> None:
    prod, dev = str(tmp_path / "prod"), str(tmp_path / "dev")
    config = make_config(
        prod={"engine": {"type": POLARS_ENGINE}, "storage": {"type": DELTA_STORAGE, "location": prod}},
        dev={
            "engine": {"type": POLARS_ENGINE},
            "storage": {"type": DELTA_STORAGE, "location": dev, "layout": "flat"},
            "fallback_storage": [{"type": DELTA_STORAGE, "location": prod}],
        },
    )

    with config.get_store("prod").open("w") as prod_store:
        prod_store.write(
            upstream, pl.DataFrame({"sample_uid": [1], METAXY_PROVENANCE_BY_FIELD: [{"frames": "h", "audio": "h"}]})
        )

    dev_store = config.get_store("dev")
    assert isinstance(dev_store.engine, PolarsComputeEngine)
    assert dev_store.storage == DeltaStorageConfig(location=dev, layout="flat")
    assert dev_store._fallback_storage == (DeltaStorageConfig(location=prod),)
    with dev_store:
        assert collect_to_polars(dev_store.read(upstream))["sample_uid"].to_list() == [1]


@pytest.mark.duckdb
def test_storage_defaults_to_engine_native_storage(make_config: Callable[..., MetaxyConfig], tmp_path: Path) -> None:
    database = str(tmp_path / "metadata.duckdb")
    config = make_config(dev={"engine": {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": database}})

    store = config.get_store("dev")

    assert isinstance(store, MetadataStore)
    assert isinstance(store.engine, DuckDBEngine)
    assert store.storage == IbisStorageConfig()


@pytest.mark.parametrize(
    ("store_config", "message"),
    [
        pytest.param({"engine": {"type": DELTA_STORAGE, "location": "x"}}, "must build a ComputeEngine", id="engine"),
        pytest.param(
            {"engine": {"type": POLARS_ENGINE}, "storage": {"type": POLARS_ENGINE}},
            "must build a StorageConfig",
            id="storage",
        ),
    ],
)
def test_components_of_the_wrong_kind_are_rejected(
    make_config: Callable[..., MetaxyConfig], store_config: dict[str, Any], message: str
) -> None:
    with pytest.raises(InvalidConfigError, match=message):
        make_config(dev=store_config).get_store("dev")


@pytest.fixture
def upstream_df() -> pl.DataFrame:
    return pl.DataFrame({"sample_uid": [1], METAXY_PROVENANCE_BY_FIELD: [{"frames": "h", "audio": "h"}]})


def _roundtrip(store: MetadataStore, feature: Any, df: pl.DataFrame) -> list[int]:
    with store.open("w"):
        store.write(feature, df)
        return collect_to_polars(store.read(feature))["sample_uid"].to_list()


@pytest.mark.duckdb
@pytest.mark.usefixtures("test_graph")
@pytest.mark.parametrize("auto_create_tables", [True, False])
def test_auto_create_tables_reaches_sql_engines(
    make_config: Callable[..., MetaxyConfig],
    tmp_path: Path,
    upstream: Any,
    upstream_df: pl.DataFrame,
    auto_create_tables: bool,
) -> None:
    config = make_config(
        dev={
            "engine": {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "m.duckdb")},
            "auto_create_tables": auto_create_tables,
        }
    )
    store = config.get_store("dev")

    if auto_create_tables:
        assert _roundtrip(store, upstream, upstream_df) == [1]
    else:
        with pytest.raises(TableNotFoundError):
            _roundtrip(store, upstream, upstream_df)


@pytest.mark.duckdb
@pytest.mark.ducklake
@pytest.mark.usefixtures("test_graph")
def test_ducklake_storage(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any, upstream_df: pl.DataFrame
) -> None:
    config = make_config(
        dev={
            "engine": {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "m.duckdb")},
            "storage": {
                "type": "metaxy.ext.duckdb.DuckLakeStorageConfig",
                "ducklake": {
                    "catalog": {"type": "duckdb", "uri": str(tmp_path / "catalog.duckdb")},
                    "storage": {"type": "local", "path": str(tmp_path / "data")},
                },
            },
            "auto_create_tables": True,
        }
    )

    assert _roundtrip(config.get_store("dev"), upstream, upstream_df) == [1]
    assert (tmp_path / "data").exists()


@pytest.mark.lancedb
@pytest.mark.polars
@pytest.mark.usefixtures("test_graph")
def test_lance_storage_on_polars_engine(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any, upstream_df: pl.DataFrame
) -> None:
    config = make_config(
        dev={
            "engine": {"type": POLARS_ENGINE},
            "storage": {"type": "metaxy.ext.lance.LanceStorageConfig", "location": str(tmp_path)},
        }
    )

    assert _roundtrip(config.get_store("dev"), upstream, upstream_df) == [1]


@pytest.mark.delta
@pytest.mark.polars
@pytest.mark.usefixtures("test_graph")
def test_delta_write_options(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any, upstream_df: pl.DataFrame
) -> None:
    config = make_config(
        dev={
            "engine": {"type": POLARS_ENGINE},
            "storage": {
                "type": DELTA_STORAGE,
                "location": str(tmp_path),
                "write_options": {"configuration": {"delta.appendOnly": "true"}},
            },
        }
    )
    store = config.get_store("dev")
    _roundtrip(store, upstream, upstream_df)

    import deltalake

    table_ref = store._write_storage().resolve(upstream.spec.key)
    assert isinstance(table_ref, DeltaTableIdentifier)
    assert deltalake.DeltaTable(str(table_ref.uri)).metadata().configuration == {"delta.appendOnly": "true"}


def test_delta_storage_resolves_local_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert DeltaStorageConfig(location="file://relative").location == str(tmp_path / "relative")
    assert DeltaStorageConfig(location="s3://bucket/prefix/").location == "s3://bucket/prefix"


@pytest.mark.delta
@pytest.mark.polars
@pytest.mark.usefixtures("test_graph")
def test_custom_handlers_take_priority_over_defaults(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any, upstream_df: pl.DataFrame
) -> None:
    config = make_config(
        dev={
            "engine": {"type": POLARS_ENGINE},
            "handlers": [{"type": f"{__name__}.RecordingDeltaHandler", "label": "custom"}],
            "storage": {"type": DELTA_STORAGE, "location": str(tmp_path)},
        }
    )
    store = config.get_store("dev")

    assert _roundtrip(store, upstream, upstream_df) == [1]
    handler = store.engine.get_handler(store._write_storage())
    assert isinstance(handler, RecordingDeltaHandler)
    assert handler.label == "custom"
    assert handler.written == [str(store._write_storage().resolve(upstream.spec.key).table_parts()[0])]


def test_handlers_of_the_wrong_kind_are_rejected(make_config: Callable[..., MetaxyConfig]) -> None:
    config = make_config(dev={"engine": {"type": POLARS_ENGINE}, "handlers": [{"type": POLARS_ENGINE}]})

    with pytest.raises(InvalidConfigError, match="must build IOHandlers"):
        config.get_store("dev")


@pytest.mark.duckdb
@pytest.mark.ducklake
@pytest.mark.usefixtures("test_graph")
def test_ducklake_fallback_next_to_native_tables(
    make_config: Callable[..., MetaxyConfig], tmp_path: Path, upstream: Any, upstream_df: pl.DataFrame
) -> None:
    ducklake = {
        "type": "metaxy.ext.duckdb.DuckLakeStorageConfig",
        "ducklake": {
            "catalog": {"type": "duckdb", "uri": str(tmp_path / "catalog.duckdb")},
            "storage": {"type": "local", "path": str(tmp_path / "data")},
        },
    }
    duckdb_engine = {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "dev.duckdb")}
    config = make_config(
        prod={"engine": duckdb_engine, "storage": ducklake, "auto_create_tables": True},
        dev={"engine": duckdb_engine, "fallback_storage": [ducklake], "auto_create_tables": True},
    )
    assert _roundtrip(config.get_store("prod"), upstream, upstream_df) == [1]

    dev_store = config.get_store("dev")
    key = upstream.spec.key
    with dev_store.open("w"):
        assert collect_to_polars(dev_store.read(upstream))["sample_uid"].to_list() == [1]
        assert not dev_store.engine.has_feature(key, dev_store._write_storage())
        dev_store.write(upstream, upstream_df.with_columns(sample_uid=pl.lit(2)))
        assert dev_store.engine.has_feature(key, dev_store._write_storage())
        assert collect_to_polars(dev_store.read(upstream))["sample_uid"].to_list() == [2]


@pytest.mark.duckdb
def test_lancedb_storage_needs_the_lancedb_client(make_config: Callable[..., MetaxyConfig], tmp_path: Path) -> None:
    config = make_config(
        dev={
            "engine": {"type": "metaxy.ext.duckdb.engine.DuckDBEngine", "database": str(tmp_path / "m.duckdb")},
            "storage": {"type": "metaxy.ext.lancedb.LanceDBStorageConfig", "location": "db://my-database"},
        }
    )

    with pytest.raises(InvalidConfigError, match="No handler registered for LanceDBStorageConfig"):
        config.get_store("dev")
