---
title: "Custom Storage"
description: "Compose a metadata store from a compute engine and storages, and plug in your own storage format."
---

# Custom Storage

A [`MetadataStore`][metaxy.MetadataStore] is composed of three kinds of components:

- A **compute engine** ([`ComputeEngine`][metaxy.metadata_store.compute_engine.ComputeEngine]) owns the connection, runs versioning and performs I/O. For example, [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] runs everything in DuckDB, and [`PolarsComputeEngine`][metaxy.ext.polars.engine.PolarsComputeEngine] runs everything in memory with Polars.
- A **storage** ([`StorageConfig`][metaxy.metadata_store.storage_config.StorageConfig]) describes where the metadata lives and in which format, for example [Delta tables under a directory][metaxy.ext.polars.handlers.delta.DeltaStorageConfig] or [SQL tables in a database schema][metaxy.ext.ibis.engine.IbisStorageConfig]. A storage has no behavior: it only translates each feature key into a [`TableRef`][metaxy.metadata_store.table_ref.TableRef].
- An **IO handler** ([`IOHandler`][metaxy.metadata_store.io_handler.IOHandler]) knows how one compute engine reads and writes one kind of storage.

The built-in metadata stores, such as `DeltaMetadataStore`, are shortcuts that compose these components for you.

## Composing a Store

A store has one primary storage and any number of fallback storages. All writes, deletes and drops go to the primary storage. A feature is read from the first storage that has it, starting with the primary storage. If no primary storage is given, the native storage of the engine is used, for example the database that `DuckDBEngine` connects to.

```py
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ibis.engine import IbisStorageConfig
from metaxy.ext.lance import LanceStorageConfig

composed = mx.MetadataStore(
    engine=DuckDBEngine(database="metadata.duckdb"),
    storage=IbisStorageConfig(database="dev", table_prefix="my_"),
    fallback_storage=[LanceStorageConfig(location="s3://my-bucket/prod")],
)
```

The same store can be configured in `metaxy.toml`. Each component is given by its import path in `type`, and the other keys are passed to its constructor:

```toml title="metaxy.toml"
[stores.dev]
type = "metaxy.MetadataStore"

[stores.dev.config.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = "metadata.duckdb"

[stores.dev.config.storage]
type = "metaxy.ext.ibis.engine.IbisStorageConfig"
database = "dev"
table_prefix = "my_"

[[stores.dev.config.fallback_storage]]
type = "metaxy.ext.lance.LanceStorageConfig"
location = "s3://my-bucket/prod"
```

!!! tip "Fallback storages and fallback stores"

    [Fallback stores](./metadata-stores.md#fallback-stores) are separate metadata stores, each with its own engine. Fallback storages share the engine of the store, so data from them stays lazy and can be joined in the engine without being collected first.

The compute engine must have a handler for every storage, or the store fails at construction with [`NoHandlerError`][metaxy.metadata_store.exceptions.NoHandlerError]. For example, the DuckDB engine can read and write SQL tables, DuckLake catalogs and Lance datasets, and the Polars engine can read and write Delta, Iceberg, Lance and LanceDB.

## Writing a Storage and a Handler

To support a new storage format, implement three classes: a `TableRef` that identifies one table, a `StorageConfig` that resolves feature keys into table references, and an `IOHandler` that reads and writes those tables. The example below stores each feature in a Parquet file and uses the Polars compute engine, which has no connection, so the handler receives `None` as `conn`.

```py
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import narwhals as nw
import polars as pl
from narwhals.typing import Frame

from metaxy import Partition
from metaxy.metadata_store import IOHandler, StorageConfig, TableRef
from metaxy.utils import collect_to_polars


@dataclass(frozen=True)
class ParquetFile(TableRef):
    path: Path

    def table_parts(self) -> tuple[str, ...]:
        return (str(self.path),)


class ParquetStorageConfig(StorageConfig):
    directory: str

    def resolve(self, key: mx.FeatureKey) -> ParquetFile:
        return ParquetFile(Path(self.directory) / f"{key.table_name}.parquet")


class ParquetHandler(IOHandler[None, ParquetFile]):
    def can_handle(self, storage_config: StorageConfig) -> bool:
        return isinstance(storage_config, ParquetStorageConfig)

    def read(
        self,
        conn: None,
        table_id: ParquetFile,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not table_id.path.exists():
            return None
        lazy = nw.from_native(pl.scan_parquet(table_id.path))
        if filters:
            lazy = lazy.filter(*filters)
        return lazy if columns is None else lazy.select(columns)

    def write(
        self,
        conn: None,
        table_id: ParquetFile,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        frame = collect_to_polars(df)
        if table_id.path.exists():
            frame = pl.concat([pl.read_parquet(table_id.path), frame], how="diagonal_relaxed")
        table_id.path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(table_id.path)

    def has_feature(self, conn: None, table_id: ParquetFile) -> bool:
        return table_id.path.exists()

    def drop(self, conn: None, table_id: ParquetFile) -> None:
        table_id.path.unlink(missing_ok=True)

    def delete(
        self,
        conn: None,
        table_id: ParquetFile,
        filters: Sequence[nw.Expr] | None,
        *,
        with_feature_history: bool,
    ) -> None:
        if not table_id.path.exists():
            return
        matches = nw.all_horizontal(*filters, ignore_nulls=False).fill_null(False) if filters else nw.lit(True)
        remaining = nw.from_native(pl.read_parquet(table_id.path)).filter(~matches)
        remaining.to_native().write_parquet(table_id.path)
```

Pass the handler to the engine and the storage to the store:

```py
import tempfile

from metaxy.ext.polars.engine import PolarsComputeEngine

parquet_store = mx.MetadataStore(
    engine=PolarsComputeEngine(handlers=[ParquetHandler()]),
    storage=ParquetStorageConfig(directory=tempfile.mkdtemp()),
)

with parquet_store.open("w"):
    parquet_store.write(MyFeature, df)
    assert parquet_store.read(MyFeature).collect().shape[0] == len(df)
```

Handlers passed to the engine are tried before its default handlers, in order, and the first handler whose [`can_handle`][metaxy.metadata_store.io_handler.IOHandler.can_handle] accepts a storage serves it. A custom handler can also take over a built-in storage this way, for example to change how Delta tables are written.

The handler and the storage can be configured in `metaxy.toml` too. Keyword arguments of the handler's constructor are given next to its `type`:

```toml title="metaxy.toml"
[stores.dev]
type = "metaxy.MetadataStore"

[stores.dev.config.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[[stores.dev.config.handlers]]
type = "my_project.storage.ParquetHandler"

[stores.dev.config.storage]
type = "my_project.storage.ParquetStorageConfig"
directory = "/data/metaxy"
```

### Handler Contract

- Settings that describe the data, such as credentials, paths or write options, belong on the storage. The handler receives them through the table reference. A handler holds only state that is shared by all its storages, such as open client connections.
- `write` receives `metaxy_provenance_by_field` and `metaxy_data_version_by_field` as `Map` columns, except in lazy SQL frames, where they can still be `Struct` columns. `read` must return them in the form they were written.
- `auto_create_tables` tells the handler whether it may create a missing table. Formats that create tables on write, such as Delta and Lance, can ignore it.
- `partitions` lists the feature's [`Partition`][metaxy.Partition] objects. A format with native partitioning partitions the tables it creates and fails on transforms it does not support. Other formats ignore `partitions`.
- The engine calls [`on_open`][metaxy.metadata_store.io_handler.IOHandler.on_open] once for each storage after it connects, and [`on_close`][metaxy.metadata_store.io_handler.IOHandler.on_close] before it disconnects. Use them to attach catalogs or to release clients. [`write_scope`][metaxy.metadata_store.io_handler.IOHandler.write_scope] wraps every write, for example in a transaction.

### Extending Built-in Handlers

The built-in handlers are public and can be subclassed:

- [`IbisSQLHandler`][metaxy.ext.ibis.engine.IbisSQLHandler] reads and writes SQL tables through any Ibis engine. Override [`transform_after_read`][metaxy.ext.ibis.engine.IbisSQLHandler.transform_after_read] and [`transform_before_write`][metaxy.ext.ibis.engine.IbisSQLHandler.transform_before_write] to convert column types that a database does not support, and [`is_table_not_found_error`][metaxy.ext.ibis.engine.IbisSQLHandler.is_table_not_found_error] to recognize the "missing table" error of a database.
- [`DuckDBHandler`][metaxy.ext.duckdb.engine.DuckDBHandler] is a mixin for DuckDB handlers that need DuckDB extensions. The extensions it returns from `required_extensions` are loaded when the storage is opened.
- [`DeltaHandler`][metaxy.ext.polars.handlers.delta.DeltaHandler], [`IcebergHandler`][metaxy.ext.polars.handlers.iceberg.IcebergHandler], [`LanceDBHandler`][metaxy.ext.polars.handlers.lancedb.LanceDBHandler], [`DuckDBLanceHandler`][metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler], [`DuckDBDuckLakeHandler`][metaxy.ext.duckdb.handlers.ducklake.DuckDBDuckLakeHandler], [`ClickHouseSQLHandler`][metaxy.ext.clickhouse.handlers.native.ClickHouseSQLHandler] and [`PostgreSQLSQLHandler`][metaxy.ext.postgresql.handlers.native.PostgreSQLSQLHandler] serve the built-in storages.

The [API reference](../../reference/api/metadata-stores/base.md#composition) lists every component.
