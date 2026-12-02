---
title: "Implementing a Custom Metadata Store"
description: "Add support for a new storage format with an IO handler, or for a new system with a compute engine."
---

# Implementing a Custom Metadata Store

A metadata store pairs a compute engine with [external storage](../guide/concepts/external-storage.md). To support a system that Metaxy does not support yet, implement only the part that is missing:

- If an existing compute engine can process the data, implement a storage and an IO handler. For example, the Polars engine can process any format that Polars can read.
- If the system must run the computations itself, for example a database that Metaxy does not support, also implement a compute engine.

## Adding a Storage Format

Implement three classes: a `TableRef` that identifies one table, a `StorageConfig` that resolves feature keys into table references, and an `IOHandler` that reads and writes those tables. The example below stores each feature in a Parquet file and uses the Polars compute engine. The type arguments of `IOHandler` are the connection type of the engine, the storage type and the table reference type. The Polars engine has no connection, so the handler receives `None` as `conn`. The handler serves every storage of its storage type.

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


class ParquetHandler(IOHandler[None, ParquetStorageConfig, ParquetFile]):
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

    def has_table(self, conn: None, table_id: ParquetFile) -> bool:
        return table_id.path.exists()

    def drop(self, conn: None, table_id: ParquetFile) -> None:
        table_id.path.unlink(missing_ok=True)

    def delete(
        self,
        conn: None,
        table_id: ParquetFile,
        filters: Sequence[nw.Expr] | None,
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

from metaxy.ext.polars.engine import PolarsEngine

parquet_store = mx.MetadataStore(
    engine=PolarsEngine(handlers=[ParquetHandler()]),
    storage=ParquetStorageConfig(directory=tempfile.mkdtemp()),
)

with parquet_store.open("w"):
    parquet_store.write(MyFeature, df)
    assert parquet_store.read(MyFeature).collect().shape[0] == len(df)
```

Handlers passed to the engine are tried before its default handlers, in order, and the first handler whose [`can_handle`][metaxy.metadata_store.io_handler.IOReader.can_handle] accepts a storage serves it. A custom handler can also take over a built-in storage this way, for example to change how Delta tables are written.

The handler and the storage can be configured in `metaxy.toml` too. Keyword arguments of the handler's constructor are given next to its `type`:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[[stores.dev.handlers]]
type = "my_project.storage.ParquetHandler"

[stores.dev.storage]
type = "my_project.storage.ParquetStorageConfig"
directory = "/data/metaxy"
```

!!! info "Handler contract"

    - Settings that describe the data, such as credentials, paths or write options, belong on the storage. A handler holds only state that all its storages share, such as open clients.
    - `write` receives the `metaxy_provenance_by_field` and `metaxy_data_version_by_field` columns as `Map` columns, and `read` must return them in the same form.
    - Override [`on_open`][metaxy.metadata_store.io_handler.IOReader.on_open], [`on_close`][metaxy.metadata_store.io_handler.IOReader.on_close] and [`write_scope`][metaxy.metadata_store.io_handler.IOHandler.write_scope] to attach catalogs, release clients or wrap writes in transactions.

!!! tip "Read-only storage"

    If the engine can read a storage but not write all of it, implement an [`IOReader`][metaxy.metadata_store.io_handler.IOReader] instead, with only `read` and `has_table`. A reader serves only fallback storages: a store whose primary storage has only a reader fails at construction with [`ReadOnlyStorageError`][metaxy.metadata_store.exceptions.ReadOnlyStorageError]. An `IOHandler` implements every operation, so a handler never leaves an operation unsupported.

!!! tip

    The built-in handlers, such as [`IbisTableHandler`][metaxy.ext.ibis.handlers.native.IbisTableHandler] and [`PolarsDeltaHandler`][metaxy.ext.polars.handlers.delta.PolarsDeltaHandler], are public. Subclass one of them to change how a built-in storage is read or written, and pass it to the engine like any other handler.

## Adding a Compute Engine

A compute engine owns the connection to a system, runs the versioning computations and provides the default IO handlers for the storages that the system can access.

For a database that [Ibis](https://ibis-project.org/) supports, subclass [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine]. It provides the connection, the table handler and the versioning computations, so you only describe how the database computes hashes:

<!-- skip next -->
```py
from metaxy.ext.ibis.engine import IbisEngine
from metaxy.versioning.types import HashAlgorithm


class TrinoEngine(IbisEngine):
    def __init__(self, connection_string: str) -> None:
        super().__init__(connection_string=connection_string)

    def _create_hash_functions(self) -> dict:
        # Map each supported hash algorithm to a function
        # that builds the hash expression for an Ibis column.
        return {HashAlgorithm.MD5: ...}
```

The new engine works with every storage that its handlers can handle, like the built-in engines:

<!-- skip next -->
```py
trino_store = mx.MetadataStore(engine=TrinoEngine("trino://localhost:8080/hive"))
```

The built-in engines, for example [`ClickHouseEngine`][metaxy.ext.clickhouse.engine.ClickHouseEngine], are complete references. The [API reference](../reference/api/metadata-stores/base.md#composition) lists every compute engine, storage and handler.
