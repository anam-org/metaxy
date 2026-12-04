---
title: "Implementing a Custom Metadata Store"
description: "Add support for a new storage format with a connector, or for a new system with a query engine."
---

# Implementing a Custom Metadata Store

A metadata store pairs a query engine with [external storage](../guide/concepts/external-storage.md). To support a system that Metaxy does not support yet, implement only the part that is missing:

- If an existing query engine can process the data, implement a storage and a connector. For example, the Polars engine can process any format that Polars can read.
- If the system must run the computations itself, for example a database that Metaxy does not support, also implement a query engine.

## Adding a Storage Format

Implement three classes: a `TableRef` that identifies one table, a `Storage` that resolves feature keys into table references, and a `Connector` that reads and writes those tables. The example below stores each feature in a Parquet file and uses the Polars query engine. The type arguments of `Connector` are the connection type of the engine, the storage type and the table reference type. The Polars engine has no connection, so the connector receives `None` as `conn`. The connector serves every storage of its storage type.

```py
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import narwhals as nw
import polars as pl
from narwhals.typing import Frame

from metaxy import Partition
from metaxy.metadata_store import Connector, Storage, TableRef
from metaxy.utils import collect_to_polars


@dataclass(frozen=True)
class ParquetFile(TableRef):
    path: Path

    def table_parts(self) -> tuple[str, ...]:
        return (str(self.path),)


class ParquetStorage(Storage):
    directory: str

    def resolve(self, key: mx.FeatureKey) -> ParquetFile:
        return ParquetFile(Path(self.directory) / f"{key.table_name}.parquet")


class ParquetConnector(Connector[None, ParquetStorage, ParquetFile]):
    def read(
        self,
        conn: None,
        table_ref: ParquetFile,
        *,
        filters: Sequence[nw.Expr] | None = None,
        columns: Sequence[str] | None = None,
    ) -> nw.LazyFrame[Any] | None:
        if not table_ref.path.exists():
            return None
        lazy = nw.from_native(pl.scan_parquet(table_ref.path))
        if filters:
            lazy = lazy.filter(*filters)
        return lazy if columns is None else lazy.select(columns)

    def write(
        self,
        conn: None,
        table_ref: ParquetFile,
        df: Frame,
        *,
        auto_create_tables: bool,
        partitions: Sequence[Partition] | None = None,
    ) -> None:
        frame = collect_to_polars(df)
        if table_ref.path.exists():
            frame = pl.concat([pl.read_parquet(table_ref.path), frame], how="diagonal_relaxed")
        table_ref.path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(table_ref.path)

    def has_table(self, conn: None, table_ref: ParquetFile) -> bool:
        return table_ref.path.exists()

    def drop(self, conn: None, table_ref: ParquetFile) -> None:
        table_ref.path.unlink(missing_ok=True)

    def delete(
        self,
        conn: None,
        table_ref: ParquetFile,
        filters: Sequence[nw.Expr] | None,
    ) -> None:
        if not table_ref.path.exists():
            return
        matches = nw.all_horizontal(*filters, ignore_nulls=False).fill_null(False) if filters else nw.lit(True)
        remaining = nw.from_native(pl.read_parquet(table_ref.path)).filter(~matches)
        remaining.to_native().write_parquet(table_ref.path)
```

Pass the connector to the engine and the storage to the store:

```py
import tempfile

from metaxy.ext.polars.engine import PolarsEngine

parquet_store = mx.MetadataStore(
    engine=PolarsEngine(connectors=[ParquetConnector()]),
    storage=ParquetStorage(directory=tempfile.mkdtemp()),
)

with parquet_store.open("w"):
    parquet_store.write(MyFeature, df)
    assert parquet_store.read(MyFeature).collect().shape[0] == len(df)
```

Connectors passed to the engine are tried before its default connectors, in order, and the first connector whose [`supports`][metaxy.metadata_store.connector.ReadOnlyConnector.supports] accepts a storage serves it. A custom connector can also take over a built-in storage this way, for example to change how Delta tables are written.

The connector and the storage can be configured in `metaxy.toml` too. Keyword arguments of the connector's constructor are given next to its `type`:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[[stores.dev.connectors]]
type = "my_project.storage.ParquetConnector"

[stores.dev.storage]
type = "my_project.storage.ParquetStorage"
directory = "/data/metaxy"
```

!!! info "Connector contract"

    - Settings that describe the data, such as credentials, paths or write options, belong on the storage. A connector holds only state that all its storages share, such as open clients.
    - `write` receives the `metaxy_provenance_by_field` and `metaxy_data_version_by_field` columns as `Map` columns, and `read` must return them in the same form.
    - Override [`on_open`][metaxy.metadata_store.connector.ReadOnlyConnector.on_open], [`on_close`][metaxy.metadata_store.connector.ReadOnlyConnector.on_close] and [`write_scope`][metaxy.metadata_store.connector.Connector.write_scope] to attach catalogs, release clients or wrap writes in transactions.

!!! tip "Read-only storage"

    If the engine can read a storage but not write all of it, implement a [`ReadOnlyConnector`][metaxy.metadata_store.connector.ReadOnlyConnector] instead, with only `read` and `has_table`. A read-only connector serves only fallback storages: a store whose primary storage has only a read-only connector fails at construction with [`ReadOnlyStorageError`][metaxy.metadata_store.exceptions.ReadOnlyStorageError]. A `Connector` implements every operation, so a connector never leaves an operation unsupported.

!!! tip

    The built-in connectors, such as [`IbisTableConnector`][metaxy.ext.ibis.connectors.native.IbisTableConnector] and [`PolarsDeltaConnector`][metaxy.ext.polars.connectors.delta.PolarsDeltaConnector], are public. Subclass one of them to change how a built-in storage is read or written, and pass it to the engine like any other connector.

## Adding a Query Engine

A query engine owns the connection to a system, runs the versioning computations and provides the default connectors for the storages that the system can access.

For a database that [Ibis](https://ibis-project.org/) supports, subclass [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine]. It provides the connection, the table connector and the versioning computations, so you only describe how the database computes hashes:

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

The new engine works with every storage that its connectors support, like the built-in engines:

<!-- skip next -->
```py
trino_store = mx.MetadataStore(engine=TrinoEngine("trino://localhost:8080/hive"))
```

The built-in engines, for example [`ClickHouseEngine`][metaxy.ext.clickhouse.engine.ClickHouseEngine], are complete references. The [API reference](../reference/api/metadata-stores/base.md#composition) lists every query engine, storage and connector.
