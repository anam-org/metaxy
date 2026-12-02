---
title: "DuckDB Metadata Store"
description: "Learn how to use DuckDB as a Metaxy metadata store."
---

# Metaxy + DuckDB

[DuckDB](https://duckdb.org/) is an embedded analytical database. To use Metaxy with DuckDB, create a [`MetadataStore`][metaxy.MetadataStore] with the [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] compute engine. Versioning computations run natively in DuckDB, and features are stored in tables of the DuckDB database unless the store is given another [storage](../../../guide/concepts/external-storage.md).

!!! warning

    File-based DuckDB does not (currently) support concurrent writes. If multiple writers are a requirement (e.g. with distributed data processing), consider using [Motherduck](https://motherduck.com/), [DuckLake](../storage/ducklake.md) with a `PostgreSQL` catalog, or refer to [DuckDB's documentation](https://duckdb.org/docs/stable/connect/concurrency#writing-to-duckdb-from-multiple-processes) to learn about implementing application-side work-arounds.

## Installation

```shell
pip install 'metaxy[duckdb]'
```

## Usage

```py
from metaxy.ext.duckdb import DuckDBEngine

store = mx.MetadataStore(engine=DuckDBEngine("metadata.db"))
```

The engine also accepts DuckDB configuration settings and extensions to load when the store is opened:

```py
store = mx.MetadataStore(engine=DuckDBEngine("md:my_database", config={"threads": "4"}, extensions=["spatial"]))
```

To prefix the names of the feature tables, pass an [`IbisStorageConfig`][metaxy.ext.ibis.engine.IbisStorageConfig] as the storage:

```py
from metaxy.ext.ibis.engine import IbisStorageConfig

store = mx.MetadataStore(engine=DuckDBEngine("metadata.db"), storage=IbisStorageConfig(table_prefix="dev_"))
```

DuckDB can also store features in a [DuckLake](../storage/ducklake.md) catalog or in [Lance](https://lance.org/) datasets.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.duckdb.engine.DuckDBEngine
    options:
      members: false
      heading_level: 3

::: metaxy.ext.duckdb.ExtensionSpec
    options:
      members: false
      heading_level: 3

<!-- dprint-ignore-end -->

## Configuration

The engine is configured under `engine` in the store configuration. Keyword arguments of the engine's constructor are given next to its `type`:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = "metadata.db"
extensions = ["spatial"]

[stores.dev.engine.config]
threads = "4"
```

See the [configuration reference](../../../reference/configuration.md) for the other store options.
