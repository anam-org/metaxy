---
title: "DuckDB Metadata Store"
description: "Learn how to use DuckDB as a Metaxy metadata store."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.duckdb.engine.DuckDBEngine
  engine-config:
    kind: config
    class: metaxy.ext.duckdb.engine.DuckDBEngine
    path_prefix: stores.dev.engine
    header_level: 3
---

# Metaxy + DuckDB

[DuckDB](https://duckdb.org/) is an embedded analytical database. To use Metaxy with DuckDB, create a [`MetadataStore`][metaxy.MetadataStore] with the [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] compute engine. Versioning computations run natively in DuckDB, and features are stored in tables of the DuckDB database unless the store is given another [storage](../../../../../guide/concepts/external-storage.md).

!!! warning

    File-based DuckDB does not (currently) support concurrent writes. If multiple writers are a requirement (e.g. with distributed data processing), consider using [Motherduck](https://motherduck.com/), [DuckLake](../../../storage-formats/ducklake.md) with a `PostgreSQL` catalog, or refer to [DuckDB's documentation](https://duckdb.org/docs/stable/connect/concurrency#writing-to-duckdb-from-multiple-processes) to learn about implementing application-side work-arounds.

!!! tip "Remote DuckDB"

    DuckDB runs in the Python process by default, but it can also connect to a remote [MotherDuck](https://motherduck.com/) database: pass a `md:` path as the `database`. MotherDuck can then run the queries in the cloud, similar to the [database engines](../../databases/index.md).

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

To keep the feature tables in a specific schema, pass an [`IbisStorageConfig`][metaxy.ext.ibis.IbisStorageConfig] as the storage:

```py
from metaxy.ext.ibis import IbisStorageConfig

store = mx.MetadataStore(engine=DuckDBEngine("metadata.db"), storage=IbisStorageConfig(database="dev"))
```

DuckDB can also store features in a [DuckLake](../../../storage-formats/ducklake.md) catalog or in [Lance](https://lance.org/) datasets.

--8<-- ".generated/integrations/metadata-stores/compute-engines/embedded/duckdb/index/storages.md"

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

--8<-- ".generated/integrations/metadata-stores/compute-engines/embedded/duckdb/index/engine-config.md"

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.
