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

[DuckDB](https://duckdb.org/) is an embedded analytical database. To use Metaxy with DuckDB, create a [`MetadataStore`][metaxy.MetadataStore] with the [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] query engine. Versioning computations run natively in DuckDB, and features are stored in tables of the DuckDB database unless the store is given another [storage](../../../../../guide/concepts/external-storage.md).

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

To keep the feature tables in a specific schema, pass an [`IbisStorage`][metaxy.ext.ibis.IbisStorage] as the storage:

```py
from metaxy.ext.ibis import IbisStorage

store = mx.MetadataStore(engine=DuckDBEngine("metadata.db"), storage=IbisStorage(database="dev"))
```

DuckDB can also store features in a [DuckLake](../../../storage-formats/ducklake.md) catalog or in [Lance](https://lance.org/) datasets.

### Connection lifetime

The engine of an in-memory or remote database keeps its DuckDB connection open after the store closes. The store reuses the connection the next time it opens, so lazy frames read from the store can be collected after the store closes, and an in-memory database keeps its data between sessions.

The engine of a local database file closes its connection with the store. This releases the file lock, so that other processes can open the file. Lazy frames read from such a store must be collected while the store is open.

Set [`keep_connection_open`](../../ibis/index.md#connection-lifetime) to change the default:

```py
store = mx.MetadataStore(engine=DuckDBEngine("metadata.db", keep_connection_open=True))
```

!!! tip "DuckLake catalogs"

    A DuckLake catalog in a DuckDB file is detached when the store closes, so that other connections can open the file. The connections to a PostgreSQL catalog close after they stay idle for [`pool_idle_timeout_millis`][metaxy.ext.ducklake.PostgresCatalogConfig.pool_idle_timeout_millis].

--8<-- ".generated/integrations/metadata-stores/query-engines/embedded/duckdb/index/storages.md"

## Pre-installing DuckDB Extensions

Pre-install extensions during the image build for faster startup and air-gapped deployments.

!!! example

    List the extensions explicitly in a text file:

    ```sql title="duckdb-extensions.sql"
    --8<-- "example-ducklake/duckdb-extensions.sql"
    ```

    Install them before copying the application code to keep the extension layer cacheable:

    ```dockerfile title="Dockerfile"
    --8<-- "example-ducklake/Dockerfile"
    ```

    Keep the DuckDB CLI and Python package versions equal. Update the SQL file when the application's required extensions change. For example, add `INSTALL postgres;` if you switch the DuckLake catalog from SQLite to PostgreSQL.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb
    options:
      members: false
      show_root_heading: true
      heading_level: 2

--8<-- ".generated/integrations/metadata-stores/query-engines/embedded/duckdb/index/engine-config.md"

::: metaxy.ext.duckdb.ExtensionSpec
    options:
      members: false
      heading_level: 3

<!-- dprint-ignore-end -->
