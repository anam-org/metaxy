---
title: "Metaxy + ClickHouse"
description: "Learn how to use ClickHouse as a Metaxy metadata store."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.clickhouse.engine.ClickHouseEngine
---

# Metaxy + ClickHouse

[ClickHouse](https://clickhouse.com/) is a (1) column-oriented OLAP database designed for real-time analytics. To use Metaxy with ClickHouse, create a [`MetadataStore`][metaxy.MetadataStore] with the [`ClickHouseEngine`][metaxy.ext.clickhouse.engine.ClickHouseEngine] compute engine. Versioning computations run natively in ClickHouse, making it well-suited for high-throughput production workloads.
{ .annotate }

1. extremely fast

## Installation

```shell
pip install 'metaxy[clickhouse]'
```

## Usage

The engine connects with a connection string or with Ibis connection parameters:

```py
from metaxy.ext.clickhouse import ClickHouseEngine

store = mx.MetadataStore(engine=ClickHouseEngine("clickhouse://localhost:8443/default"))

store = mx.MetadataStore(
    engine=ClickHouseEngine(connection_params={"host": "localhost", "port": 8443, "database": "default"}),
    hash_algorithm=mx.HashAlgorithm.XXHASH64,
)
```

## Delta Lake Tables

The engine can also keep metadata in [Delta Lake](../../../storage-formats/delta.md) tables in S3 or in an S3-compatible object store. ClickHouse reads the tables with its [`deltaLake`](https://clickhouse.com/docs/sql-reference/table-functions/deltalake) table function, so versioning still runs in ClickHouse. Metaxy creates the tables and deletes their rows with [delta-rs](https://delta-io.github.io/delta-rs/), because ClickHouse cannot do this for Delta Lake tables. This requires ClickHouse 26.7 or later and the `delta` extras:

```shell
pip install 'metaxy[clickhouse,delta]'
```

<!-- skip next -->
```py
from metaxy.ext.clickhouse import ClickHouseEngine
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig

store = mx.MetadataStore(
    engine=ClickHouseEngine("clickhouse://localhost:8443/default"),
    storage=DeltaStorageConfig(location="s3://my-bucket/metaxy"),
)
```

!!! tip "S3-compatible object stores"

    The ClickHouse server and the Python process can reach the object store at different addresses, for example in a Docker network. The `AWS_ENDPOINT_URL` storage option is the address for the Python process. To give the server another address, configure a [`ClickHouseDeltaHandler`][metaxy.ext.clickhouse.ClickHouseDeltaHandler] with `endpoint_url`:

    ```toml title="metaxy.toml"
    [[stores.dev.handlers]]
    type = "metaxy.ext.clickhouse.ClickHouseDeltaHandler"
    endpoint_url = "http://minio:9000"
    ```

## Metaxy's Versioning Struct Columns

Metaxy uses struct columns (`metaxy_provenance_by_field`, `metaxy_data_version_by_field`) to track field-level versioning. In Python world this corresponds to `dict[str, str]`. In ClickHouse, there are several options to represent these columns.

### How ClickHouse Handles Structs

ClickHouse offers multiple approaches to represent Metaxy's structured versioning columns:

| Type                                                                                                                | Description                       | Use Case                                                                   |
| ------------------------------------------------------------------------------------------------------------------- | --------------------------------- | -------------------------------------------------------------------------- |
| [`Map(String, String)`](https://clickhouse.com/docs/sql-reference/data-types/map)                                   | Native key-value map              | **Recommended for Metaxy** because of dynamic keys                         |
| [`JSON`](https://clickhouse.com/docs/sql-reference/data-types/newjson)                                              | Native JSON with typed subcolumns | Less performant than `Map(String, String)` but more flexible than `Nested` |
| [`Nested(field_1 String, ...)`](https://clickhouse.com/docs/sql-reference/data-types/nested-data-structures/nested) | Static struct with named fields   | More performant than `Map(String, String)` but keys are static             |

!!! success "Recommended: `Map(String, String)`"

    For Metaxy's `metaxy_provenance_by_field` and `metaxy_data_version_by_field` columns, use `Map(String, String)`:

    - **No migrations required** when feature fields change

    - **Good performance** for key-value lookups

### SQLAlchemy and Alembic Migrations

For SQLAlchemy and Alembic migrations support, use the [`clickhouse-sqlalchemy`](https://github.com/xzkostyan/clickhouse-sqlalchemy) driver with the **native protocol**:

```shell
pip install clickhouse-sqlalchemy
```

!!! warning "Use Native Clickhouse Protocol"

    The HTTP protocol has [limited reflection support](https://github.com/xzkostyan/clickhouse-sqlalchemy/issues/15). Always use the native protocol (`clickhouse+native://`) for full SQLAlchemy/Alembic compatibility:

    ```python
    connection_string = "clickhouse+native://user:pass@localhost:9000/default"
    ```

    For a ClickHouse store, the [`MetadataStore.sqlalchemy_url`][metaxy.MetadataStore.sqlalchemy_url] property returns the native connection string variant.

??? note "Alternative: ClickHouse Connect"

    Alternatively, use the official [`clickhouse-connect`](https://clickhouse.com/docs/integrations/python) driver.

!!! tip "Alembic Integration"

    See [Alembic setup guide](../../../../plugins/sqlalchemy.md#alembic-integration) for additional instructions on how to use Alembic with Metaxy.

## Performance Optimization

!!! tip "Table Design"

    For optimal query performance, create your ClickHouse tables with:

    - **Partitioning**: Declare [partitions](../../../../../guide/concepts/metadata-stores.md#partitioning) on the feature, and Metaxy creates the table with `PARTITION BY`.
    - **Ordering**: It's probably a good idea to use `(metaxy_feature_version, <id_columns>, metaxy_updated_at)`

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/clickhouse/index/storages.md"

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.clickhouse
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.clickhouse.engine.ClickHouseEngine
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.clickhouse.engine.ClickHouseEngine"
connection_string = "clickhouse://localhost:8443/default"
```

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.
