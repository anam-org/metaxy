---
title: "Metaxy + DuckLake"
description: "Learn how to store Metaxy metadata in DuckLake."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.duckdb.DuckLakeStorageConfig
  ducklake-storage-config:
    kind: config
    class: metaxy.ext.duckdb.DuckLakeStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
  ducklake-config:
    kind: config
    class: metaxy.ext.duckdb.DuckLakeConfig
    path_prefix: stores.dev.storage.ducklake
    header_level: 3
  duckdb-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.DuckDBCatalogConfig
    path_prefix: stores.dev.storage.ducklake.catalog
    header_level: 4
  sqlite-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.SQLiteCatalogConfig
    path_prefix: stores.dev.storage.ducklake.catalog
    header_level: 4
  postgres-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.PostgresCatalogConfig
    path_prefix: stores.dev.storage.ducklake.catalog
    header_level: 4
  motherduck-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.MotherDuckCatalogConfig
    path_prefix: stores.dev.storage.ducklake.catalog
    header_level: 4
  local-storage-config:
    kind: config
    class: metaxy.ext.duckdb.LocalStorageConfig
    path_prefix: stores.dev.storage.ducklake.storage
    header_level: 4
  s3-storage-config:
    kind: config
    class: metaxy.ext.duckdb.S3StorageConfig
    path_prefix: stores.dev.storage.ducklake.storage
    header_level: 4
  r2-storage-config:
    kind: config
    class: metaxy.ext.duckdb.R2StorageConfig
    path_prefix: stores.dev.storage.ducklake.storage
    header_level: 4
  gcs-storage-config:
    kind: config
    class: metaxy.ext.duckdb.GCSStorageConfig
    path_prefix: stores.dev.storage.ducklake.storage
    header_level: 4
---

# Metaxy + DuckLake

!!! warning "Experimental"

    This functionality is experimental.

[DuckLake](https://ducklake.select) is a modern LakeHouse which uses a relational database as metadata catalog.

Currently, there is only one production-ready implementation of DuckLake - via DuckDB. A [`MetadataStore`][metaxy.MetadataStore] with the [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] compute engine can use a [`DuckLakeStorageConfig`][metaxy.ext.duckdb.DuckLakeStorageConfig] as its [external storage](../../../guide/concepts/external-storage.md). The engine attaches the DuckLake catalog to its DuckDB connection. Learn more about the DuckDB integration [here](/integrations/metadata-stores/compute-engines/embedded/duckdb/index.md).

## Configuration

There are two main parts that configure DuckLake: a **catalog** (where the transaction log and other metadata is stored) and a **storage** (where the data files (1) live).
{ .annotate }

1. Parquet files

Each piece of configuration that manages secrets (e.g. PostgreSQL, S3, R2, GCS) requires a `secret_name` parameter. Metaxy uses this name to either create a new DuckDB secret (when inline credentials are provided) or reference a pre-existing one (when only the name is given).

!!! tip

    To use the credential chain (IAM roles, environment variables, etc.) instead of static S3 credentials, set `secret_parameters = { provider = "credential_chain" }`.
    Learn more in [DuckDB docs](https://duckdb.org/docs/stable/core_extensions/httpfs/s3api#credential_chain-provider).

!!! example "Example Configuration"

    ```toml
    [stores.dev.engine]
    type = "metaxy.ext.duckdb.engine.DuckDBEngine"
    database = "metadata.duckdb"

    [stores.dev.storage]
    type = "metaxy.ext.duckdb.DuckLakeStorageConfig"

    [stores.dev.storage.ducklake.catalog]
    type = "postgres"
    secret_name = "my_pg_secret"
    host = "localhost"
    port = 5432
    database = "ducklake_meta"
    user = "ducklake"
    password = "changeme"

    [stores.dev.storage.ducklake.storage]
    type = "s3"
    secret_name = "my_s3_secret"
    bucket = "my-ducklake-bucket"
    key_id = "AKIA..."
    secret = "..."
    region = "eu-central-1"
    ```

!!! tip "DuckLake next to native DuckDB tables"

    The DuckLake catalog is attached under its own name, so one DuckDB engine can read DuckLake tables and native DuckDB tables. For example, a development store can write to the DuckDB database and read production features from DuckLake as its `fallback_storage`:

    ```toml
    [stores.dev.engine]
    type = "metaxy.ext.duckdb.engine.DuckDBEngine"
    database = "dev.duckdb"

    [[stores.dev.fallback_storage]]
    type = "metaxy.ext.duckdb.DuckLakeStorageConfig"
    ducklake = { catalog = { type = "duckdb", uri = "catalog.duckdb" }, storage = { type = "local", path = "data/" } }
    ```

See the [DuckLake example](/examples/ducklake.md) to learn more.

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/ducklake-storage-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/ducklake-config.md"

### Catalog Backends

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/duckdb-catalog-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/sqlite-catalog-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/postgres-catalog-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/motherduck-catalog-config.md"

### Storage Backends

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/local-storage-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/s3-storage-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/r2-storage-config.md"

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/gcs-storage-config.md"

## Supported Compute Engines

The following compute engines can read and write this storage:

--8<-- ".generated/integrations/metadata-stores/storage/ducklake/engines.md"
