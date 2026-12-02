---
title: "Metaxy + DuckLake"
description: "Learn how to store Metaxy metadata in DuckLake."
generated:
  ducklake-config:
    kind: config
    class: metaxy.ext.duckdb.DuckLakeConfig
    path_prefix: stores.dev.config.ducklake
    header_level: 3
  duckdb-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.DuckDBCatalogConfig
    path_prefix: stores.dev.config.ducklake.catalog
    header_level: 4
  sqlite-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.SQLiteCatalogConfig
    path_prefix: stores.dev.config.ducklake.catalog
    header_level: 4
  postgres-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.PostgresCatalogConfig
    path_prefix: stores.dev.config.ducklake.catalog
    header_level: 4
  motherduck-catalog-config:
    kind: config
    class: metaxy.ext.duckdb.MotherDuckCatalogConfig
    path_prefix: stores.dev.config.ducklake.catalog
    header_level: 4
  local-storage-config:
    kind: config
    class: metaxy.ext.duckdb.LocalStorageConfig
    path_prefix: stores.dev.config.ducklake.storage
    header_level: 4
  s3-storage-config:
    kind: config
    class: metaxy.ext.duckdb.S3StorageConfig
    path_prefix: stores.dev.config.ducklake.storage
    header_level: 4
  r2-storage-config:
    kind: config
    class: metaxy.ext.duckdb.R2StorageConfig
    path_prefix: stores.dev.config.ducklake.storage
    header_level: 4
  gcs-storage-config:
    kind: config
    class: metaxy.ext.duckdb.GCSStorageConfig
    path_prefix: stores.dev.config.ducklake.storage
    header_level: 4
---

# Metaxy + DuckLake

!!! warning "Experimental"

    This functionality is experimental.

[DuckLake](https://ducklake.select) is a modern LakeHouse which uses a relational database as metadata catalog.

Currently, there is only one production-ready implementation of DuckLake - via DuckDB, and the built-in [`DuckDBMetadataStore`][metaxy.ext.duckdb.DuckDBMetadataStore] can be configured to use DuckLake as its storage backend. Learn more about the DuckDB integration [here](/integrations/metadata-stores/databases/duckdb.md).

For air-gapped deployments, [pre-install the required DuckDB extensions](/integrations/metadata-stores/databases/duckdb.md#pre-installing-duckdb-extensions).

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
    [stores.dev]
    type = "metaxy.ext.duckdb.DuckDBMetadataStore"

    [stores.dev.config.ducklake.catalog]
    type = "postgres"
    secret_name = "my_pg_secret"
    host = "localhost"
    port = 5432
    database = "ducklake_meta"
    user = "ducklake"
    password = "changeme"

    [stores.dev.config.ducklake.storage]
    type = "s3"
    secret_name = "my_s3_secret"
    bucket = "my-ducklake-bucket"
    key_id = "AKIA..."
    secret = "..."
    region = "eu-central-1"
    ```

!!! tip "DuckLake as external storage"

    A plain [`MetadataStore`][metaxy.MetadataStore] can use DuckLake as its [external storage](../../../guide/concepts/external-storage.md). Set the storage `type` to `metaxy.ext.duckdb.DuckLakeStorageConfig` and put the same `ducklake` table under it:

    ```toml
    [stores.dev]
    type = "metaxy.MetadataStore"

    [stores.dev.config.engine]
    type = "metaxy.ext.duckdb.engine.DuckDBEngine"
    database = "metadata.duckdb"

    [stores.dev.config.storage]
    type = "metaxy.ext.duckdb.DuckLakeStorageConfig"

    [stores.dev.config.storage.ducklake]
    catalog = { type = "duckdb", uri = "catalog.duckdb" }
    storage = { type = "local", path = "data/" }
    ```

See the [DuckLake example](/examples/ducklake.md) to learn more.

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
