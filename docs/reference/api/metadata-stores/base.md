---
title: "Metadata Stores API"
description: "API reference for the MetadataStore interface."
---

# Metadata Stores

Metaxy abstracts interactions with metadata behind an interface called [`MetadataStore`][metaxy.metadata_store.base.MetadataStore].

A `MetadataStore` is composed of a compute engine and one or more storages. The compute engine runs versioning and performs I/O, and the storages describe where and in which format the metadata lives. IO handlers connect the two: each handler knows how one engine reads and writes one kind of storage. To support a new storage format or system, implement a storage and an IO handler for it, as explained in [Implementing a Custom Metadata Store](/examples/custom-metadata-store.md).

Learn how to use metadata stores [here](/guide/concepts/metadata-stores.md).

The built-in [compute engines](/integrations/metadata-stores/compute-engines/index.md) and [storage](/integrations/metadata-stores/storage/index.md) are documented on the integration pages.

---

## Metadata Store Interface

::: metaxy.MetadataStore

::: metaxy.metadata_store.types.AccessMode
    options:
      show_if_no_docstring: true

::: metaxy.metadata_store.base.VersioningEngineOptions

---

## Composition

### Compute Engines

::: metaxy.metadata_store.compute_engine.ComputeEngine
    options:
      members: false

#### Built-in Compute Engines

::: metaxy.ext.polars.engine.PolarsComputeEngine
    options:
      members: false
      heading_level: 4

::: metaxy.ext.duckdb.engine.DuckDBEngine
    options:
      members: false
      heading_level: 4

::: metaxy.ext.clickhouse.engine.ClickHouseEngine
    options:
      members: false
      heading_level: 4

::: metaxy.ext.postgresql.engine.PostgreSQLEngine
    options:
      members: false
      heading_level: 4

::: metaxy.ext.bigquery.engine.BigQueryEngine
    options:
      members: false
      heading_level: 4

### Storages

::: metaxy.metadata_store.storage_config.StorageConfig

#### Built-in Storages

::: metaxy.ext.ibis.engine.IbisStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.duckdb.handlers.ducklake.DuckLakeStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.lance.LanceStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.duckdb.handlers.quack.QuackStorageConfig
    options:
      heading_level: 4

::: metaxy.ext.polars.handlers.lancedb.LanceDBStorageConfig
    options:
      heading_level: 4

### IO Handlers

An IO handler reads and writes the storages it [can handle][metaxy.metadata_store.io_handler.IOHandler.can_handle] through the connection of a compute engine. Each compute engine registers default handlers for the storages it supports. Extra handlers can be passed to the engine with the `handlers` argument, or configured in `metaxy.toml`, and they are tried before the defaults. See [Implementing a Custom Metadata Store](/examples/custom-metadata-store.md) for an example.

Settings that describe the data, such as credentials or write options, belong on the storage. The handler receives them through the [`TableRef`][metaxy.metadata_store.table_ref.TableRef] that the storage resolves for each feature, or through its lifecycle hooks.

::: metaxy.metadata_store.io_handler.IOHandler

The built-in IO handlers are documented on the IO handlers page of each [compute engine](/integrations/metadata-stores/compute-engines/index.md).

### Table References

::: metaxy.metadata_store.table_ref.TableRef

::: metaxy.metadata_store.table_ref.SQLTableIdentifier

::: metaxy.ext.polars.handlers.delta.DeltaTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.polars.handlers.iceberg.IcebergTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.lance.LanceTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.polars.handlers.lancedb.LanceDBTableIdentifier
    options:
      heading_level: 4

---

## Configuration

A metadata store is configured with a [`StoreConfig`][metaxy.StoreConfig]. It holds the compute engine, the IO handlers and the storages as [`ComponentConfig`][metaxy.ComponentConfig] entries, together with the options of the store itself. [`MetadataStore.from_config`][metaxy.MetadataStore.from_config] builds a store from it. See the [configuration reference](/reference/configuration.md) for all options.
