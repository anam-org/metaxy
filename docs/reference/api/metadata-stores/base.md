---
title: "Metadata Stores API"
description: "API reference for the MetadataStore interface."
---

# Metadata Stores

Metaxy abstracts interactions with metadata behind an interface called [`MetadataStore`][metaxy.metadata_store.base.MetadataStore].

A `MetadataStore` is composed of a query engine and one or more storages. The query engine runs versioning and performs I/O, and the storages describe where and in which format the metadata lives. Connectors connect the two: each connector knows how one engine reads and writes one kind of storage. To support a new storage format or system, implement a storage and a connector for it, as explained in [Implementing a Custom Metadata Store](/examples/custom-metadata-store.md).

Learn how to use metadata stores [here](/guide/concepts/metadata-stores.md).

The built-in [query engines](/integrations/metadata-stores/query-engines/index.md) and [storage](/integrations/metadata-stores/storage-formats/index.md) are documented on the integration pages.

---

## Metadata Store Interface

::: metaxy.MetadataStore

::: metaxy.metadata_store.types.AccessMode
    options:
      show_if_no_docstring: true

::: metaxy.metadata_store.base.VersioningEngineOptions

---

## Composition

### Query Engines

::: metaxy.metadata_store.query_engine.QueryEngine
    options:
      members: false

#### Built-in Query Engines

::: metaxy.ext.polars.engine.PolarsEngine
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

::: metaxy.metadata_store.storage.Storage

#### Built-in Storages

::: metaxy.ext.ibis.IbisStorage
    options:
      heading_level: 4

::: metaxy.ext.ducklake.DuckLakeStorage
    options:
      heading_level: 4

::: metaxy.ext.delta.DeltaStorage
    options:
      heading_level: 4

::: metaxy.ext.iceberg.IcebergStorage
    options:
      heading_level: 4

::: metaxy.ext.lance.LanceStorage
    options:
      heading_level: 4

::: metaxy.ext.lancedb.LanceDBStorage
    options:
      heading_level: 4

### Connectors

A connector reads and writes the storages it [supports][metaxy.metadata_store.connector.ReadOnlyConnector.supports] through the connection of a query engine. A read-only connector only reads them, so it can serve only the fallback storages of a store. Each query engine registers default connectors for the storages it supports. Extra connectors can be passed to the engine with the `connectors` argument, or configured in `metaxy.toml`, and they are tried before the defaults. See [Implementing a Custom Metadata Store](/examples/custom-metadata-store.md) for an example.

Settings that describe the data, such as credentials or write options, belong on the storage. The connector receives them through the [`TableRef`][metaxy.metadata_store.table_ref.TableRef] that the storage resolves for each feature, or through its lifecycle hooks.

::: metaxy.metadata_store.connector.ReadOnlyConnector

::: metaxy.metadata_store.connector.Connector

The built-in connectors are documented on the connectors page of each [query engine](/integrations/metadata-stores/query-engines/index.md).

### Table References

::: metaxy.metadata_store.table_ref.TableRef

::: metaxy.metadata_store.table_ref.SQLTableIdentifier

::: metaxy.ext.delta.DeltaTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.iceberg.IcebergTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.lance.LanceTableIdentifier
    options:
      heading_level: 4

::: metaxy.ext.lancedb.LanceDBTableIdentifier
    options:
      heading_level: 4

---

## Configuration

A metadata store is configured with a [`StoreConfig`][metaxy.StoreConfig]. It holds the query engine, the connectors and the storages as [`ComponentConfig`][metaxy.ComponentConfig] entries, together with the options of the store itself. [`MetadataStore.from_config`][metaxy.MetadataStore.from_config] builds a store from it. See the [configuration reference](/reference/configuration.md) for all options.
