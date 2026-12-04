---
title: "DuckDB Connectors"
description: "API reference of the connectors of the DuckDB query engine."
---

# DuckDB Connectors

A [connector][metaxy.metadata_store.connector.Connector] reads and writes one kind of storage through the connection of a query engine. A [read-only connector][metaxy.metadata_store.connector.ReadOnlyConnector] only reads it, so it serves only fallback storages. The DuckDB engine registers the connectors and readers below by default. Connectors that need DuckDB extensions extend [`DuckDBConnector`][metaxy.ext.duckdb.engine.DuckDBConnector]. Learn more about connectors in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb.engine.DuckDBConnector

::: metaxy.ext.duckdb.connectors.ducklake.DuckDBDuckLakeConnector
    options:
      members: false

::: metaxy.ext.duckdb.connectors.lance.DuckDBLanceConnector
    options:
      members: false

::: metaxy.ext.duckdb.connectors.delta.DuckDBDeltaReadOnlyConnector
    options:
      members: false
<!-- dprint-ignore-end -->
