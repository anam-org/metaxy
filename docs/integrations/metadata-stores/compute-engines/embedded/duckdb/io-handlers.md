---
title: "DuckDB IO Handlers"
description: "API reference of the IO handlers of the DuckDB compute engine."
---

# DuckDB IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a compute engine. An [IO reader][metaxy.metadata_store.io_handler.IOReader] only reads it, so it serves only fallback storages. The DuckDB engine registers the handlers and readers below by default. Handlers that need DuckDB extensions extend [`DuckDBHandler`][metaxy.ext.duckdb.engine.DuckDBHandler]. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb.engine.DuckDBHandler

::: metaxy.ext.duckdb.handlers.ducklake.DuckDBDuckLakeHandler
    options:
      members: false

::: metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler
    options:
      members: false

::: metaxy.ext.duckdb.handlers.delta.DuckDBDeltaReader
    options:
      members: false
<!-- dprint-ignore-end -->
