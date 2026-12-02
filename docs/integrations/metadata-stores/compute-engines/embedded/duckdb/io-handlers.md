---
title: "DuckDB IO Handlers"
description: "API reference of the IO handlers of the DuckDB compute engine."
---

# DuckDB IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a compute engine. The DuckDB engine registers the DuckLake, Lance and Quack handlers below by default, together with the [`IbisSQLHandler`][metaxy.ext.ibis.engine.IbisSQLHandler] for the tables of the DuckDB database. Handlers that need DuckDB extensions extend [`DuckDBHandler`][metaxy.ext.duckdb.engine.DuckDBHandler]. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb.engine.DuckDBHandler

::: metaxy.ext.duckdb.handlers.ducklake.DuckDBDuckLakeHandler
    options:
      members: false

::: metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler
    options:
      members: false

::: metaxy.ext.duckdb.handlers.quack.DuckDBQuackHandler
    options:
      members: false
<!-- dprint-ignore-end -->
