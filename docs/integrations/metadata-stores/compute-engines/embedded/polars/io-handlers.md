---
title: "Polars IO Handlers"
description: "API reference of the IO handlers of the Polars compute engine."
---

# Polars IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a compute engine. The engine registers the handlers below by default. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.handlers.delta.PolarsDeltaHandler
    options:
      members: false

::: metaxy.ext.polars.handlers.iceberg.PolarsIcebergHandler
    options:
      members: false

::: metaxy.ext.polars.handlers.lance.PolarsLanceHandler
    options:
      members: false

::: metaxy.ext.polars.handlers.lancedb.PolarsLanceDBHandler
    options:
      members: false
<!-- dprint-ignore-end -->
