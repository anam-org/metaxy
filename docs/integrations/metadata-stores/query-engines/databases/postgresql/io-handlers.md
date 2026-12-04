---
title: "PostgreSQL IO Handlers"
description: "API reference of the IO handlers of the PostgreSQL query engine."
generated:
  handler-config:
    kind: config
    class: metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler
    path_prefix: stores.dev.handlers
    header_level: 2
---

# PostgreSQL IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a query engine. The engine registers the handlers below by default. To configure one, add it to the `handlers` of the store, which are tried before the default ones. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/query-engines/databases/postgresql/io-handlers/handler-config.md"
<!-- dprint-ignore-end -->
