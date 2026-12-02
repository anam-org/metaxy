---
title: "Ibis IO Handlers"
description: "API reference of the IO handlers of the Ibis compute engine."
---

# Ibis IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a compute engine. Every Ibis compute engine registers the handler below, or a subclass of it, for the tables of its database. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.ibis.engine.IbisSQLHandler
<!-- dprint-ignore-end -->
