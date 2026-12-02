---
title: "Ibis IO Handlers"
description: "API reference of the IO handlers of the Ibis compute engines."
---

# Ibis IO Handlers

An [IO handler][metaxy.metadata_store.io_handler.IOHandler] reads and writes one kind of storage through the connection of a compute engine. Every Ibis engine registers the handler below by default, and the SQL handlers of the built-in engines extend it. Learn more about IO handlers in [Implementing a Custom Metadata Store](../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.ibis.handlers.native.IbisTableHandler
<!-- dprint-ignore-end -->
