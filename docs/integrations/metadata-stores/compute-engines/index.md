---
title: "Compute Engines"
description: "Compute engines that run versioning computations and perform I/O for Metaxy metadata stores."
generated:
  child-pages:
    kind: child-pages
---

# Compute Engines

A compute engine runs the versioning computations of a metadata store and reads and writes its storages. Metaxy delegates as much work as possible to the engine: typically the entire [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update] runs in the engine.

There are two kinds of compute engines:

- [**Embedded engines**](./embedded/index.md), such as Polars, DuckDB and Apache DataFusion, run the computations in the Python process and can read and write external [storage formats](../storage-formats/index.md).
- [**Database engines**](./databases/index.md), such as ClickHouse or BigQuery, run the computations on the database server and keep the metadata in the tables of the database.

To add support for another SQL database, extend the [Ibis](./ibis/index.md) compute engine.

Each engine page lists the external storages that the engine supports, if any. An engine with external storages has an IO handlers subpage with the API reference of the handlers that connect the engine to these storages.

## Available Compute Engines

--8<-- ".generated/integrations/metadata-stores/compute-engines/index/child-pages.md"
