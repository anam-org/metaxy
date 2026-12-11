---
title: "Query Engines"
description: "Query engines that run versioning computations and perform I/O for Metaxy metadata stores."
generated:
  child-pages:
    kind: child-pages
---

# Query Engines

A query engine runs the versioning computations of a metadata store and reads and writes its storages. Metaxy delegates as much work as possible to the engine: typically the entire [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update] runs in the engine.

There are two kinds of query engines:

- [**Embedded engines**](./embedded/index.md), such as Polars, DuckDB and Apache DataFusion, run the computations in the Python process and can read and write external [storage formats](../storage-formats/index.md).
- [**Database engines**](./databases/index.md), such as ClickHouse or BigQuery, run the computations on the database server and keep the metadata in the tables of the database.

To add support for another SQL database, extend the [Ibis](./ibis/index.md) query engine.

Each engine page lists the external storages that the engine supports, if any. An engine with external storages has a connectors subpage with the API reference of the connectors that connect the engine to these storages.

## Available Query Engines

--8<-- ".generated/integrations/metadata-stores/query-engines/index/child-pages.md"
