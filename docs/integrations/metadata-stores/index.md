---
title: "Metadata Store Integrations"
description: "Available compute engines and storage formats for Metaxy metadata stores."
---

# Metadata Stores

A [`MetadataStore`][metaxy.MetadataStore] is composed of two parts:

- A [**compute engine**](./compute-engines/index.md) runs the versioning computations and performs I/O. Metaxy delegates all versioning computations to the engine as much as possible. (1)
  { .annotate }

  1. :fire: Typically (1) the entire [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update] can be executed by the engine!
     {.annotate}

     1. Except the cases enumerated in [../../guide/concepts/metadata-stores.md]

- A [**storage format**](./storage-formats/index.md) describes in which format and where the metadata lives. A store without an explicit storage uses the native storage of its engine, for example the tables of the database that the engine connects to.

An engine supports a storage if one of its IO handlers can read and write it. Each engine page lists the external storages it supports, if any, and each storage format page lists the engines that can read and write it. Learn more in [External Storage](../../guide/concepts/external-storage.md).

!!! warning

    Metaxy does not handle infrastructure setup. Make sure to have large tables partitioned as appropriate for your use case.

## Choosing the Right Metadata Store

Database engines are typically more performant, but require additional infrastructure and maintenance.

For **production** environments that need to handle **big metadata** volumes, consider a database engine.

!!! example

    [ClickHouse](./compute-engines/databases/clickhouse/index.md) is an excellent choice for a production metadata store.

For development, testing, branch deployments, and other scenarios where you want to keep things simple, consider an embedded engine with a storage format that needs no infrastructure.

!!! example

    The [Polars](./compute-engines/embedded/polars/index.md) engine with [Delta Lake](./storage-formats/delta.md) storage is an excellent choice for a metadata store with no infrastructure requirements.

!!! warning

    Not all metadata stores support parallel writes.
    For example, using DuckDB with files requires [application level work-arounds](https://duckdb.org/docs/stable/connect/concurrency#writing-to-duckdb-from-multiple-processes).

## Reference

- Learn more about [using metadata stores](../../guide/concepts/metadata-stores.md)
