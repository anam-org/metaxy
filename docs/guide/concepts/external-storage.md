---
title: "External Storage"
description: "Keep metadata in object stores and open table formats, and process it with the compute engine of your choice."
---

# External Storage

Metadata does not have to live in the system that processes it. A metadata store can keep its metadata in **external storage**, such as Lance datasets or Delta tables in an object store, while a **compute engine**, such as DuckDB or Polars, reads the metadata, resolves updates and writes the results back.

This is useful in several ways:

- **Open formats on cheap storage.** The metadata stays in an object store, in a format that other tools can read, and versioning still runs in a fast engine.
- **One engine for many locations.** A single store can read from several storages. For example, a development store can write to a local database and read production metadata from an object store. The engine processes all of it lazily.
- **Any storage format.** If Metaxy does not support your storage yet, you can [add support for it](../../examples/custom-metadata-store.md).

## How It Works

A metadata store in Metaxy is built from three parts:

- A **compute engine** ([`ComputeEngine`][metaxy.metadata_store.compute_engine.ComputeEngine]) owns the connection, runs versioning and performs I/O. For example, [`DuckDBEngine`][metaxy.ext.duckdb.engine.DuckDBEngine] runs everything in DuckDB, and [`PolarsEngine`][metaxy.ext.polars.engine.PolarsEngine] runs everything in memory with Polars.
- A **storage** ([`StorageConfig`][metaxy.metadata_store.storage_config.StorageConfig]) describes where the metadata lives and in which format, for example [Lance datasets in an object store][metaxy.ext.lance.LanceStorageConfig] or [SQL tables in a database schema][metaxy.ext.ibis.IbisStorageConfig].
- An **IO handler** ([`IOHandler`][metaxy.metadata_store.io_handler.IOHandler]) knows how one compute engine reads and writes one kind of storage. An **IO reader** ([`IOReader`][metaxy.metadata_store.io_handler.IOReader]) only reads it, so it serves only fallback storages. The compute engines include handlers for the built-in storages, so you only deal with handlers when you [add a storage format](../../examples/custom-metadata-store.md).

Every [`MetadataStore`][metaxy.MetadataStore] is a compute engine with one or more storages. The engine selects the handler for each storage, so you only select the engine and the storages.

## Using External Storage

Give the store a compute engine and a storage. In the example below, DuckDB runs in memory and all metadata lives as Lance datasets on S3:

```py
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.lance import LanceStorageConfig

lance_store = mx.MetadataStore(
    engine=DuckDBEngine(database=":memory:"),
    storage=LanceStorageConfig(location="s3://my-bucket/metaxy"),
)
```

The same store can be configured in `metaxy.toml`. Each part is given by its import path in `type`, and the other keys are passed to its constructor:

```toml title="metaxy.toml"
[stores.prod.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = ":memory:"

[stores.prod.storage]
type = "metaxy.ext.lance.LanceStorageConfig"
location = "s3://my-bucket/metaxy"
```

If no storage is given, the store uses the native storage of the engine, for example the database that `DuckDBEngine` connects to.

The compute engine must be able to read and write every storage of the store. Otherwise, the store fails at construction with [`NoHandlerError`][metaxy.metadata_store.exceptions.NoHandlerError].

!!! example "Built-in engines and storages"

    The DuckDB engine can read and write SQL tables, [DuckLake](../../integrations/metadata-stores/storage-formats/ducklake.md) catalogs and [Lance](../../integrations/metadata-stores/storage-formats/lance.md) datasets. The Polars engine can read and write [Delta Lake](../../integrations/metadata-stores/storage-formats/delta.md), [Apache Iceberg](../../integrations/metadata-stores/storage-formats/iceberg.md), [Lance](../../integrations/metadata-stores/storage-formats/lance.md) and [LanceDB](../../integrations/metadata-stores/storage-formats/lancedb.md). Each [compute engine](../../integrations/metadata-stores/compute-engines/index.md) page lists all the storages that the engine supports.

## Fallback Storages

A store has one primary storage and any number of fallback storages. All writes, deletes and drops go to the primary storage. A feature is read from the first storage that has it, starting with the primary storage.

For example, a development store can write to a local DuckDB database and read the features that it does not have from production metadata on S3:

```py
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.ibis import IbisStorageConfig
from metaxy.ext.lance import LanceStorageConfig

dev_store = mx.MetadataStore(
    engine=DuckDBEngine(database="metadata.duckdb"),
    storage=IbisStorageConfig(database="dev"),
    fallback_storage=[LanceStorageConfig(location="s3://my-bucket/prod")],
)
```

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = "metadata.duckdb"

[stores.dev.storage]
type = "metaxy.ext.ibis.IbisStorageConfig"
database = "dev"

[[stores.dev.fallback_storage]]
type = "metaxy.ext.lance.LanceStorageConfig"
location = "s3://my-bucket/prod"
```

!!! tip "Fallback storages and fallback stores"

    [Fallback stores](./metadata-stores.md#fallback-stores) are separate metadata stores, each with its own engine. Fallback storages share the engine of the store, so data from them stays lazy and can be joined in the engine without being collected first.
