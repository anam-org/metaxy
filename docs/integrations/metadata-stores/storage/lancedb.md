---
title: "Metaxy + LanceDB"
description: "Learn how to use LanceDB as a Metaxy metadata store."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.lancedb.LanceDBStorageConfig
  lancedb-storage-config:
    kind: config
    class: metaxy.ext.lancedb.LanceDBStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
---

# Metaxy + LanceDB

!!! warning "Experimental"

    This functionality is experimental.

[LanceDB](https://lancedb.github.io/lancedb/) is an vector database built on the Lance columnar format. To use Metaxy with LanceDB, create a [`MetadataStore`][metaxy.MetadataStore] with the [`PolarsComputeEngine`][metaxy.ext.polars.engine.PolarsComputeEngine] and a [`LanceDBStorageConfig`][metaxy.ext.lancedb.LanceDBStorageConfig]. The in-memory Polars engine runs the versioning computations. LanceDB handles schema evolution, transactions, and compaction automatically.

It runs embedded (local directory) or against external storage (object stores, HTTP endpoints, LanceDB Cloud), so you can use the same storage type for local development and cloud workloads.

## Installation

The backend relies on [`lancedb`](https://lancedb.com/), which is shipped with Metaxy's `lancedb` extras.

```shell
pip install 'metaxy[lancedb]'
```

## Usage

```py
from metaxy.ext.lancedb import LanceDBStorageConfig
from metaxy.ext.polars.engine import PolarsComputeEngine

store = mx.MetadataStore(engine=PolarsComputeEngine(), storage=LanceDBStorageConfig(location="/path/to/featuregraph"))
```

LanceDB Cloud databases take their credentials through `connect_kwargs`:

```py
store = mx.MetadataStore(
    engine=PolarsComputeEngine(),
    storage=LanceDBStorageConfig(
        location="db://my-database", connect_kwargs={"api_key": "your-api-key", "region": "us-east-1"}
    ),
)
```

## Storage Targets

Point `location` at any supported URI (`s3://`, `gs://`, `az://`, `db://`, ...) and forward credentials with the platform's native mechanism (environment variables, IAM roles, workload identity, etc.). LanceDB supports local filesystem, S3, GCS, Azure, LanceDB Cloud, and remote HTTP/HTTPS endpoints.

## Storage Layout

All tables are stored within a single LanceDB database at the configured URI location.
Each feature gets its own Lance table.

!!! info "Lance datasets and LanceDB databases"

    A [`MetadataStore`][metaxy.MetadataStore] with [external storage](../../../guide/concepts/external-storage.md) can use two kinds of Lance storage. A [`LanceStorageConfig`](./lance.md) is a directory of Lance datasets on a filesystem or object store. Both the Polars and the DuckDB compute engines can read and write it. A [`LanceDBStorageConfig`][metaxy.ext.polars.handlers.lancedb.LanceDBStorageConfig] is a LanceDB database, which can also be a LanceDB Cloud or Enterprise database. Only the LanceDB client can access it, so it requires the Polars compute engine.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.lancedb
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.lancedb.LanceDBStorageConfig
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

The storage is configured under `storage` in the store configuration:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[stores.dev.storage]
type = "metaxy.ext.lancedb.LanceDBStorageConfig"
location = "/path/to/featuregraph"
```

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage/lancedb/lancedb-storage-config.md"
<!-- dprint-ignore-end -->

## Supported Compute Engines

The following compute engines can read and write this storage:

--8<-- ".generated/integrations/metadata-stores/storage/lancedb/engines.md"
