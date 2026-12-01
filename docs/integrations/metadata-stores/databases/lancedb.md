---
title: "Metaxy + LanceDB"
description: "Learn how to use LanceDB as a Metaxy metadata store."
generated:
  lancedb-metadata-store-config:
    kind: config
    class: metaxy.ext.lancedb.LanceDBMetadataStoreConfig
    path_prefix: stores.dev.config
    header_level: 3
---

# Metaxy + LanceDB

!!! warning "Experimental"

    This functionality is experimental.

[LanceDB](https://lancedb.github.io/lancedb/) is an vector database built on the Lance columnar format. To use Metaxy with LanceDB, configure [`LanceDBMetadataStore`][metaxy.ext.lancedb.LanceDBMetadataStore]. It uses the in-memory Polars engine for versioning computations. LanceDB handles schema evolution, transactions, and compaction automatically.

It runs embedded (local directory) or against external storage (object stores, HTTP endpoints, LanceDB Cloud), so you can use the same store type for local development and cloud workloads.

## Installation

The backend relies on [`lancedb`](https://lancedb.com/), which is shipped with Metaxy's `lancedb` extras.

```shell
pip install 'metaxy[lancedb]'
```

## Storage Targets

Point `uri` at any supported URI (`s3://`, `gs://`, `az://`, `db://`, ...) and forward credentials with the platform's native mechanism (environment variables, IAM roles, workload identity, etc.). LanceDB supports local filesystem, S3, GCS, Azure, LanceDB Cloud, and remote HTTP/HTTPS endpoints.

## Storage Layout

All tables are stored within a single LanceDB database at the configured URI location.
Each feature gets its own Lance table.

!!! info "Lance datasets and LanceDB databases"

    A [`MetadataStore`][metaxy.MetadataStore] with [external storage](../../../guide/concepts/external-storage.md) can use two kinds of Lance storage. A [`LanceStorageConfig`][metaxy.ext.lance.LanceStorageConfig] is a directory of Lance datasets on a filesystem or object store. Both the Polars and the DuckDB compute engines can read and write it. A [`LanceDBStorageConfig`][metaxy.ext.polars.handlers.lancedb.LanceDBStorageConfig] is a LanceDB database, which can also be a LanceDB Cloud or Enterprise database. Only the LanceDB client can access it, so it requires the Polars compute engine. `LanceDBMetadataStore` uses a `LanceDBStorageConfig`.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.lancedb
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.lancedb.LanceDBMetadataStore
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/databases/lancedb/lancedb-metadata-store-config.md"
<!-- dprint-ignore-end -->
