---
title: "Metaxy + Apache Iceberg"
description: "Learn how to use Apache Iceberg to store Metaxy metadata."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig
  iceberg-storage-config:
    kind: config
    class: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
---

# Metaxy + Apache Iceberg

[Apache Iceberg](https://iceberg.apache.org/) is an open table format for large analytic datasets supporting ACID transactions and schema evolution. To read and write Metaxy metadata from and to Iceberg tables, create a [`MetadataStore`][metaxy.MetadataStore] with an [`IcebergStorageConfig`][metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig]. The storage is built on top of [PyIceberg](https://py.iceberg.apache.org/). With the [`PolarsComputeEngine`][metaxy.ext.polars.engine.PolarsComputeEngine], versioning computations run in memory with Polars.

!!! note
    By default, the storage uses a SQLite-backed SQL catalog for local development. You can configure any PyIceberg-supported catalog (REST, Glue, Hive) with [`catalog_properties`](#metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig.catalog_properties).

## Installation

```shell
pip install 'metaxy[iceberg]'
```

## Usage

```py
from metaxy.ext.polars.engine import PolarsComputeEngine
from metaxy.ext.polars.handlers.iceberg import IcebergStorageConfig

store = mx.MetadataStore(
    engine=PolarsComputeEngine(),
    storage=IcebergStorageConfig(
        location="s3://my-bucket/warehouse", namespace="ml_features", catalog_properties={"type": "glue"}
    ),
)
```

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.handlers.iceberg
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig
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
type = "metaxy.ext.polars.handlers.iceberg.IcebergStorageConfig"
location = "/path/to/warehouse"
namespace = "metaxy"

[stores.dev.storage.catalog_properties]
type = "sql"
```

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage/iceberg/iceberg-storage-config.md"
<!-- dprint-ignore-end -->

## Supported Compute Engines

The following compute engines can read and write this storage:

--8<-- ".generated/integrations/metadata-stores/storage/iceberg/engines.md"
