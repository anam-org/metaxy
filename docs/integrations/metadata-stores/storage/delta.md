---
title: "Metaxy + Delta Lake"
description: "Learn how to use Delta Lake to store Metaxy metadata."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.polars.handlers.delta.DeltaStorageConfig
  delta-storage-config:
    kind: config
    class: metaxy.ext.polars.handlers.delta.DeltaStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
---

# Metaxy + Delta Lake

[Delta Lake](https://delta.io/) is an open-source lakehouse storage format with ACID transactions and schema enforcement. To use Metaxy with Delta Lake, create a [`MetadataStore`][metaxy.MetadataStore] with a [`DeltaStorageConfig`][metaxy.ext.polars.handlers.delta.DeltaStorageConfig]. The store persists metadata as Delta tables. With the [`PolarsComputeEngine`][metaxy.ext.polars.engine.PolarsComputeEngine], versioning computations run in memory with Polars.

It supports the local filesystem and remote object stores.

## Installation

```shell
pip install 'metaxy[delta]'
```

## Usage

```py
from metaxy.ext.polars.engine import PolarsComputeEngine
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig

store = mx.MetadataStore(
    engine=PolarsComputeEngine(),
    storage=DeltaStorageConfig(location="s3://my-bucket/metaxy", storage_options={"AWS_REGION": "us-west-2"}),
)
```

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.handlers.delta
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.polars.handlers.delta.DeltaStorageConfig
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
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "s3://my-bucket/metaxy"

[stores.dev.storage.storage_options]
AWS_REGION = "us-west-2"
```

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage/delta/delta-storage-config.md"
<!-- dprint-ignore-end -->

## Supported Compute Engines

The following compute engines can read and write this storage:

--8<-- ".generated/integrations/metadata-stores/storage/delta/engines.md"
