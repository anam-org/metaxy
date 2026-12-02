---
title: "Metaxy + Polars"
description: "Learn how to use Polars as the compute engine of a Metaxy metadata store."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.polars.engine.PolarsComputeEngine
---

# Metaxy + Polars

[Polars](https://pola.rs/) is an in-memory DataFrame library. The [`PolarsComputeEngine`][metaxy.ext.polars.engine.PolarsComputeEngine] runs versioning computations in the Python process with Polars, and reads and writes metadata in open storage formats such as [Delta Lake](../../../storage/delta.md) and [Apache Iceberg](../../../storage/iceberg.md). It does not require any infrastructure, so it is a good choice for local development, tests and branch deployments.

The engine has no storage of its own. A store with the Polars engine must be given a [storage](../../../../../guide/concepts/external-storage.md).

## Usage

```py
from metaxy.ext.polars.engine import PolarsComputeEngine
from metaxy.ext.polars.handlers.delta import DeltaStorageConfig

store = mx.MetadataStore(engine=PolarsComputeEngine(), storage=DeltaStorageConfig(location="/path/to/metaxy"))
```

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.engine
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.polars.engine.PolarsComputeEngine
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsComputeEngine"

[stores.dev.storage]
type = "metaxy.ext.polars.handlers.delta.DeltaStorageConfig"
location = "/path/to/metaxy"
```

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.

## Supported Storage

The engine reads and writes the following storages with its default [IO handlers](./io-handlers.md):

--8<-- ".generated/integrations/metadata-stores/compute-engines/embedded/polars/index/storages.md"
