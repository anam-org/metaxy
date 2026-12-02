---
title: "Metaxy + Lance"
description: "Learn how to store Metaxy metadata in Lance datasets."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.lance.LanceStorageConfig
  lance-storage-config:
    kind: config
    class: metaxy.ext.lance.LanceStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
---

# Metaxy + Lance

[Lance](https://lance.org/) is a columnar data format for multimodal AI data. A [`LanceStorageConfig`][metaxy.ext.lance.LanceStorageConfig] stores each feature as a Lance dataset in a directory on the local filesystem or in an object store.

The Lance datasets can be read and written by several compute engines. To store metadata in a LanceDB database, for example LanceDB Cloud, use [LanceDB](./lancedb.md) instead.

## Installation

The DuckDB engine loads its `lance` extension, so it needs no extra Python packages. The Polars engine uses the `lance` package from Metaxy's `lance` extras:

```shell
pip install 'metaxy[lance]'
```

## Usage

```py
from metaxy.ext.duckdb.engine import DuckDBEngine
from metaxy.ext.lance import LanceStorageConfig

store = mx.MetadataStore(
    engine=DuckDBEngine(database=":memory:"),
    storage=LanceStorageConfig(location="/path/to/metaxy"),
)
```

--8<-- ".generated/integrations/metadata-stores/storage-formats/lance/engines.md"

## Configuration

The storage is configured under `storage` in the store configuration:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = ":memory:"

[stores.dev.storage]
type = "metaxy.ext.lance.LanceStorageConfig"
location = "s3://my-bucket/metaxy"
```

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage-formats/lance/lance-storage-config.md"
<!-- dprint-ignore-end -->
