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
    show_root_heading: true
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

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.lance
    options:
      members: false
      show_root_heading: true
      heading_level: 2

--8<-- ".generated/integrations/metadata-stores/storage-formats/lance/lance-storage-config.md"
<!-- dprint-ignore-end -->
