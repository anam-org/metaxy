---
title: "Metaxy + Delta Lake"
description: "Learn how to use Delta Lake to store Metaxy metadata."
generated:
  delta-metadata-store-config:
    kind: config
    class: metaxy.ext.polars.handlers.delta.DeltaMetadataStoreConfig
    path_prefix: stores.dev.config
    header_level: 3
---

# Metaxy + Delta Lake

[Delta Lake](https://delta.io/) is an open-source lakehouse storage format with ACID transactions and schema enforcement. To use Metaxy with Delta Lake, configure [`DeltaMetadataStore`][metaxy.ext.polars.handlers.delta.DeltaMetadataStore]. It persists metadata as Delta tables and uses an in-memory Polars engine for versioning computations.

It supports the local filesystem and remote object stores.

## Installation

```shell
pip install 'metaxy[delta]'
```

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.handlers.delta
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.polars.handlers.delta.DeltaMetadataStore
    options:
      members: false
      heading_level: 2
<!-- dprint-ignore-end -->

## Configuration

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage/delta/delta-metadata-store-config.md"
<!-- dprint-ignore-end -->
