---
title: "Storage"
description: "Storage formats and locations that Metaxy metadata stores can keep metadata in."
generated:
  child-pages:
    kind: child-pages
---

# Storage

A storage describes where a metadata store keeps its metadata and in which format, for example Delta tables in an object store or the tables of a SQL database. A [compute engine](../compute-engines/index.md) reads and writes the storage. Learn more in [External Storage](../../../guide/concepts/external-storage.md).

Each storage page lists the compute engines that support the storage.

!!! success "Recommended"

    [Delta Lake](./delta.md) with the [Polars](../compute-engines/embedded/polars/index.md) compute engine is an excellent choice for a metadata store with no infrastructure requirements.

## Available Storage

--8<-- ".generated/integrations/metadata-stores/storage/index/child-pages.md"
