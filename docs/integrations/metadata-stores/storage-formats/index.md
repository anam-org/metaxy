---
title: "Storage Formats"
description: "Storage formats that Metaxy metadata stores can keep metadata in."
generated:
  child-pages:
    kind: child-pages
---

# Storage Formats

A storage format describes in which format and where a metadata store keeps its metadata, for example Delta tables in an object store or the tables of a SQL database. A [compute engine](../compute-engines/index.md) reads and writes it. Learn more in [External Storage](../../../guide/concepts/external-storage.md).

Each storage format page lists the compute engines that can read and write it.

!!! success "Recommended"

    [Delta Lake](./delta.md) with the [Polars](../compute-engines/embedded/polars/index.md) compute engine is an excellent choice for a metadata store with no infrastructure requirements.

## Available Storage Formats

--8<-- ".generated/integrations/metadata-stores/storage-formats/index/child-pages.md"
