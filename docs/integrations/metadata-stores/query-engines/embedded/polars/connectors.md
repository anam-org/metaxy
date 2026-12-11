---
title: "Polars Connectors"
description: "API reference of the connectors of the Polars query engine."
---

# Polars Connectors

A [connector][metaxy.metadata_store.connector.Connector] reads and writes one kind of storage through the connection of a query engine. The engine registers the connectors below by default. Learn more about connectors in [Implementing a Custom Metadata Store](../../../../../examples/custom-metadata-store.md).

<!-- dprint-ignore-start -->
::: metaxy.ext.polars.connectors.delta.PolarsDeltaConnector
    options:
      members: false

::: metaxy.ext.polars.connectors.iceberg.PolarsIcebergConnector
    options:
      members: false

::: metaxy.ext.polars.connectors.lance.PolarsLanceConnector
    options:
      members: false

::: metaxy.ext.polars.connectors.lancedb.PolarsLanceDBConnector
    options:
      members: false
<!-- dprint-ignore-end -->
