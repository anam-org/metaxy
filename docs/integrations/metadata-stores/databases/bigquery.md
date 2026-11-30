---
title: "Metaxy + BigQuery"
description: "Learn how to use BigQuery as a Metaxy metadata store."
generated:
  bigquery-metadata-store-config:
    kind: config
    class: metaxy.ext.bigquery.BigQueryMetadataStoreConfig
    path_prefix: stores.dev.config
    header_level: 3
---

# Metaxy + BigQuery

!!! warning "Experimental"

    This functionality is experimental.

[BigQuery](https://cloud.google.com/bigquery) is a serverless data warehouse managed by Google Cloud. To use Metaxy with BigQuery, configure [`BigQueryMetadataStore`][metaxy.ext.bigquery.BigQueryMetadataStore]. Versioning computations run natively in BigQuery.

## Installation

```shell
pip install 'metaxy[bigquery]'
```

## Partitioning

BigQuery partitions a table by one date or timestamp expression. A feature stored in BigQuery can have at most one [partition](../../../guide/concepts/metadata-stores.md#partitioning), and its column must be a `DATE`, `DATETIME`, or `TIMESTAMP` column. `DATE` columns support the `"identity"`, `"day"`, `"month"`, and `"year"` transforms. Timestamp columns support every transform except `"identity"`.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.bigquery
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.bigquery.BigQueryMetadataStore
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/databases/bigquery/bigquery-metadata-store-config.md"
<!-- dprint-ignore-end -->
