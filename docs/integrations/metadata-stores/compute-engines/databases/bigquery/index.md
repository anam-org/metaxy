---
title: "Metaxy + BigQuery"
description: "Learn how to use BigQuery as a Metaxy metadata store."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.bigquery.engine.BigQueryEngine
  engine-config:
    kind: config
    class: metaxy.ext.bigquery.engine.BigQueryEngine
    path_prefix: stores.dev.engine
    header_level: 3
    exclude_fields: [credentials]
---

# Metaxy + BigQuery

!!! warning "Experimental"

    This functionality is experimental.

[BigQuery](https://cloud.google.com/bigquery) is a serverless data warehouse managed by Google Cloud. To use Metaxy with BigQuery, create a [`MetadataStore`][metaxy.MetadataStore] with the [`BigQueryEngine`][metaxy.ext.bigquery.engine.BigQueryEngine] compute engine. Versioning computations run natively in BigQuery.

## Installation

```shell
pip install 'metaxy[bigquery]'
```

## Usage

The engine stores feature tables in a BigQuery dataset. Credentials can come from the environment, from a service account file, or from a credentials object:

<!-- skip next -->
```py
from metaxy.ext.bigquery import BigQueryEngine

store = mx.MetadataStore(
    engine=BigQueryEngine(
        project_id="my-project",
        dataset_id="my_dataset",
        credentials_path="/path/to/service-account.json",
    )
)
```

## Partitioning

BigQuery partitions a table by one date or timestamp expression. A feature stored in BigQuery can have at most one [partition](../../../../../guide/concepts/metadata-stores.md#partitioning), and its column must be a `DATE`, `DATETIME`, or `TIMESTAMP` column. `DATE` columns support the `"identity"`, `"day"`, `"month"`, and `"year"` transforms. Timestamp columns support every transform except `"identity"`.

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/bigquery/index/storages.md"

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.bigquery
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.bigquery.engine.BigQueryEngine
    options:
      members: false
      heading_level: 3

::: metaxy.ext.bigquery.handlers.native.BigQueryTableHandler
    options:
      members: false
      heading_level: 3
<!-- dprint-ignore-end -->

## Configuration

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.bigquery.engine.BigQueryEngine"
project_id = "my-project"
dataset_id = "my_dataset"
credentials_path = "/path/to/service-account.json"
```

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/bigquery/index/engine-config.md"

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.
