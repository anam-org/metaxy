---
title: "Metaxy + Dagster"
description: "Dagster integration for Metaxy."
---

# Metaxy + Dagster

Metaxy's dependency system has been originally inspired by [Dagster](https://dagster.io/).

Because of this, Metaxy code can be naturally composed with Dagster code, Metaxy concepts map directly into Dagster concepts, and the provided [`@metaxify`][metaxy.ext.dagster.metaxify.metaxify] decorator makes this process effortless.

The only step that has to be taken in order to inject Metaxy into Dagster assets is to associate the Dagster asset with the Metaxy feature.

Unleash the full power of `@metaxify` on Dagster!

<!-- dprint-ignore-start -->
!!! example

    Set the well-known `"metaxy/feature"` key (1):
    { .annotate }

    1. :man_raising_hand: point it to... the Metaxy feature key!

    ```python
    import dagster as dg
    import metaxy as mx
    import metaxy.ext.dagster as mxd


    class MyMetaxyFeature(mx.BaseFeature, spec=mx.FeatureSpec(key="my/metaxy/feature", id_columns=["id"])):
        id: str

    @mxd.metaxify()
    @dg.asset(metadata={"metaxy/feature": "my/metaxy/feature"})
    def my_asset():
        pass
    ```
<!-- dprint-ignore-end -->

`@metaxify` will take care of injecting information (such as asset dependencies or metadata) from the Metaxy feature to the Dagster asset.
Learn more about `@metaxify` (with example screenshots) [here](metaxify.md).

## What's in the box

This integration provides:

- [`metaxify`][metaxy.ext.dagster.metaxify.metaxify] - a decorator that enriches Dagster asset definitions with Metaxy information such as upstream dependencies, description, metadata, code version, table schema, column lineage, and so on. More info and some screenshots [here](metaxify.md).

- [`MetaxyIOManager`][metaxy.ext.dagster.io_manager.MetaxyIOManager] - an IO manager that reads and writes Dagster assets that are Metaxy features and logs useful runtime metadata.

- [`MetaxyStoreFromConfigResource`][metaxy.ext.dagster.MetaxyStoreFromConfigResource] - a resource that provides access to [`MetadataStore`][metaxy.MetadataStore]

- [`generate_materialize_results`][metaxy.ext.dagster.utils.generate_materialize_results] / [`generate_observe_results`][metaxy.ext.dagster.utils.generate_observe_results] - generators for yielding `dagster.MaterializeResult` or `dagster.ObserveResult` events from Dagster assets (and multi-assets), with automatic topological ordering, partition filtering, logging row counts, and setting [Dagster data versions](https://docs.dagster.io/guides/build/assets/asset-versioning-and-caching#step-three-computing-your-own-data-versions).

- [`observable_metaxy_asset`][metaxy.ext.dagster.observable.observable_metaxy_asset] - a decorator that creates observable source assets for monitoring external Metaxy features.

## Quick Start

### 1. Define Metaxy Features

<!-- dprint-ignore-start -->
```python {title="defs.py"}
--8<-- "example-dagster/src/example_dagster/definitions.py:feature-definitions"
```
<!-- dprint-ignore-end -->

### 2. Define Dagster Assets

<!-- dprint-ignore-start -->
!!! example "Root Asset"

    Let's define an asset that doesn't have any upstream Metaxy features.

    ```python {title="defs.py"}
    --8<-- "example-dagster/src/example_dagster/definitions.py:root-asset"
    ```
<!-- dprint-ignore-end -->

<!-- dprint-ignore-start -->
!!! example "Downstream Asset"

    ```py {title="defs.py"}
    --8<-- "example-dagster/src/example_dagster/definitions.py:downstream-asset"
    ```
<!-- dprint-ignore-end -->

<!-- dprint-ignore-start -->
!!! example "Non-Metaxy Downstream Asset"

    ```py
    --8<-- "example-dagster/src/example_dagster/definitions.py:non-metaxy-downstream"
    ```
<!-- dprint-ignore-end -->

### 3. Create Dagster Definitions

<!-- dprint-ignore-start -->
```py {title="defs.py"}
--8<--  "example-dagster/src/example_dagster/definitions.py:dagster-definitions"
```
<!-- dprint-ignore-end -->

1. This loads Metaxy configuration and feature definitions

### 4. Start Dagster

```bash
dg dev -f defs.py
```

Materialize your assets and let Metaxy take care of state and versioning!

## Partitions

Give a Dagster asset a `partitions_def`, and give its feature [partitions](/guide/concepts/metadata-stores.md#partitioning). Metaxy then reads and reports only the partitions of the current run.

### Partition keys select rows of the matching feature partition

Metaxy matches each Dagster partition dimension to a feature partition:

- A single-dimension `partitions_def` matches the feature's only partition.
- Each dimension of a `MultiPartitionsDefinition` matches the feature partition with the same name.

A static partition key selects the rows whose partition column equals the key. A time window partition key selects the rows whose partition column is in the window. Metaxy converts the window to the type of the column:

- A date column selects the dates of the window in the time zone of the partitions definition. A window that is not whole days raises an error.
- A timestamp column with a time zone selects the same instants in that time zone.
- A timestamp column without a time zone holds local times in the time zone of the partitions definition.

<!-- dprint-ignore-start -->
!!! example

    ```python
    from datetime import datetime


    class Recording(
        mx.BaseFeature,
        spec=mx.FeatureSpec(
            key="recording",
            id_columns=["recording_id"],
            partitions=["dataset", mx.Partition(name="day", column="recorded_at", transform="day")],
        ),
    ):
        recording_id: str
        dataset: str
        recorded_at: datetime


    partitions_def = dg.MultiPartitionsDefinition(
        {
            "dataset": dg.StaticPartitionsDefinition(["a", "b"]),
            "day": dg.DailyPartitionsDefinition("2026-01-01"),
        }
    )
    ```
<!-- dprint-ignore-end -->

Metaxy applies the filters before it deduplicates the feature's metadata. The query engine then reads only the selected partitions.

### Assets can be partitioned differently from their features

The table shows what Metaxy reads for each combination:

| Asset `partitions_def` | Feature partitions | Result |
| --- | --- | --- |
| None | Any | All rows |
| Any | None | All rows, or the rows that `"partition_by"` selects |
| `MultiPartitionsDefinition` with fewer dimensions than the feature has partitions | Several | The rows that the matching partitions select |
| Single dimension | Several | An error, unless the asset sets `"partition_by"` |
| A dimension with no feature partition of the same name | One or more | An error, unless the asset sets `"partition_by"` |

Metaxy does not filter an input that loads all partitions of an upstream asset. For example, an asset without partitions can combine all datasets of a feature partitioned by `dataset`.

### Filter a column with `partition_by`

To filter a column instead of the feature's partitions, set the `"partition_by"` asset metadata to the column name. Metaxy selects the rows where the column equals the partition key. Use `"partition_by"` only with single-dimension partitions, because a multi-dimension partition key holds all dimensions in one string.

<!-- dprint-ignore-start -->
!!! example

    The `Recording` feature above has the partitions `dataset` and `day`. This asset runs once per dataset:

    ```python
    @dg.asset(
        metadata={"metaxy/feature": "recording", "partition_by": "dataset"},
        partitions_def=dg.StaticPartitionsDefinition(["a", "b"]),
    )
    def recording(): ...
    ```
<!-- dprint-ignore-end -->

## Observable Source Assets

Use [`observable_metaxy_asset`][metaxy.ext.dagster.observable.observable_metaxy_asset] to create observable source assets that monitor external Metaxy features.
This is useful when Metaxy features are populated outside of Dagster (e.g., by external pipelines) and you want Dagster to track their data versions.

<!-- dprint-ignore-start -->
!!! example "Basic Observable Asset"

    ```python
    import narwhals as nw


    class ExternalFeature(mx.BaseFeature, spec=mx.FeatureSpec(key="external/feature", id_columns=["id"])):
        id: str

    @mxd.observable_metaxy_asset(key="dagster/asset/key", feature="external/feature")
    def external_data(context, store: dg.ResourceParam[mx.MetadataStore], lazy_df: nw.LazyFrame):
        # build a custom metadata dict
        metadata = {"row_count": lazy_df.collect().shape[0]}
        return metadata
    ```
<!-- dprint-ignore-end -->

The observation automatically tracks:

- **Data version**: Uses `mean(metaxy_created_at)` to detect both additions and deletions
- **Row count**: Logged as `dagster/row_count` metadata

## Deletion workflows with Dagster ops

The Dagster integration provides a `delete` op:

```python
store = mxd.MetaxyStoreFromConfigResource(name="default")

# Define a job with the delete op
@dg.job
def cleanup_job():
    mxd.delete()


defs = dg.Definitions(
    jobs=[cleanup_job],
    resources={"metaxy_store": store},
)
```

`filters` is a list of SQL WHERE clause strings (e.g., `["status = 'inactive'", "age > 18"]`) that are parsed into Narwhals expressions. Multiple filters are combined with AND logic. See the [filter expressions guide](/guide/concepts/filters.md) for supported syntax.
Set `soft=False` to physically remove rows.

## Reference

- [API](api.md)
- Dagster [docs](https://docs.dagster.io/)
