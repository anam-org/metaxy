---
title: "Metadata Stores"
description: "Learn how to use Metadata Stores."
---

# Metadata Stores

Metaxy abstracts interactions with metadata stored in external systems such as databases, files, or object stores, through a unified interface: [`MetadataStore`][metaxy.MetadataStore]. `MetadataStore` is implemented to satisfy [storage design choices](../../metaxy/design.md#storage).

Every metadata store is a `MetadataStore` built from a **query engine**, which runs versioning and performs I/O, and a **storage**, which describes where the metadata lives. For example, the DuckDB engine stores metadata in its database, and the Polars engine can store it in Delta tables. Learn more in [External Storage](./external-storage.md).

All operations with metadata stores may reference features as one of the supported [syntactic sugar](./syntactic-sugar.md#features) alternatives. In practice, it is typically convenient to either use feature classes or stringified feature keys.

Metadata accept [Narwhals-compatible](https://narwhals-dev.github.io/narwhals/) dataframes and return Narwhals dataframes. In practice, we have tested Metaxy with Pandas, Polars and Ibis dataframes.

## Instantiation

There are generally two ways to create a `MetadataStore`. We are going to demonstrate both with [DeltaLake](../../integrations/metadata-stores/storage-formats/delta.md) as an example.

<!-- dprint-ignore-start -->

<div class="annotate" markdown>

1. Using the Python API directly:

    ```py
    from metaxy.ext.polars.engine import PolarsEngine
    from metaxy.ext.delta import DeltaStorage

    store = mx.MetadataStore(
        engine=PolarsEngine(),
        storage=DeltaStorage(location="/path/to/directory"),
    )
    ```

2. Via Metaxy [configuration](../../reference/configuration.md):

    First, create a `metaxy.toml` file:

    ```toml title="metaxy.toml"
    [stores.dev.engine]
    type = "metaxy.ext.polars.engine.PolarsEngine"

    [stores.dev.storage]
    type = "metaxy.ext.delta.DeltaStorage"
    location = "/path/to/directory"
    ```

    Now the metadata store can be constructed from a [`MetaxyConfig`][metaxy.MetaxyConfig] instance.

    === "Metaxy Already Initialized"

        ```py
        import metaxy as mx

        config = mx.MetaxyConfig.get()
        store = config.get_store("dev")
        ```

    === "With Metaxy Initialization"
        <!-- skip next -->
        ```py
        import metaxy as mx

        config = mx.init()
        store = config.get_store("dev")
        ```


</div>

<!-- dprint-ignore-end -->

Now the `store` is ready to be used. We'll also assume there is a `MyFeature` [feature class](/guide/concepts/definitions/features.md) (1) prepared.
{ .annotate }

1. with `"my/feature"` key

## Writing Metadata

In order to write metadata to a metadata store, you can use the [`MetadataStore.write`][metaxy.MetadataStore.write] method:

!!! example

    ```py
    with store.open("w"):
        store.write(MyFeature, df)
    ```

Subsequent writes effectively overwrite the previous metadata, while actually [appending](../../metaxy/design.md#metadata-operations) rows to the same table.

--8<-- "flushing-metadata.md"

## Reading Metadata

Metadata can be retrieved using the [`MetadataStore.read`][metaxy.MetadataStore.read] method:

!!! example

    ```py
    with store.open("w"):
        df = store.write("my/feature", df)  # string keys work as well

    with store:
        df = store.read("my/feature")
    ```

By default, Metaxy drops historical records with the same feature version, which makes the `write`-`read` sequence idempotent for an outside observer.

## Partitioning

Set `partitions` in a [`FeatureSpec`][metaxy.FeatureSpec] to store the feature in partitioned tables.

Each [`Partition`][metaxy.Partition] has a `name`, a `column`, and a `transform`. The transform derives the partition value from the column. `"identity"` uses the value as it is. `"year"`, `"month"`, `"day"`, and `"hour"` truncate a date or timestamp. A string is an identity partition on the column with that name.

!!! example

    <!-- skip next -->
    ```py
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
    ```

!!! note "Store support"

    Stores with native partitioning create partitioned tables. For example, Iceberg supports every transform, Delta Lake supports only `"identity"`, and LanceDB has no partitioned tables.

Filters on partition columns in [`MetadataStore.read`][metaxy.MetadataStore.read] read only the matching partitions. For example, `store.read(Recording, filters=[nw.col("dataset") == "a"])` skips the tables' other `dataset` partitions.

!!! warning "Partition columns must not change"

    All rows of a sample must have the same values in the partition columns. Metaxy does not check this. If a sample's partition column changes, reads return one row of the sample for each value.

## Resolving Incremental Updates

Increments can be computed using the [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update] method:

!!! example

    <!-- skip next -->
    ```py
    with store.open("w"):
        inc = store.resolve_update("my/feature")
    ```

The returned [`Increment`][metaxy.Increment] (or [`LazyIncrement`][metaxy.LazyIncrement]) holds fresh samples that haven't been processed yet, stale samples which require to be processed again, and orphaned samples which are no longer present in upstream features and may be deleted.

!!! tip annotate

    Root features (1) require the `samples` argument to be set as well, since Metaxy would not be able to load upstream metadata automatically.

1. features that do not have upstream features

It is up to the caller to decide how to handle the processing and potential deletion of orphaned samples.

Once processing is complete, the caller is expected to call `MetadataStore.write` to record metadata about the processed samples.

### Custom staleness conditions

By default, `resolve_update` only marks samples as stale when their upstream provenance has changed. The `staleness_predicates` parameter allows marking additional records as stale based on arbitrary conditions.
This is useful for forcing reprocessing after a bug fix that affected *metadata* (1), backfilling records that were processed with incomplete data, or invalidating samples that meet certain quality criteria.
{ .annotate }

1. and not *data*, because in this case you should be changing the feature version

Predicates are [Narwhals](https://narwhals-dev.github.io/narwhals/) expressions evaluated against stored metadata. When multiple predicates are provided, a sample is considered stale if it matches any of them.

!!! example "Reprocess failed or incomplete samples"

    <!-- skip next -->
    ```py
    import narwhals as nw

    with store.open("w"):
        inc = store.resolve_update(
            "my/feature",
            staleness_predicates=[
                nw.col("status") == "failed",
                nw.col("embedding_dim").is_null(),
            ],
        )
    ```

    Any record where `status` is `"failed"` **or** `embedding` is null will appear in `inc.stale`, even if its upstream provenance has not changed.

!!! tip "Where are increments computed?"

  Learn more [here](../../metaxy/design.md#compute).

!!! tip "How are increments computed?"

    Learn more [here](./versioning.md).

## Deleting Metadata

To delete rows from a metadata store, call [`MetadataStore.delete`][metaxy.MetadataStore.delete] and provide conditions to identify rows to be deleted:

```py
from datetime import datetime, timedelta, timezone

import narwhals as nw

with store.open("w"):
    store.delete(
        MyFeature,
        filters=[nw.col("metaxy_created_at") < datetime.now(timezone.utc) - timedelta(days=30)],
    )
```

Metaxy supports two deletion modes: **soft deletes** that only mark records as deleted, and **hard deletes** that physically remove records from storage.
Soft deletion is enabled by default.

### Soft deletes

Soft deletes mark records as deleted without physically removing them. This is achieved by appending new rows with `metaxy_deleted_at` [system column](../../reference/system-columns.md) set to the deletion timestamp. These records are still available and can be queried for if needed.

By default, [`MetadataStore.read`][metaxy.MetadataStore.read] filters out soft-deleted records. In order to disable this filtering, set `include_soft_deleted` to `True`:

```python
import narwhals as nw

with store.open("w"):
    store.delete(
        MyFeature,
        filters=nw.col("status") == "pending",
    )

with store:
    active = store.read(MyFeature)
    all_rows = store.read(MyFeature, include_soft_deleted=True)
```

### Hard deletes

Hard deletes permanently remove rows from storage and can be enabled by setting `soft` to `False`:

```python
import narwhals as nw

with store.open("w"):
    store.delete(
        MyFeature,
        filters=nw.col("quality") < 0.8,
        soft=False,
    )
```

### Deleting metadata from CLI

It is possible to delete metadata from the command line:

```bash
# Soft delete by default
metaxy metadata delete --feature predictions --filter "confidence < 0.3"

# Hard delete
metaxy metadata delete --feature predictions --filter "created_at < '2024-01-01'" --soft=false
```

Learn more in the [CLI reference](../../reference/cli.md#metaxy-metadata-delete)

## Rebasing Metadata Versions

When a feature definition changes but the underlying computation stays the same (e.g., dependency graph refactoring, field renaming, code reorganization), existing metadata can be rebased onto the new feature version using [`MetadataStore.rebase`][metaxy.MetadataStore.rebase]. This recalculates provenance based on the target feature graph while preserving all user data columns.

`rebase` takes a dataframe of existing metadata, typically acquired with [`MetadataStore.read`][metaxy.MetadataStore.read] (1). The returned frame includes the target feature and project version columns, so pass `preserve_feature_version=True` to [`MetadataStore.write`][metaxy.MetadataStore.write] to retain them.
{ .annotate }

1. With non-default version filtering. See an example below.

!!! example

    <!-- skip next -->
    ```py
    from metaxy.models.constants import METAXY_FEATURE_VERSION

    with store.open("w"):
        existing = store.read(
            "example/child",
            with_feature_history=True,
            # an older feature version to be rebased
            filters=[nw.col(METAXY_FEATURE_VERSION) == "abc123"],
        )
        rebased = store.rebase(
            "example/child",
            existing,
            to_feature_version="def456",  # new feature version
        )
        store.write("example/child", rebased, preserve_feature_version=True)
    ```

Rebasing is also available as a CLI command with simplified options:

```console
$ metaxy metadata rebase example/child --from abc123 --to def456
```

!!! tip

    Use `--dry-run` to preview how many rows would be affected without writing the result.

## Fallback Stores

Metaxy metadata stores can be configured to pull missing metadata from another store. This is very useful for local and testing workflows, because it allows to avoid materializing the entire data pipeline locally.
Instead, Metaxy stores can automatically pull missing metadata from production.

Example Metaxy configuration:

```toml title="metaxy.toml"
[stores.dev]
fallback_stores = ["prod"]

[stores.dev.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.dev.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "${HOME}/.metaxy/dev"

[stores.prod.engine]
type = "metaxy.ext.polars.engine.PolarsEngine"

[stores.prod.storage]
type = "metaxy.ext.delta.DeltaStorage"
location = "s3://my-prod-bucket/metaxy"
```

!!! warning

    Currently, the "missing metadata" detection works by checking whether the feature table exists in the store. This works in conjunction with [automatic table creation](), but doesn't work if empty tables are pre-created by e.g. migration tooling or some kind of CI/CD workflows. This will be improved in the future.

Metaxy doesn't mix metadata from different stores: either the entire feature is going to be pulled from the fallback store, or the primary store will be used.

Fallback stores can be chained at arbitrary depth.

!!! note

    Metaxy opens a fallback store when a read first reaches it and keeps it open until the primary store closes.
    A fallback store that does not hold the feature also stays open.
    Lazy frames that come from a fallback store therefore stay valid for the whole session of the primary store.
    The fallback store is then open for reading, and its connection can block writers to the same database.
    To write to it, close the primary store first.

!!! tip

    A store can also read from [fallback storages](./external-storage.md#fallback-storages) through its own query engine, which keeps reads lazy.

## `Map` Datatype

Metaxy uses dictionary-like columns internally for its field-level versioning columns. Most storage systems and Apache Arrow have native support for the [`Map`](https://arrow.apache.org/docs/python/generated/pyarrow.map_.html) datatype that expresses exactly that.

!!! note "Stores with no `Map` support"
    Stores whose storage engine has no native `Map` type still present `Map` columns to Metaxy: they convert the versioning columns to a storable representation on write and reconstruct `Map` on read.

    For example, the [PostgreSQL metadata store](../../integrations/metadata-stores/query-engines/databases/postgresql/index.md) stores them as JSON.

## External Storage

A metadata store can keep its metadata in external storage, such as an object store, and process it with a query engine of your choice, such as DuckDB. See [External Storage](./external-storage.md) to learn how to set this up.

## Metadata Store Implementations

Metaxy provides ready `MetadataStore` [implementations](../../integrations/metadata-stores/index.md) for popular databases and storage systems.
