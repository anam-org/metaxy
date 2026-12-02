---
title: "DuckDB Metadata Store"
description: "Learn how to use DuckDB as a Metaxy metadata store."
generated:
  duckdb-metadata-store-config:
    kind: config
    class: metaxy.ext.duckdb.DuckDBMetadataStoreConfig
    path_prefix: stores.dev.config
    header_level: 2
---

# Metaxy + DuckDB

[DuckDB](https://duckdb.org/) is an embedded analytical database. To use Metaxy with DuckDB, configure [`DuckDBMetadataStore`][metaxy.ext.duckdb.DuckDBMetadataStore]. This runs versioning computations natively in DuckDB.

!!! warning

    File-based DuckDB does not (currently) support concurrent writes. If multiple writers are a requirement (e.g. with distributed data processing), consider using [Motherduck](https://motherduck.com/), [DuckLake](../storage/ducklake.md) with a `PostgreSQL` catalog, or refer to [DuckDB's documentation](https://duckdb.org/docs/stable/connect/concurrency#writing-to-duckdb-from-multiple-processes) to learn about implementing application-side work-arounds.

## Installation

```shell
pip install 'metaxy[duckdb]'
```

## Pre-installing DuckDB Extensions

Pre-install extensions during the image build for faster startup and air-gapped deployments.

!!! example

    List the extensions explicitly in a text file:

    ```sql title="duckdb-extensions.sql"
    --8<-- "example-ducklake/duckdb-extensions.sql"
    ```

    Install them before copying the application code to keep the extension layer cacheable:

    ```dockerfile title="Dockerfile"
    --8<-- "example-ducklake/Dockerfile"
    ```

    Keep the DuckDB CLI and Python package versions equal. Update the text file when the application's required extensions change.

## API Reference

<!-- dprint-ignore-start -->
::: metaxy.ext.duckdb
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.duckdb.DuckDBMetadataStore
    options:
      members: false
      heading_level: 3

::: metaxy.ext.duckdb.ExtensionSpec
    options:
      members: false
      heading_level: 3

<!-- dprint-ignore-end -->

## Configuration

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/databases/duckdb/duckdb-metadata-store-config.md"
<!-- dprint-ignore-end -->
