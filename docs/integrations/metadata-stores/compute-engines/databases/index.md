---
title: "Database Compute Engines"
description: "Compute engines that run versioning computations on a database server."
generated:
  child-pages:
    kind: child-pages
---

# Database Compute Engines

Database compute engines run the versioning computations on a database server and keep the metadata in the tables of the database. They scale to big metadata volumes and are a good choice for production, but they require a database to be deployed and maintained.

!!! example

    [ClickHouse](./clickhouse/index.md) is an excellent choice for a production metadata store.

!!! tip "DuckDB and MotherDuck"

    The [DuckDB](../embedded/duckdb/index.md) engine is embedded by default, but it can also connect to a remote [MotherDuck](https://motherduck.com/) database with a `md:` database path.

## Available Engines

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/index/child-pages.md"
