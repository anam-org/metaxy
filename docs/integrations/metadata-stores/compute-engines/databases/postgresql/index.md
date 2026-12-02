---
title: "PostgreSQL Metadata Store"
description: "PostgreSQL as a metadata store backend."
generated:
  storages:
    kind: engine-storages
    engine: metaxy.ext.postgresql.engine.PostgreSQLEngine
  engine-config:
    kind: config
    class: metaxy.ext.postgresql.engine.PostgreSQLEngine
    path_prefix: stores.dev.engine
    header_level: 4
  handler-config:
    kind: config
    class: metaxy.ext.postgresql.PostgreSQLTableHandler
    path_prefix: stores.dev.handlers
    header_level: 4
---

# Metaxy + PostgreSQL

!!! warning "Experimental"
    This functionality is experimental.

Metadata managed by Metaxy can be stored in [PostgreSQL](https://www.postgresql.org/) with a [`MetadataStore`][metaxy.MetadataStore] that uses the [`PostgreSQLEngine`][metaxy.ext.postgresql.engine.PostgreSQLEngine] compute engine.
This metadata store backend is limited in comparison to others, because PostgreSQL doesn't support map-like data types, and Metaxy's versioning engine can't run in the database.
The local Polars versioning engine is used instead.
This results in the following limitations for [`MetadataStore.resolve_update`][metaxy.MetadataStore.resolve_update]:

- **Increased I/O**: entire upstream metadata has to be fetched to memory
- **Increased Memory footprint**: expect high memory usage, especially when having many upstream features

## Usage

<!-- skip next -->
```py
from metaxy.ext.postgresql import PostgreSQLEngine

store = mx.MetadataStore(engine=PostgreSQLEngine("postgresql://user:pass@localhost:5432/metaxy"))

with store:
    increment = store.resolve_update(MyFeature)
```

## Metaxy's Versioning Columns

PostgreSQL doesn't have native map-like or struct types, so Metaxy's versioning columns are stored as `JSONB`.
Metaxy's [`Map`](../../../../../guide/concepts/metadata-stores.md#map-datatype) versioning columns are decomposed into named `Struct` columns, JSON-encoded for storage, and reconstructed as `Map` on read, so callers always see `Map` columns.
As a convenience feature, the default [`PostgreSQLTableHandler`][metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler] also automatically json-encodes user-defined `pl.Struct` columns when writing metadata and parses them back to `pl.Struct` when reading.
This convenience for user columns can be disabled by passing a `PostgreSQLTableHandler` with `auto_cast_struct_for_jsonb=False` to the engine. Metaxy's versioning columns are always converted.

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/postgresql/index/storages.md"

## API Reference

::: metaxy.ext.postgresql
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.postgresql.engine.PostgreSQLEngine
    options:
      members: false
      heading_level: 3

::: metaxy.ext.postgresql.handlers.native.PostgreSQLTableHandler
    options:
      members: false
      heading_level: 3

## Configuration

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.postgresql.engine.PostgreSQLEngine"
connection_string = "postgresql://user:pass@localhost:5432/metaxy"

# Optional: keep user-defined Struct columns as they are
[[stores.dev.handlers]]
type = "metaxy.ext.postgresql.PostgreSQLTableHandler"
auto_cast_struct_for_jsonb = false
```

### `PostgreSQLEngine`

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/postgresql/index/engine-config.md"

### `PostgreSQLTableHandler`

--8<-- ".generated/integrations/metadata-stores/compute-engines/databases/postgresql/index/handler-config.md"

See the [configuration reference](../../../../../reference/configuration.md) for the other store options.
