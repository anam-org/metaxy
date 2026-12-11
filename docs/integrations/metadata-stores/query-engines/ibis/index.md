---
title: "Ibis Metadata Store"
description: "Ibis-based metadata store for SQL databases."
generated:
  storage-config:
    kind: config
    class: metaxy.ext.ibis.IbisStorage
    path_prefix: stores.dev.storage
    header_level: 3
    show_root_heading: true
---

# Metaxy + Ibis

Metaxy uses [Ibis](https://ibis-project.org/) as a portable dataframe abstraction for SQL-based metadata stores. The [`IbisEngine`][metaxy.ext.ibis.engine.IbisEngine] is the base class for the query engines of all SQL-backed stores. Its [`IbisTableConnector`][metaxy.ext.ibis.connectors.native.IbisTableConnector] reads and writes the tables of the engine's database.

## Connection lifetime

By default, an Ibis engine opens a new connection each time the store opens and closes it when the store closes. Lazy frames read from the store must then be collected while the store is open. For a database server, this keeps a connection slot only for the duration of the session.

Set `keep_connection_open` to keep the connection open after the store closes. The store reuses the connection the next time it opens, and lazy frames can be collected after the store closes. For a database server, the engine then holds a connection slot until the process exits.

<!-- skip next -->
```py
import metaxy as mx
from metaxy.ext.postgresql import PostgreSQLEngine

store = mx.MetadataStore(engine=PostgreSQLEngine("postgresql://localhost/metaxy", keep_connection_open=True))
```

The [DuckDB engine](../embedded/duckdb/index.md#connection-lifetime) keeps the connection of in-memory and remote databases open by default.

## API Reference

::: metaxy.ext.ibis.engine
    options:
      members: false
      show_root_heading: true
      heading_level: 2

::: metaxy.ext.ibis.engine.IbisEngine
    options:
      members: false
      heading_level: 3

--8<-- ".generated/integrations/metadata-stores/query-engines/ibis/index/storage-config.md"
