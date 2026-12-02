---
title: "Metaxy + Quack"
description: "Learn how to store Metaxy metadata on a remote DuckDB server with the Quack protocol."
generated:
  engines:
    kind: storage-engines
    storage: metaxy.ext.duckdb.QuackStorageConfig
  quack-storage-config:
    kind: config
    class: metaxy.ext.duckdb.QuackStorageConfig
    path_prefix: stores.dev.storage
    header_level: 3
---

# Metaxy + Quack

!!! warning "Experimental"

    This functionality is experimental. It requires DuckDB 2 or later.

[Quack](https://duckdb.org/quack/) is the client-server protocol of DuckDB. It lets one DuckDB instance serve its database to other DuckDB instances over HTTP. A [`QuackStorageConfig`][metaxy.ext.duckdb.QuackStorageConfig] stores each feature in a table of a remote DuckDB server.

The [DuckDB](../compute-engines/embedded/duckdb/index.md) compute engine attaches the server to its connection when the store opens. DuckDB sends queries on the attached tables to the server, so the versioning computations run on the server as well.

## Server Setup

Start the server from DuckDB with the `quack` extension. Load the `hashfuncs` extension on the server too, because the server computes the hashes of the versioning columns:

```sql
INSTALL hashfuncs FROM community;
LOAD hashfuncs;
CALL quack_serve('quack:0.0.0.0:9494', token := 'my-secret-token', allow_other_hostname := true);
```

!!! tip

    If the server cannot load `hashfuncs`, pass `hash_algorithm=mx.HashAlgorithm.MD5` to the store. DuckDB computes MD5 hashes without extensions.

See the [Quack documentation](https://duckdb.org/docs/current/quack/overview) to learn how to secure the server.

## Usage

<!-- skip next -->
```py
from metaxy.ext.duckdb import QuackStorageConfig
from metaxy.ext.duckdb.engine import DuckDBEngine

store = mx.MetadataStore(
    engine=DuckDBEngine(database=":memory:"),
    storage=QuackStorageConfig(uri="quack:metadata.example.com:9494", token="my-secret-token"),
)
```

If `token` is not set, DuckDB uses a [`quack` secret](https://duckdb.org/docs/current/quack/overview) whose scope matches the server URI.

## Configuration

The storage is configured under `storage` in the store configuration:

```toml title="metaxy.toml"
[stores.dev.engine]
type = "metaxy.ext.duckdb.engine.DuckDBEngine"
database = ":memory:"

[stores.dev.storage]
type = "metaxy.ext.duckdb.QuackStorageConfig"
uri = "quack:metadata.example.com:9494"
token = "my-secret-token"
```

<!-- dprint-ignore-start -->
--8<-- ".generated/integrations/metadata-stores/storage/quack/quack-storage-config.md"
<!-- dprint-ignore-end -->

## Supported Compute Engines

The following compute engines can read and write this storage:

--8<-- ".generated/integrations/metadata-stores/storage/quack/engines.md"
