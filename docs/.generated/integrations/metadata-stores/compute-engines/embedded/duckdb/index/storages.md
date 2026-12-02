## Supported Storage Formats

Besides its native storage, the engine reads and writes the following external storages with its default [IO handlers](./io-handlers.md):

| Storage | IO Handler |
| --- | --- |
| [`DuckLakeStorageConfig`](../../../storage-formats/ducklake.md) | [`DuckDBDuckLakeHandler`][metaxy.ext.duckdb.handlers.ducklake.DuckDBDuckLakeHandler] |
| [`LanceStorageConfig`](../../../storage-formats/lance.md) | [`DuckDBLanceHandler`][metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler] |
