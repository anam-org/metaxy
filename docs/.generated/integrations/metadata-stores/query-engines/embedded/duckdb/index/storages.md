## Supported Storage Formats

Besides its native storage, the engine supports the following external storages with its default [IO handlers](./io-handlers.md):

| Storage | IO Handler | Access |
| --- | --- | --- |
| [`DeltaStorage`](../../../storage-formats/delta.md) | [`DuckDBDeltaReader`][metaxy.ext.duckdb.handlers.delta.DuckDBDeltaReader] | read only |
| [`DuckLakeStorage`](../../../storage-formats/ducklake.md) | [`DuckDBDuckLakeHandler`][metaxy.ext.duckdb.handlers.ducklake.DuckDBDuckLakeHandler] | read and write |
| [`LanceStorage`](../../../storage-formats/lance.md) | [`DuckDBLanceHandler`][metaxy.ext.duckdb.handlers.lance.DuckDBLanceHandler] | read and write |
