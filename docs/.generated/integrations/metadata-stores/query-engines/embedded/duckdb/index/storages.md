## Supported Storage Formats

Besides its native storage, the engine supports the following external storages with its default [connectors](./connectors.md):

| Storage | Connector | Access |
| --- | --- | --- |
| [`DeltaStorage`](../../../storage-formats/delta.md) | [`DuckDBDeltaReadOnlyConnector`][metaxy.ext.duckdb.connectors.delta.DuckDBDeltaReadOnlyConnector] | read only |
| [`DuckLakeStorage`](../../../storage-formats/ducklake.md) | [`DuckDBDuckLakeConnector`][metaxy.ext.duckdb.connectors.ducklake.DuckDBDuckLakeConnector] | read and write |
| [`LanceStorage`](../../../storage-formats/lance.md) | [`DuckDBLanceConnector`][metaxy.ext.duckdb.connectors.lance.DuckDBLanceConnector] | read and write |
