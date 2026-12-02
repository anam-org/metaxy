## Supported Storage Formats

The engine supports the following storages with its default [IO handlers](./io-handlers.md):

| Storage | IO Handler | Access |
| --- | --- | --- |
| [`DeltaStorageConfig`](../../../storage-formats/delta.md) | [`PolarsDeltaHandler`][metaxy.ext.polars.handlers.delta.PolarsDeltaHandler] | read and write |
| [`IcebergStorageConfig`](../../../storage-formats/iceberg.md) | [`PolarsIcebergHandler`][metaxy.ext.polars.handlers.iceberg.PolarsIcebergHandler] | read and write |
| [`LanceStorageConfig`](../../../storage-formats/lance.md) | [`PolarsLanceHandler`][metaxy.ext.polars.handlers.lance.PolarsLanceHandler] | read and write |
| [`LanceDBStorageConfig`](../../../storage-formats/lancedb.md) | [`PolarsLanceDBHandler`][metaxy.ext.polars.handlers.lancedb.PolarsLanceDBHandler] | read and write |
