## Supported Storage Formats

The engine supports the following storages with its default [connectors](./connectors.md):

| Storage | Connector | Access |
| --- | --- | --- |
| [`DeltaStorage`](../../../storage-formats/delta.md) | [`PolarsDeltaConnector`][metaxy.ext.polars.connectors.delta.PolarsDeltaConnector] | read and write |
| [`IcebergStorage`](../../../storage-formats/iceberg.md) | [`PolarsIcebergConnector`][metaxy.ext.polars.connectors.iceberg.PolarsIcebergConnector] | read and write |
| [`LanceStorage`](../../../storage-formats/lance.md) | [`PolarsLanceConnector`][metaxy.ext.polars.connectors.lance.PolarsLanceConnector] | read and write |
| [`LanceDBStorage`](../../../storage-formats/lancedb.md) | [`PolarsLanceDBConnector`][metaxy.ext.polars.connectors.lancedb.PolarsLanceDBConnector] | read and write |
